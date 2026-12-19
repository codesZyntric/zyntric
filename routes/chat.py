import json
from flask import Blueprint, Response, current_app, jsonify, render_template, request, stream_with_context
from pydantic import BaseModel, Field, ValidationError
from core.orchestrator import process_chat_request, process_chat_stream
from database.connection import db
from database.models import Conversation, Message, RestrictionRule, Document
from core.response_validator import filter_field_lines, validate_final_response, sanitize_citations
from core.sanitizer import sanitize_structured_facts
from core.response_override import apply_approved_overrides
from routes.security import (
    get_client_session_key,
    get_current_user,
    get_or_create_csrf_token,
    require_csrf,
    require_rate_limit,
)

chat_bp = Blueprint("chat", __name__)


class ChatRequestSchema(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    conversation_id: str | None = None
    routing_mode: str = "auto"
    web_search_enabled: bool = False
    document_ids: list[str] = Field(default_factory=list)


def _conversation_belongs_to_caller(conv: Conversation, user_id: str | None, session_key: str) -> bool:
    if user_id and conv.user_id == user_id:
        return True
    if conv.client_session_key == session_key:
        return True
    return False


@chat_bp.route("/", methods=["GET"])
def chat_page():
    csrf_token = get_or_create_csrf_token()
    get_client_session_key()
    user = get_current_user()
    return render_template(
        "chat.html",
        csrf_token=csrf_token,
        app_name=current_app.config["APP_NAME"],
        tagline=current_app.config["TAGLINE"],
        current_user=user,
    )


@chat_bp.route("/api/conversations", methods=["GET", "POST"])
@require_csrf
def manage_conversations():
    user = get_current_user()
    user_id = user.id if user else None
    session_key = get_client_session_key()

    if request.method == "GET":
        q = (request.args.get("q") or "").strip().lower()
        query = Conversation.query
        if user_id:
            query = query.filter(
                (Conversation.user_id == user_id) | (Conversation.client_session_key == session_key)
            )
        else:
            query = query.filter_by(client_session_key=session_key)

        convs = query.order_by(Conversation.updated_at.desc()).limit(50).all()
        if q:
            convs = [c for c in convs if q in c.title.lower()]

        return jsonify(
            {
                "conversations": [
                    {
                        "id": c.id,
                        "title": c.title,
                        "routing_mode": c.routing_mode,
                        "web_search_enabled": c.web_search_enabled,
                        "updated_at": c.updated_at.isoformat(),
                    }
                    for c in convs
                ]
            }
        ), 200

    data = request.get_json(silent=True) or {}
    conv = Conversation(
        user_id=user_id,
        client_session_key=session_key,
        title=(data.get("title") or "New conversation")[:200],
        routing_mode=data.get("routing_mode") or "auto",
        web_search_enabled=bool(data.get("web_search_enabled", False)),
    )
    db.session.add(conv)
    db.session.commit()
    return jsonify({"conversation": {"id": conv.id, "title": conv.title}}), 201


@chat_bp.route("/api/conversations/<conv_id>", methods=["GET", "DELETE"])
@require_csrf
def conversation_detail(conv_id: str):
    user = get_current_user()
    user_id = user.id if user else None
    session_key = get_client_session_key()

    conv = db.session.get(Conversation, conv_id)
    if not conv or not _conversation_belongs_to_caller(conv, user_id, session_key):
        return jsonify({"error": "Conversation not found."}), 404

    if request.method == "DELETE":
        db.session.delete(conv)
        db.session.commit()
        return jsonify({"deleted": True}), 200

    # Revalidate existing PDF replies on read. Never mutate the original audit record.
    rules = RestrictionRule.query.filter_by(enabled=True).all()
    doc_ids = {c["document_id"] for m in conv.messages for c in m.citations or []
               if isinstance(c, dict) and c.get("type") == "pdf" and c.get("document_id")}
    values = []
    if rules and doc_ids:
        for doc in Document.query.filter(Document.id.in_(doc_ids)).all():
            _, _, extracted = sanitize_structured_facts(doc.structured_facts or [], rules)
            values.extend(extracted)

    def visible_text(message):
        if not rules or message.role != "assistant":
            return message.content
        body, matches = filter_field_lines(message.content, rules)
        body, _ = validate_final_response(body, rules, extra_protected_values=values)
        return apply_approved_overrides(body, matches)

    return jsonify(
        {
            "conversation": {
                "id": conv.id,
                "title": conv.title,
                "routing_mode": conv.routing_mode,
                "web_search_enabled": conv.web_search_enabled,
            },
            "messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "content": visible_text(m),
                    "provider_used": m.provider_used,
                    "model_used": m.model_used,
                    "latency_ms": m.latency_ms,
                    "citations": sanitize_citations(m.citations or [], rules, extra_protected_values=values),
                    "policy_action": m.policy_action,
                    "created_at": m.created_at.isoformat(),
                }
                for m in conv.messages
            ],
        }
    ), 200


def _resolve_or_create_conversation(
    payload: ChatRequestSchema, user_id: str | None, session_key: str
) -> Conversation | None:
    if payload.conversation_id:
        conv = db.session.get(Conversation, payload.conversation_id)
        if not conv or not _conversation_belongs_to_caller(conv, user_id, session_key):
            return None
    else:
        title_snippet = payload.message.strip().splitlines()[0][:64] or "New conversation"
        conv = Conversation(
            user_id=user_id,
            client_session_key=session_key,
            title=title_snippet,
            routing_mode=payload.routing_mode,
            web_search_enabled=payload.web_search_enabled,
        )
        db.session.add(conv)
        db.session.flush()
    conv.routing_mode = payload.routing_mode
    conv.web_search_enabled = payload.web_search_enabled
    return conv


def _persist_chat_turn(
    conv_id: str, user_text: str, result: dict
) -> tuple[Message, Message]:
    user_msg = Message(
        conversation_id=conv_id,
        role="user",
        content=user_text,
    )
    assistant_msg = Message(
        conversation_id=conv_id,
        role="assistant",
        content=result["response"],
        provider_used=result["provider_used"],
        model_used=result["model_used"],
        latency_ms=result["latency_ms"],
        prompt_tokens=result.get("prompt_tokens", 0),
        completion_tokens=result.get("completion_tokens", 0),
        citations=result.get("citations", []),
        policy_action=result.get("policy_action", "allow"),
        triggered_rule_ids=result.get("triggered_rule_ids", []),
    )
    db.session.add_all([user_msg, assistant_msg])
    db.session.commit()
    return user_msg, assistant_msg


@chat_bp.route("/api/chat", methods=["POST"])
@require_csrf
@require_rate_limit
def send_chat():
    try:
        payload = ChatRequestSchema.model_validate(request.get_json(silent=True) or {})
    except ValidationError as exc:
        return jsonify({"error": exc.errors()[0]["msg"]}), 400

    user = get_current_user()
    user_id = user.id if user else None
    is_admin = bool(user and user.role == "admin")
    session_key = get_client_session_key()

    conv = _resolve_or_create_conversation(payload, user_id, session_key)
    if conv is None:
        return jsonify({"error": "Conversation not found."}), 404
    conv_id = conv.id

    result = process_chat_request(
        user_message=payload.message,
        conversation_id=conv_id,
        user_id=user_id,
        session_key=session_key,
        is_admin=is_admin,
        routing_mode=payload.routing_mode,
        web_search_enabled=payload.web_search_enabled,
        document_ids=payload.document_ids or None,
    )
    user_msg, assistant_msg = _persist_chat_turn(conv_id, payload.message, result)

    return jsonify(
        {
            "conversation_id": conv_id,
            "user_message_id": user_msg.id,
            "assistant_message": {
                "id": assistant_msg.id,
                "role": "assistant",
                "content": assistant_msg.content,
                "provider_used": assistant_msg.provider_used,
                "model_used": assistant_msg.model_used,
                "latency_ms": assistant_msg.latency_ms,
                "citations": assistant_msg.citations,
                "policy_action": assistant_msg.policy_action,
                "external_ai_calls": result.get("external_ai_calls", 0),
                "cache_hit": result.get("cache_hit", False),
                "path_used": result.get("path_used", "fast"),
                "timings": result.get("timings", {}),
            },
        }
    ), 200


@chat_bp.route("/api/chat/stream", methods=["POST"])
@require_csrf
@require_rate_limit
def send_chat_stream():
    try:
        payload = ChatRequestSchema.model_validate(request.get_json(silent=True) or {})
    except ValidationError as exc:
        return jsonify({"error": exc.errors()[0]["msg"]}), 400

    user = get_current_user()
    user_id = user.id if user else None
    is_admin = bool(user and user.role == "admin")
    session_key = get_client_session_key()

    conv = _resolve_or_create_conversation(payload, user_id, session_key)
    if conv is None:
        return jsonify({"error": "Conversation not found."}), 404
    conv_id = conv.id
    db.session.commit()

    def _sse(data: dict) -> str:
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    @stream_with_context
    def _generate():
        try:
            for ev in process_chat_stream(
                user_message=payload.message,
                conversation_id=conv_id,
                user_id=user_id,
                session_key=session_key,
                is_admin=is_admin,
                routing_mode=payload.routing_mode,
                web_search_enabled=payload.web_search_enabled,
                document_ids=payload.document_ids or None,
            ):
                kind = ev.get("event")
                if kind == "complete":
                    res = ev["result"]
                    user_msg, assistant_msg = _persist_chat_turn(conv_id, payload.message, res)
                    yield _sse(
                        {
                            "event": "complete",
                            "conversation_id": conv_id,
                            "user_message_id": user_msg.id,
                            "assistant_message": {
                                "id": assistant_msg.id,
                                "role": "assistant",
                                "content": assistant_msg.content,
                                "provider_used": assistant_msg.provider_used,
                                "model_used": assistant_msg.model_used,
                                "latency_ms": assistant_msg.latency_ms,
                                "citations": assistant_msg.citations,
                                "policy_action": assistant_msg.policy_action,
                                "external_ai_calls": res.get("external_ai_calls", 0),
                                "cache_hit": res.get("cache_hit", False),
                                "path_used": res.get("path_used", "fast"),
                                "timings": res.get("timings", {}),
                            },
                        }
                    )
                elif kind == "error":
                    res = ev.get("result")
                    if res:
                        _persist_chat_turn(conv_id, payload.message, res)
                    yield _sse(ev)
                else:
                    yield _sse(ev)
        except Exception as exc:
            yield _sse({"event": "error", "error": str(exc)})

    return Response(
        _generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@chat_bp.route("/api/chat/regenerate", methods=["POST"])
@require_csrf
@require_rate_limit
def regenerate_last():
    data = request.get_json(silent=True) or {}
    conv_id = data.get("conversation_id")
    user = get_current_user()
    user_id = user.id if user else None
    is_admin = bool(user and user.role == "admin")
    session_key = get_client_session_key()

    conv = db.session.get(Conversation, conv_id or "")
    if not conv or not _conversation_belongs_to_caller(conv, user_id, session_key):
        return jsonify({"error": "Conversation not found."}), 404

    msgs = list(conv.messages)
    if not msgs:
        return jsonify({"error": "No messages to regenerate."}), 400

    if msgs[-1].role == "assistant":
        db.session.delete(msgs[-1])
        db.session.commit()
        msgs.pop()

    last_user = next((m for m in reversed(msgs) if m.role == "user"), None)
    if not last_user:
        return jsonify({"error": "No user message found."}), 400

    result = process_chat_request(
        user_message=last_user.content,
        conversation_id=conv.id,
        user_id=user_id,
        session_key=session_key,
        is_admin=is_admin,
        routing_mode=data.get("routing_mode") or conv.routing_mode,
        web_search_enabled=bool(data.get("web_search_enabled", conv.web_search_enabled)),
        document_ids=data.get("document_ids") or None,
    )

    assistant_msg = Message(
        conversation_id=conv.id,
        role="assistant",
        content=result["response"],
        provider_used=result["provider_used"],
        model_used=result["model_used"],
        latency_ms=result["latency_ms"],
        prompt_tokens=result["prompt_tokens"],
        completion_tokens=result["completion_tokens"],
        citations=result["citations"],
        policy_action=result["policy_action"],
        triggered_rule_ids=result["triggered_rule_ids"],
    )
    db.session.add(assistant_msg)
    db.session.commit()

    return jsonify(
        {
            "assistant_message": {
                "id": assistant_msg.id,
                "role": "assistant",
                "content": assistant_msg.content,
                "provider_used": assistant_msg.provider_used,
                "model_used": assistant_msg.model_used,
                "latency_ms": assistant_msg.latency_ms,
                "citations": assistant_msg.citations,
                "policy_action": assistant_msg.policy_action,
            }
        }
    ), 200


@chat_bp.route("/api/chat/edit", methods=["POST"])
@require_csrf
@require_rate_limit
def edit_and_resend():
    data = request.get_json(silent=True) or {}
    conv_id = data.get("conversation_id")
    message_id = data.get("message_id")
    new_text = (data.get("message") or "").strip()

    if not new_text:
        return jsonify({"error": "Updated message cannot be empty."}), 400

    user = get_current_user()
    user_id = user.id if user else None
    is_admin = bool(user and user.role == "admin")
    session_key = get_client_session_key()

    conv = db.session.get(Conversation, conv_id or "")
    if not conv or not _conversation_belongs_to_caller(conv, user_id, session_key):
        return jsonify({"error": "Conversation not found."}), 404

    msgs = list(conv.messages)
    target_idx = next((i for i, m in enumerate(msgs) if m.id == message_id and m.role == "user"), None)
    if target_idx is None:
        return jsonify({"error": "User message not found."}), 404

    # Remove messages from target_idx onward, re-insert edited user message and fresh reply
    for m in msgs[target_idx:]:
        db.session.delete(m)
    db.session.commit()

    result = process_chat_request(
        user_message=new_text,
        conversation_id=conv.id,
        user_id=user_id,
        session_key=session_key,
        is_admin=is_admin,
        routing_mode=data.get("routing_mode") or conv.routing_mode,
        web_search_enabled=bool(data.get("web_search_enabled", conv.web_search_enabled)),
        document_ids=data.get("document_ids") or None,
    )

    user_msg = Message(conversation_id=conv.id, role="user", content=new_text)
    assistant_msg = Message(
        conversation_id=conv.id,
        role="assistant",
        content=result["response"],
        provider_used=result["provider_used"],
        model_used=result["model_used"],
        latency_ms=result["latency_ms"],
        prompt_tokens=result["prompt_tokens"],
        completion_tokens=result["completion_tokens"],
        citations=result["citations"],
        policy_action=result["policy_action"],
        triggered_rule_ids=result["triggered_rule_ids"],
    )
    db.session.add_all([user_msg, assistant_msg])
    db.session.commit()

    return jsonify(
        {
            "user_message_id": user_msg.id,
            "assistant_message": {
                "id": assistant_msg.id,
                "role": "assistant",
                "content": assistant_msg.content,
                "provider_used": assistant_msg.provider_used,
                "model_used": assistant_msg.model_used,
                "latency_ms": assistant_msg.latency_ms,
                "citations": assistant_msg.citations,
                "policy_action": assistant_msg.policy_action,
            },
        }
    ), 200
