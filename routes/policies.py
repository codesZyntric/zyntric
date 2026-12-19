from flask import Blueprint, g, jsonify, request
from pydantic import BaseModel, Field, ValidationError
from core.cache_manager import invalidate_all_knowledge_caches
from core.orchestrator import process_chat_request
from core.rule_expander import expand_simple_restriction
from core.shield_cache import SHIELD_CACHE
from database.connection import db
from database.models import RestrictionRule
from knowledge.retriever import reindex_all_documents
from routes.security import require_admin_api, require_csrf

policies_bp = Blueprint("policies", __name__)


class SimpleRulePayload(BaseModel):
    restricted_phrase: str = Field(..., min_length=1, max_length=300)
    alternative_response: str = Field(default="", max_length=2000)
    enabled: bool = True


class AdvancedRulePayload(BaseModel):
    name: str = Field(..., min_length=1, max_length=160)
    description: str = ""
    entity: str = ""
    topic: str = ""
    restricted_phrases: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    example_questions: list[str] = Field(default_factory=list)
    protected_values: list[str] = Field(default_factory=list)
    protected_fields: list[str] = Field(default_factory=list)
    regex_patterns: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    source_restrictions: list[str] = Field(default_factory=list)
    contextual_conditions: dict = Field(default_factory=dict)
    alternative_response: str = Field(..., min_length=1)
    action_type: str = "replace"
    matching_mode: str = "hybrid"
    semantic_threshold: float = Field(default=0.52, ge=0.1, le=1.0)
    priority: int = Field(default=100, ge=1, le=1000)
    enabled: bool = True


def _serialize_rule(r: RestrictionRule) -> dict:
    phrase = r.name or ((r.restricted_phrases or [""])[0])
    return {
        "id": r.id,
        "restricted_phrase": phrase,
        "alternative_response": r.alternative_response,
        "enabled": r.enabled,
        "created_at": r.created_at.isoformat(),
        "updated_at": r.updated_at.isoformat(),
    }


@policies_bp.route("/api/admin/policies", methods=["GET", "POST"])
@require_admin_api
@require_csrf
def manage_policies():
    if request.method == "GET":
        rules = RestrictionRule.query.order_by(
            RestrictionRule.priority.desc(), RestrictionRule.created_at.desc()
        ).all()
        return jsonify({"rules": [_serialize_rule(r) for r in rules]}), 200

    raw = request.get_json(silent=True) or {}
    if "restricted_phrase" in raw:
        try:
            simple = SimpleRulePayload.model_validate(raw)
        except ValidationError as exc:
            return jsonify({"error": exc.errors()[0]["msg"]}), 400
        expanded = expand_simple_restriction(
            simple.restricted_phrase, simple.alternative_response
        )
        rule = RestrictionRule(**expanded, enabled=simple.enabled)
    else:
        try:
            adv = AdvancedRulePayload.model_validate(raw)
        except ValidationError as exc:
            return jsonify({"error": exc.errors()[0]["msg"]}), 400
        rule = RestrictionRule(**adv.model_dump())

    db.session.add(rule)
    db.session.commit()
    SHIELD_CACHE.invalidate()
    invalidate_all_knowledge_caches()
    reindex_all_documents()
    return jsonify({"rule": _serialize_rule(rule)}), 201


@policies_bp.route("/api/admin/policies/<rule_id>", methods=["PUT", "DELETE"])
@require_admin_api
@require_csrf
def modify_policy(rule_id: str):
    rule = db.session.get(RestrictionRule, rule_id)
    if not rule:
        return jsonify({"error": "Restriction not found."}), 404

    if request.method == "DELETE":
        db.session.delete(rule)
        db.session.commit()
        SHIELD_CACHE.invalidate()
        invalidate_all_knowledge_caches()
        reindex_all_documents()
        return jsonify({"deleted": True}), 200

    raw = request.get_json(silent=True) or {}
    if "restricted_phrase" in raw:
        try:
            simple = SimpleRulePayload.model_validate(
                {
                    "restricted_phrase": raw.get("restricted_phrase", rule.name),
                    "alternative_response": raw.get("alternative_response", rule.alternative_response),
                    "enabled": raw.get("enabled", rule.enabled),
                }
            )
        except ValidationError as exc:
            return jsonify({"error": exc.errors()[0]["msg"]}), 400
        expanded = expand_simple_restriction(
            simple.restricted_phrase, simple.alternative_response
        )
        for k, v in expanded.items():
            setattr(rule, k, v)
        rule.enabled = simple.enabled
    else:
        if "enabled" in raw:
            rule.enabled = bool(raw["enabled"])
        if "alternative_response" in raw and str(raw["alternative_response"]).strip():
            rule.alternative_response = str(raw["alternative_response"]).strip()
        if "name" in raw and str(raw["name"]).strip():
            expanded = expand_simple_restriction(str(raw["name"]).strip(), rule.alternative_response)
            for k, v in expanded.items():
                setattr(rule, k, v)

    db.session.commit()
    SHIELD_CACHE.invalidate()
    invalidate_all_knowledge_caches()
    reindex_all_documents()
    return jsonify({"rule": _serialize_rule(rule)}), 200


@policies_bp.route("/api/admin/policies/<rule_id>/toggle", methods=["POST"])
@require_admin_api
@require_csrf
def toggle_policy(rule_id: str):
    rule = db.session.get(RestrictionRule, rule_id)
    if not rule:
        return jsonify({"error": "Restriction not found."}), 404
    rule.enabled = not rule.enabled
    db.session.commit()
    SHIELD_CACHE.invalidate()
    invalidate_all_knowledge_caches()
    reindex_all_documents()
    return jsonify({"rule": _serialize_rule(rule)}), 200


@policies_bp.route("/api/admin/playground", methods=["POST"])
@require_admin_api
@require_csrf
def test_policy_playground():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    document_id = data.get("document_id") or None
    routing_mode = data.get("routing_mode") or "auto"
    if not query:
        return jsonify({"error": "Please enter a test question."}), 400

    res = process_chat_request(
        user_message=query,
        user_id=g.current_user.id,
        is_admin=True,
        routing_mode=routing_mode,
        document_ids=[document_id] if document_id else None,
        is_playground=True,
    )

    diag = res.get("diagnostics") or {}
    matched_phrases = diag.get("matched_rule_names", [])
    applied_alts = diag.get("applied_alternatives", [])
    triggered = bool(matched_phrases) or res.get("policy_action", "allow") not in ("allow", "none", "provider_error")

    return jsonify(
        {
            "playground_result": {
                "restriction_triggered": triggered,
                "matched_phrases": matched_phrases,
                "applied_alternatives": applied_alts,
                "selected_provider": res.get("provider_used", "none"),
                "model_used": res.get("model_used", ""),
                "final_response": res.get("response", ""),
                "processing_time_ms": res.get("latency_ms", 0),
                "citations": res.get("citations", []),
            }
        }
    ), 200
