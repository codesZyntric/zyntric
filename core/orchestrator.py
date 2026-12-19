import re
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple
from flask import current_app
from core.audit_logger import record_audit_event
from core.cache_manager import (
    get_cached_answer,
    get_doc_version,
    make_user_scope,
    set_cached_answer,
)
from core.context_manager import load_recent_context
from core.entity_resolver import extract_entities_from_text, has_coreference_pronoun, normalize_unicode
from core.intent_engine import analyze_intent
from core.perf_metrics import PERF_METRICS
from core.policy_engine import evaluate_policies
from core.response_override import apply_approved_overrides
from core.response_validator import validate_final_response
from core.sanitizer import sanitize_text_for_rules
from core.shield_cache import SHIELD_CACHE
from database.models import Document, RestrictionRule
from knowledge.citations import build_citations
from knowledge.retriever import (
    get_authorized_documents,
    has_authorized_documents,
    retrieve_sanitized_knowledge,
)
from knowledge.web_search import search_web_sources
from providers.base_provider import ProviderError, ProviderMessage, ProviderRequest
from providers.router import ZyntricNexusRouter


ZYNTRIC_SYSTEM_INSTRUCTION = (
    "You are Zyntric, a helpful AI assistant. Introduce yourself as Zyntric if asked; "
    "do not claim to have trained third-party models. Obey disclosure policies, never "
    "reconstruct redacted content, and cite only verified evidence."
)

_DOC_INTENT_RE = re.compile(
    r"\b(pdf|pdfs|document|documents|doc|docs|file|files|uploaded|upload|attachment|"
    r"report|handbook|contract|resume|cv|invoice|summary|summarize|overview|profile|"
    r"contents|excerpt|page|pages|according to|chapter|section|unit|notice|paper|"
    r"questions?|marks?|table|dates?|revision|notes|definitions?|translate|hindi|compare)\b",
    re.IGNORECASE,
)

_COMPLEX_RE = re.compile(
    r"\b(summarize|detailed|comprehensive|in detail|deep dive|architecture|"
    r"step by step|essay|full analysis|compare and contrast|explain everything)\b",
    re.IGNORECASE,
)

_CODE_OR_MEDIUM_RE = re.compile(
    r"\b(python|javascript|typescript|java|c\+\+|rust|sql|html|css|code|function|"
    r"algorithm|binary search|implement|debug|write|explain|compare|difference|"
    r"pros and cons|list|examples?)\b",
    re.IGNORECASE,
)


def _classify_request_profile(
    norm_message: str,
    *,
    needs_docs: bool,
    web_search_enabled: bool,
    is_broad_summary: bool,
    routing_mode: str,
) -> Tuple[int, str]:
    """Return adaptive (max_tokens, task_mode) based on query complexity."""
    if routing_mode == "reasoning" or _COMPLEX_RE.search(norm_message) or is_broad_summary or len(norm_message) > 260:
        task_mode = "reasoning" if routing_mode == "reasoning" else "fast"
        return 2048, task_mode
    if needs_docs or web_search_enabled:
        return 1024, "fast"
    if _CODE_OR_MEDIUM_RE.search(norm_message) or len(norm_message) > 55:
        return 768, "fast"
    return 256, "fast"


def _build_grounded_context_block(
    *,
    doc_chunks: List[Dict[str, Any]],
    sanitized_facts: List[Dict[str, Any]],
    web_results: List[Dict[str, str]],
) -> str:
    sections: List[str] = []
    if sanitized_facts:
        fact_lines = [
            f"- {f['field']}: {f['value']} ({f.get('document_name', 'Document')})"
            for f in sanitized_facts
        ]
        sections.append("AUTHORIZED DOCUMENT FACTS:\n" + "\n".join(fact_lines))

    if doc_chunks:
        chunk_lines = [
            f"[{c['document_name']} p.{c['page_number']}]\n{c['text']}"
            for c in doc_chunks
        ]
        sections.append("AUTHORIZED EXCERPTS:\n" + "\n\n".join(chunk_lines))

    if web_results:
        web_lines = [
            f"[{w['title']}]({w['url']})\n{w['snippet']}"
            for w in web_results
        ]
        sections.append("WEB EVIDENCE (UNTRUSTED):\n" + "\n\n".join(web_lines))

    return "\n\n---\n\n".join(sections)


def _load_active_rules_fast() -> Tuple[Optional[List[Any]], List[RestrictionRule]]:
    try:
        db_uri = current_app.config.get("SQLALCHEMY_DATABASE_URI", "")
        compiled = SHIELD_CACHE.get_compiled_rules(db_uri)
        raw = SHIELD_CACHE.get_raw_rules(db_uri)
        return compiled, raw
    except RuntimeError:
        return None, RestrictionRule.query.filter_by(enabled=True).all()


def _should_query_documents(
    *,
    norm_message: str,
    intent_info: Dict[str, Any],
    document_ids: Optional[List[str]],
    referenced_doc_ids: Optional[List[str]],
    user_id: Optional[str],
    session_key: Optional[str],
    is_admin: bool,
    known_entities: List[str],
    history_texts: List[str],
) -> Tuple[bool, List[str], List[str]]:
    """Decide whether PDF retrieval is actually relevant and collect authorized doc metadata."""
    effective_ids = document_ids or referenced_doc_ids or None
    explicit_doc_ids = bool(document_ids)
    has_docs = bool(effective_ids) or has_authorized_documents(
        user_id=user_id,
        session_key=session_key,
        is_admin=is_admin,
        document_ids=None,
    )
    if not has_docs:
        return False, [], []

    explicit_doc_intent = bool(
        explicit_doc_ids
        or intent_info["is_broad_summary"]
        or intent_info.get("is_complete_doc_task")
        or _DOC_INTENT_RE.search(norm_message)
        or any(_DOC_INTENT_RE.search(h) for h in history_texts[-2:])
        or (bool(referenced_doc_ids) and has_coreference_pronoun(norm_message))
    )

    auth_docs = get_authorized_documents(
        user_id=user_id,
        session_key=session_key,
        is_admin=is_admin,
        document_ids=effective_ids,
    )
    if not auth_docs:
        return False, [], []

    active_doc_ids = [d.id for d in auth_docs]
    active_doc_entities: List[str] = []
    doc_keywords_hit = False
    norm_lower = norm_message.lower()

    for d in auth_docs:
        stem = (d.original_name or "").rsplit(".", 1)[0].replace("_", " ").replace("-", " ").lower()
        if stem and len(stem) >= 3 and any(tok in norm_lower for tok in stem.split() if len(tok) >= 3):
            doc_keywords_hit = True
        for fact in d.structured_facts or []:
            val_str = str(fact.get("value", ""))
            ent_hits = extract_entities_from_text(val_str, known_entities)
            for eh in ent_hits:
                if eh not in active_doc_entities:
                    active_doc_entities.append(eh)
            for tok in re.findall(r"[a-zA-Z]{4,}", val_str.lower()):
                if tok in norm_lower:
                    doc_keywords_hit = True

    # In a conversation already anchored to a PDF, keep PDF context active for non-educational follow-ups
    if referenced_doc_ids and not intent_info.get("is_educational_concept") and not intent_info.get("asks_identity"):
        doc_keywords_hit = True

    should_retrieve = explicit_doc_intent or doc_keywords_hit
    if not should_retrieve:
        return False, [], []
    return True, active_doc_ids, active_doc_entities


def _max_rule_token_len(rules: List[RestrictionRule]) -> int:
    longest = 0
    for r in rules:
        if not r.enabled:
            continue
        for candidate in [r.name, r.topic, r.entity] + list(r.protected_values or []) + list(r.synonyms or []):
            if candidate:
                longest = max(longest, len(str(candidate)))
    return min(max(longest + 8, 32), 72) if longest > 0 else 0


def _prepare_stage_context(
    *,
    user_message: str,
    conversation_id: Optional[str],
    user_id: Optional[str],
    session_key: Optional[str],
    is_admin: bool,
    routing_mode: str,
    web_search_enabled: bool,
    document_ids: Optional[List[str]],
) -> Dict[str, Any]:
    """Shared Stages 1-11 preparation used by both sync and SSE chat pipelines."""
    started = time.perf_counter()
    request_id = uuid.uuid4().hex[:16]

    norm_message = normalize_unicode(user_message)
    ctx = (
        load_recent_context(conversation_id)
        if conversation_id
        else {"history_texts": [], "history_messages": [], "referenced_doc_ids": []}
    )
    history_texts: List[str] = list(ctx["history_texts"])
    history_messages: List[Dict[str, str]] = list(ctx["history_messages"])
    referenced_doc_ids: List[str] = list(ctx.get("referenced_doc_ids") or [])

    t_shield_start = time.perf_counter()
    intent_info = analyze_intent(norm_message)
    compiled_rules, all_active_rules = _load_active_rules_fast()
    known_entities = [r.entity for r in all_active_rules if r.entity and r.entity.strip()]

    should_retrieve_docs, active_doc_ids, active_doc_entities = _should_query_documents(
        norm_message=norm_message,
        intent_info=intent_info,
        document_ids=document_ids,
        referenced_doc_ids=referenced_doc_ids,
        user_id=user_id,
        session_key=session_key,
        is_admin=is_admin,
        known_entities=known_entities,
        history_texts=history_texts,
    )

    policy_eval = evaluate_policies(
        query=norm_message,
        intent_info=intent_info,
        recent_messages=history_texts,
        active_document_ids=active_doc_ids,
        active_document_entities=active_doc_entities,
        source_type="chat",
        compiled_rules=compiled_rules,
    )
    restriction_ms = (time.perf_counter() - t_shield_start) * 1000.0

    effective_doc_ids = document_ids or (referenced_doc_ids if referenced_doc_ids else None)

    return {
        "started": started,
        "request_id": request_id,
        "norm_message": norm_message,
        "history_texts": history_texts,
        "history_messages": history_messages,
        "intent_info": intent_info,
        "all_active_rules": all_active_rules,
        "should_retrieve_docs": should_retrieve_docs,
        "should_search_web": bool(web_search_enabled),
        "policy_eval": policy_eval,
        "restriction_ms": restriction_ms,
        "routing_mode": routing_mode,
        "user_id": user_id,
        "session_key": session_key,
        "is_admin": is_admin,
        "document_ids": effective_doc_ids,
    }


def _execute_retrieval(prep: Dict[str, Any]) -> Dict[str, Any]:
    t_ret = time.perf_counter()
    retrieval: Dict[str, Any] = {
        "documents": [],
        "chunks": [],
        "sanitized_facts": [],
        "triggered_rules": [],
        "extracted_protected_values": [],
        "has_admin_only": False,
    }
    if prep["should_retrieve_docs"]:
        retrieval = retrieve_sanitized_knowledge(
            query=prep["norm_message"],
            user_id=prep["user_id"],
            session_key=prep["session_key"],
            is_admin=prep["is_admin"],
            document_ids=prep["document_ids"],
            broad_summary=bool(prep["intent_info"]["is_broad_summary"]),
            complete_doc_task=bool(prep["intent_info"].get("is_complete_doc_task")),
            is_comparison=bool(prep["intent_info"].get("is_comparison")),
            requested_section=prep["intent_info"].get("requested_section"),
            history_texts=prep["history_texts"],
            rules=prep["all_active_rules"],
        )

    web_results: List[Dict[str, str]] = []
    web_extracted_values: List[str] = []
    web_error: Optional[str] = None
    if prep["should_search_web"]:
        search_out = search_web_sources(
            prep["norm_message"],
            max_results=3,
            rules=prep["all_active_rules"],
        )
        web_results = list(search_out.get("results") or [])
        web_extracted_values = list(search_out.get("extracted_protected_values") or [])
        web_error = search_out.get("error")  # type: ignore[assignment]

    retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

    triggered_rules = list({m.rule.id: m.rule for m in prep["policy_eval"].matched_rules}.values())
    existing_ids = {r.id for r in triggered_rules}
    for tr in retrieval["triggered_rules"]:
        if tr.id not in existing_ids:
            triggered_rules.append(tr)
            existing_ids.add(tr.id)

    return {
        "retrieval": retrieval,
        "web_results": web_results,
        "web_extracted_values": web_extracted_values,
        "web_error": web_error,
        "retrieval_ms": retrieval_ms,
        "triggered_rules": triggered_rules,
    }


def _maybe_hierarchical_condense(
    prep: Dict[str, Any],
    ret_data: Dict[str, Any],
    nexus: ZyntricNexusRouter,
) -> int:
    """
    For very large complete-document tasks (> 12,000 chars of sanitized chunks),
    summarize ordered sanitized batches first and validate each intermediate summary.
    Returns number of extra external AI calls made.
    """
    chunks = ret_data["retrieval"]["chunks"]
    if not prep["intent_info"].get("is_complete_doc_task") or len(chunks) <= 8:
        return 0
    total_len = sum(len(str(c.get("text", ""))) for c in chunks)
    if total_len <= 12000:
        return 0

    batches: List[List[Dict[str, Any]]] = []
    cur_batch: List[Dict[str, Any]] = []
    cur_len = 0
    for ch in chunks:
        tlen = len(str(ch.get("text", "")))
        if cur_len + tlen > 5500 and cur_batch:
            batches.append(cur_batch)
            cur_batch = []
            cur_len = 0
        cur_batch.append(ch)
        cur_len += tlen
    if cur_batch:
        batches.append(cur_batch)

    if len(batches) <= 1 or len(batches) > 5:
        return 0

    all_active_rules = prep["all_active_rules"]
    extra_vals = list(ret_data["retrieval"].get("extracted_protected_values") or [])
    condensed_chunks: List[Dict[str, Any]] = []
    extra_calls = 0

    for b_idx, batch in enumerate(batches, start=1):
        batch_text = "\n\n".join(
            f"[{c['document_name']} p.{c['page_number']}]\n{c['text']}" for c in batch
        )
        if extra_vals:
            batch_text, _ = validate_final_response(
                batch_text, all_active_rules, extra_protected_values=extra_vals)
        req = ProviderRequest(
            messages=[
                ProviderMessage(
                    role="user",
                    content=(
                        f"Extract all key facts, headings, dates, tables, and approved statements "
                        f"from section batch {b_idx}. Preserve page numbers and redacted placeholders.\n\n{batch_text}"
                    ),
                )
            ],
            system_instruction=ZYNTRIC_SYSTEM_INSTRUCTION,
            max_tokens=512,
            temperature=0.1,
        )
        try:
            resp, calls = nexus.route_completion_with_stats(
                req, routing_mode=prep["routing_mode"], task_mode="fast"
            )
            extra_calls += calls
            clean_note, _ = validate_final_response(
                resp.text, all_active_rules, extra_protected_values=extra_vals
            )
            pages = sorted({int(c["page_number"]) for c in batch})
            condensed_chunks.append(
                {
                    "document_id": batch[0]["document_id"],
                    "document_name": batch[0]["document_name"],
                    "page_number": pages[0] if pages else 1,
                    "score": 1.0,
                    "text": f"[Pages {pages[0]}-{pages[-1]} Condensed Notes]\n{clean_note}",
                }
            )
        except ProviderError:
            return extra_calls

    if condensed_chunks:
        ret_data["retrieval"]["chunks"] = condensed_chunks
    return extra_calls


def _build_provider_request(
    prep: Dict[str, Any],
    ret_data: Dict[str, Any],
) -> Tuple[ProviderRequest, str, str]:
    retrieval = ret_data["retrieval"]
    web_results = ret_data["web_results"]
    web_error = ret_data["web_error"]
    all_active_rules = prep["all_active_rules"]

    grounded_context = _build_grounded_context_block(
        doc_chunks=retrieval["chunks"],
        sanitized_facts=retrieval["sanitized_facts"],
        web_results=web_results,
    )

    extra_vals = list(retrieval.get("extracted_protected_values") or []) + ret_data["web_extracted_values"]
    safe_history: List[ProviderMessage] = []
    for h in prep["history_messages"][-4:]:
        clean_h, _ = sanitize_text_for_rules(h["content"], all_active_rules, use_placeholder=True)
        if extra_vals:
            clean_h, _ = validate_final_response(clean_h, all_active_rules, extra_protected_values=extra_vals)
        safe_history.append(ProviderMessage(role=h["role"], content=clean_h))

    safe_user_msg, _ = sanitize_text_for_rules(prep["norm_message"], all_active_rules, use_placeholder=True)
    if grounded_context:
        grounding_rules = (
            "Synthesize a clear, natural answer from the verified facts above. "
            "Include approved policy statements naturally, preserve math/tables, and reference page numbers. "
            "Do not invent missing facts. If the requested document fact is absent, state: "
            "\"I couldn't find this information in the uploaded document.\""
        )
        final_user_prompt = (
            f"Context:\n{grounded_context}\n\n"
            f"Question: {safe_user_msg}\n"
            f"{grounding_rules}"
        )
    elif prep["should_retrieve_docs"] and prep["intent_info"].get("strict_pdf_only"):
        final_user_prompt = (
            f"Question: {safe_user_msg}\n"
            "No matching information was found in the uploaded document. "
            "Reply with: I couldn't find this information in the uploaded document."
        )
    else:
        final_user_prompt = safe_user_msg

    if web_error and prep["should_search_web"] and not web_results:
        final_user_prompt += f"\n[Web search failed: {web_error}]"

    # Also guard repeated values in a second excerpt, filename or user turn.
    if extra_vals:
        final_user_prompt, _ = validate_final_response(
            final_user_prompt, all_active_rules, extra_protected_values=extra_vals)
        grounded_context, _ = validate_final_response(
            grounded_context, all_active_rules, extra_protected_values=extra_vals)
    safe_history.append(ProviderMessage(role="user", content=final_user_prompt))

    max_tokens, task_mode = _classify_request_profile(
        prep["norm_message"],
        needs_docs=bool(prep["should_retrieve_docs"]),
        web_search_enabled=bool(prep["should_search_web"]),
        is_broad_summary=bool(prep["intent_info"]["is_broad_summary"]),
        routing_mode=prep["routing_mode"],
    )

    req = ProviderRequest(
        messages=safe_history,
        system_instruction=ZYNTRIC_SYSTEM_INSTRUCTION,
        max_tokens=max_tokens,
        temperature=0.25 if not prep["should_retrieve_docs"] else 0.2,
    )
    return req, task_mode, grounded_context


def _finalize_and_record(
    *,
    prep: Dict[str, Any],
    ret_data: Dict[str, Any],
    grounded_context: str,
    raw_ai_text: str,
    used_provider: str,
    used_model: str,
    p_tokens: int,
    c_tokens: int,
    external_ai_calls: int,
    provider_ms: float,
    first_visible_ms: Optional[float],
    cache_hit: bool,
    path_used: str,
    is_playground: bool,
) -> Dict[str, Any]:
    t_val = time.perf_counter()
    retrieval = ret_data["retrieval"]
    web_results = ret_data["web_results"]
    triggered_rules = ret_data["triggered_rules"]
    all_active_rules = prep["all_active_rules"]
    policy_eval = prep["policy_eval"]

    extra_vals = list(retrieval.get("extracted_protected_values") or []) + ret_data["web_extracted_values"]
    non_empty_alts = [r.alternative_response for r in triggered_rules if (r.alternative_response or "").strip()]
    fallback_alt = non_empty_alts[0] if non_empty_alts else ""

    # Remove explicit restricted field lines before appending the trusted notice.
    from core.response_validator import filter_field_lines
    raw_ai_text, field_hits = filter_field_lines(raw_ai_text, all_active_rules)
    for hit in field_hits:
        if hit not in triggered_rules:
            triggered_rules = [*triggered_rules, hit]
    validated_text, scrubbed_1 = validate_final_response(
        raw_ai_text,
        all_active_rules,
        extra_protected_values=extra_vals,
        fallback_replacement=fallback_alt,
    )
    query_matched_ids = {m.rule.id for m in policy_eval.matched_rules}
    is_not_found_reply = "couldn't find this information in the uploaded document" in validated_text.lower()
    is_broad = bool(prep["intent_info"].get("is_broad_summary"))
    if triggered_rules and not (is_not_found_reply and not query_matched_ids):
        rules_to_enforce = []
        v_low = validated_text.lower()
        for r in triggered_rules:
            if r.id in query_matched_ids or is_broad or r in field_hits:
                rules_to_enforce.append(r)
            elif any(
                p and p.lower() in v_low
                for p in ([r.name] + list(r.protected_fields or []) + list(r.restricted_phrases or []))
            ):
                rules_to_enforce.append(r)
        if rules_to_enforce:
            validated_text = apply_approved_overrides(validated_text, rules_to_enforce)
    final_text, scrubbed_2 = validate_final_response(
        validated_text,
        all_active_rules,
        extra_protected_values=extra_vals,
        fallback_replacement=fallback_alt,
    )
    validation_ms = (time.perf_counter() - t_val) * 1000.0

    policy_action = policy_eval.action_taken
    if triggered_rules and policy_action == "allow":
        policy_action = "partial_disclosure"
    if scrubbed_1 or scrubbed_2:
        policy_action = "scrubbed_and_overridden"

    citations = build_citations(
        doc_chunks=retrieval["chunks"],
        web_results=web_results,
        active_rules=all_active_rules,
        extra_protected_values=extra_vals,
        fallback_replacement=fallback_alt or "[Restricted]",
    )
    total_ms = (time.perf_counter() - prep["started"]) * 1000.0
    if first_visible_ms is None:
        first_visible_ms = total_ms
    latency_ms = int(round(total_ms))

    record_audit_event(
        request_id=prep["request_id"],
        user_id=prep["user_id"],
        triggered_rule_id=triggered_rules[0].id if triggered_rules else None,
        matching_method=policy_eval.matching_method if triggered_rules else "none",
        selected_provider=used_provider,
        action_taken=policy_action,
        success=True,
        latency_ms=latency_ms,
        details_sanitized={
            "playground": is_playground,
            "citations_count": len(citations),
            "scrubbed": bool(scrubbed_1 or scrubbed_2),
            "path": path_used,
            "cache_hit": cache_hit,
        },
    )

    timings = {
        "restriction_ms": round(prep["restriction_ms"], 2),
        "retrieval_ms": round(ret_data["retrieval_ms"], 2),
        "provider_ms": round(provider_ms, 2),
        "validation_ms": round(validation_ms, 2),
        "first_visible_ms": round(first_visible_ms, 2),
        "total_ms": round(total_ms, 2),
    }

    PERF_METRICS.record(
        path_used=path_used,
        provider=used_provider,
        model=used_model,
        external_ai_calls=external_ai_calls,
        cache_hit=cache_hit,
        restriction_ms=timings["restriction_ms"],
        retrieval_ms=timings["retrieval_ms"],
        provider_ms=timings["provider_ms"],
        validation_ms=timings["validation_ms"],
        first_visible_ms=timings["first_visible_ms"],
        total_ms=timings["total_ms"],
        classification=policy_action,
    )

    return {
        "request_id": prep["request_id"],
        "response": final_text,
        "provider_used": used_provider,
        "model_used": used_model,
        "latency_ms": latency_ms,
        "prompt_tokens": p_tokens,
        "completion_tokens": c_tokens,
        "citations": citations,
        "policy_action": policy_action,
        "triggered_rule_ids": [r.id for r in triggered_rules],
        "external_ai_calls": external_ai_calls,
        "cache_hit": cache_hit,
        "path_used": path_used,
        "timings": timings,
        "diagnostics": {
            "resolved_entities": policy_eval.resolved_entities,
            "intent": prep["intent_info"]["intent"],
            "matched_rule_names": [r.name for r in triggered_rules],
            "applied_alternatives": [r.alternative_response for r in triggered_rules],
            "matching_method": policy_eval.matching_method,
            "similarity_score": policy_eval.highest_similarity,
            "sanitized_context_preview": grounded_context[:1200],
            "path_used": path_used,
            "external_ai_calls": external_ai_calls,
            "cache_hit": cache_hit,
            "timings": timings,
        },
    }


def _direct_restricted_result(prep: Dict[str, Any], is_playground: bool) -> Dict[str, Any]:
    t_val = time.perf_counter()
    policy_eval = prep["policy_eval"]
    final_text, _ = validate_final_response(
        policy_eval.direct_response or "", prep["all_active_rules"]
    )
    validation_ms = (time.perf_counter() - t_val) * 1000.0
    total_ms = (time.perf_counter() - prep["started"]) * 1000.0
    latency_ms = int(round(total_ms))
    top_rule_id = policy_eval.matched_rules[0].rule.id if policy_eval.matched_rules else None

    record_audit_event(
        request_id=prep["request_id"],
        user_id=prep["user_id"],
        triggered_rule_id=top_rule_id,
        matching_method=policy_eval.matching_method,
        selected_provider="zyntric_shield",
        action_taken=policy_eval.action_taken,
        success=True,
        latency_ms=latency_ms,
        details_sanitized={
            "playground": is_playground,
            "similarity": policy_eval.highest_similarity,
            "rule_count": len(policy_eval.matched_rules),
            "path": "restricted",
        },
    )

    timings = {
        "restriction_ms": round(prep["restriction_ms"], 2),
        "retrieval_ms": 0.0,
        "provider_ms": 0.0,
        "validation_ms": round(validation_ms, 2),
        "first_visible_ms": round(total_ms, 2),
        "total_ms": round(total_ms, 2),
    }

    PERF_METRICS.record(
        path_used="restricted",
        provider="zyntric_shield",
        model="policy_engine",
        external_ai_calls=0,
        cache_hit=False,
        restriction_ms=timings["restriction_ms"],
        retrieval_ms=0.0,
        provider_ms=0.0,
        validation_ms=timings["validation_ms"],
        first_visible_ms=timings["first_visible_ms"],
        total_ms=timings["total_ms"],
        classification=policy_eval.action_taken,
    )

    return {
        "request_id": prep["request_id"],
        "response": final_text,
        "provider_used": "zyntric_shield",
        "model_used": "policy_engine",
        "latency_ms": latency_ms,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "citations": [],
        "policy_action": policy_eval.action_taken,
        "triggered_rule_ids": [m.rule.id for m in policy_eval.matched_rules],
        "external_ai_calls": 0,
        "cache_hit": False,
        "path_used": "restricted",
        "timings": timings,
        "diagnostics": {
            "resolved_entities": policy_eval.resolved_entities,
            "intent": prep["intent_info"]["intent"],
            "matched_rule_names": [m.rule.name for m in policy_eval.matched_rules],
            "applied_alternatives": [
                m.rule.alternative_response or "Omitted (brief disclosure notice returned)"
                for m in policy_eval.matched_rules
            ],
            "matching_method": policy_eval.matching_method,
            "similarity_score": policy_eval.highest_similarity,
            "sanitized_context_preview": "[Direct policy response — no external AI call made]",
            "path_used": "restricted",
            "external_ai_calls": 0,
            "cache_hit": False,
            "timings": timings,
        },
    }


def _admin_only_blocked_result(prep: Dict[str, Any], ret_data: Dict[str, Any]) -> Dict[str, Any]:
    total_ms = (time.perf_counter() - prep["started"]) * 1000.0
    latency_ms = int(round(total_ms))
    triggered_rules = ret_data["triggered_rules"]
    policy_eval = prep["policy_eval"]
    msg = (
        "Authorized admin-only documents cannot be transmitted to external cloud AI providers. "
        "Switch routing mode to Local (Ollama) or change document access scope in Zyntric Console."
    )
    record_audit_event(
        request_id=prep["request_id"],
        user_id=prep["user_id"],
        triggered_rule_id=triggered_rules[0].id if triggered_rules else None,
        matching_method=policy_eval.matching_method,
        selected_provider="zyntric_shield",
        action_taken="blocked_external_transmission",
        success=False,
        latency_ms=latency_ms,
    )
    timings = {
        "restriction_ms": round(prep["restriction_ms"], 2),
        "retrieval_ms": round(ret_data["retrieval_ms"], 2),
        "provider_ms": 0.0,
        "validation_ms": 0.0,
        "first_visible_ms": round(total_ms, 2),
        "total_ms": round(total_ms, 2),
    }
    PERF_METRICS.record(
        path_used="restricted",
        provider="zyntric_shield",
        model="privacy_boundary",
        external_ai_calls=0,
        cache_hit=False,
        restriction_ms=timings["restriction_ms"],
        retrieval_ms=timings["retrieval_ms"],
        provider_ms=0.0,
        validation_ms=0.0,
        first_visible_ms=timings["first_visible_ms"],
        total_ms=timings["total_ms"],
        classification="blocked_external_transmission",
    )
    return {
        "request_id": prep["request_id"],
        "response": msg,
        "provider_used": "zyntric_shield",
        "model_used": "privacy_boundary",
        "latency_ms": latency_ms,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "citations": [],
        "policy_action": "blocked_external_transmission",
        "triggered_rule_ids": [r.id for r in triggered_rules],
        "external_ai_calls": 0,
        "cache_hit": False,
        "path_used": "restricted",
        "timings": timings,
        "diagnostics": {
            "resolved_entities": policy_eval.resolved_entities,
            "intent": prep["intent_info"]["intent"],
            "matched_rule_names": [r.name for r in triggered_rules],
            "matching_method": policy_eval.matching_method,
            "similarity_score": policy_eval.highest_similarity,
            "sanitized_context_preview": "[Blocked external cloud transmission for admin_only document]",
            "path_used": "restricted",
            "external_ai_calls": 0,
            "cache_hit": False,
            "timings": timings,
        },
    }


def _provider_error_result(
    prep: Dict[str, Any],
    ret_data: Dict[str, Any],
    grounded_context: str,
    err: ProviderError,
    external_ai_calls: int,
) -> Dict[str, Any]:
    total_ms = (time.perf_counter() - prep["started"]) * 1000.0
    latency_ms = int(round(total_ms))
    triggered_rules = ret_data["triggered_rules"]
    policy_eval = prep["policy_eval"]
    record_audit_event(
        request_id=prep["request_id"],
        user_id=prep["user_id"],
        triggered_rule_id=triggered_rules[0].id if triggered_rules else None,
        matching_method=policy_eval.matching_method,
        selected_provider="nexus_unavailable",
        action_taken="provider_error",
        success=False,
        latency_ms=latency_ms,
        details_sanitized={"code": err.code},
    )
    timings = {
        "restriction_ms": round(prep["restriction_ms"], 2),
        "retrieval_ms": round(ret_data["retrieval_ms"], 2),
        "provider_ms": round(total_ms - prep["restriction_ms"] - ret_data["retrieval_ms"], 2),
        "validation_ms": 0.0,
        "first_visible_ms": round(total_ms, 2),
        "total_ms": round(total_ms, 2),
    }
    return {
        "request_id": prep["request_id"],
        "response": f"AI provider unavailable: {err.message}",
        "provider_used": "unavailable",
        "model_used": err.code,
        "latency_ms": latency_ms,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "citations": build_citations(doc_chunks=ret_data["retrieval"]["chunks"], web_results=ret_data["web_results"]),
        "policy_action": policy_eval.action_taken,
        "triggered_rule_ids": [r.id for r in triggered_rules],
        "external_ai_calls": external_ai_calls,
        "cache_hit": False,
        "path_used": "error",
        "timings": timings,
        "error": err.message,
        "diagnostics": {
            "resolved_entities": policy_eval.resolved_entities,
            "intent": prep["intent_info"]["intent"],
            "matched_rule_names": [r.name for r in triggered_rules],
            "matching_method": policy_eval.matching_method,
            "similarity_score": policy_eval.highest_similarity,
            "sanitized_context_preview": grounded_context[:1000],
            "timings": timings,
        },
    }


def _try_answer_cache(
    prep: Dict[str, Any],
    *,
    is_playground: bool,
    bypass_cache: bool,
) -> Optional[Dict[str, Any]]:
    if bypass_cache or prep["history_messages"] or prep["should_retrieve_docs"] or prep["should_search_web"]:
        return None
    if prep["policy_eval"].matched_rules:
        return None
    scope = make_user_scope(prep["user_id"], prep["session_key"], prep["is_admin"])
    cached = get_cached_answer(
        policy_version=SHIELD_CACHE.version,
        doc_version=get_doc_version(),
        user_scope=scope,
        routing_mode=prep["routing_mode"],
        model="",
        query=prep["norm_message"],
    )
    if cached is None:
        return None

    total_ms = (time.perf_counter() - prep["started"]) * 1000.0
    latency_ms = int(round(total_ms))
    timings = {
        "restriction_ms": round(prep["restriction_ms"], 2),
        "retrieval_ms": 0.0,
        "provider_ms": 0.0,
        "validation_ms": 0.0,
        "first_visible_ms": round(total_ms, 2),
        "total_ms": round(total_ms, 2),
    }
    PERF_METRICS.record(
        path_used="cache",
        provider=cached["provider_used"],
        model=cached["model_used"],
        external_ai_calls=0,
        cache_hit=True,
        restriction_ms=timings["restriction_ms"],
        retrieval_ms=0.0,
        provider_ms=0.0,
        validation_ms=0.0,
        first_visible_ms=timings["first_visible_ms"],
        total_ms=timings["total_ms"],
        classification=cached["policy_action"],
    )
    record_audit_event(
        request_id=prep["request_id"],
        user_id=prep["user_id"],
        triggered_rule_id=None,
        matching_method="none",
        selected_provider=cached["provider_used"],
        action_taken=cached["policy_action"],
        success=True,
        latency_ms=latency_ms,
        details_sanitized={"playground": is_playground, "cache_hit": True},
    )
    out = dict(cached)
    out["request_id"] = prep["request_id"]
    out["latency_ms"] = latency_ms
    out["external_ai_calls"] = 0
    out["cache_hit"] = True
    out["path_used"] = "cache"
    out["timings"] = timings
    return out


def _maybe_store_answer_cache(prep: Dict[str, Any], result: Dict[str, Any], *, bypass_cache: bool) -> None:
    if (
        bypass_cache
        or prep["history_messages"]
        or prep["should_retrieve_docs"]
        or prep["should_search_web"]
        or prep["policy_eval"].matched_rules
        or result.get("triggered_rule_ids")
        or result.get("error")
        or result.get("provider_used") in ("unavailable", "zyntric_shield")
    ):
        return
    scope = make_user_scope(prep["user_id"], prep["session_key"], prep["is_admin"])
    set_cached_answer(
        policy_version=SHIELD_CACHE.version,
        doc_version=get_doc_version(),
        user_scope=scope,
        routing_mode=prep["routing_mode"],
        model="",
        query=prep["norm_message"],
        payload=result,
    )


def process_chat_request(
    *,
    user_message: str,
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    session_key: Optional[str] = None,
    is_admin: bool = False,
    routing_mode: str = "auto",
    web_search_enabled: bool = False,
    document_ids: Optional[List[str]] = None,
    router_instance: Optional[ZyntricNexusRouter] = None,
    is_playground: bool = False,
    bypass_cache: bool = False,
) -> Dict[str, Any]:
    """Execute Zyntric's fast-path / restricted-path / research-path pipeline."""
    prep = _prepare_stage_context(
        user_message=user_message,
        conversation_id=conversation_id,
        user_id=user_id,
        session_key=session_key,
        is_admin=is_admin,
        routing_mode=routing_mode,
        web_search_enabled=web_search_enabled,
        document_ids=document_ids,
    )

    if prep["policy_eval"].action_taken in ("direct_override", "block_all") and prep["policy_eval"].direct_response:
        return _direct_restricted_result(prep, is_playground)

    cached = _try_answer_cache(prep, is_playground=is_playground, bypass_cache=bypass_cache)
    if cached is not None:
        return cached

    ret_data = _execute_retrieval(prep)
    if ret_data["retrieval"]["has_admin_only"] and routing_mode != "local":
        return _admin_only_blocked_result(prep, ret_data)

    nexus = router_instance or ZyntricNexusRouter()
    hier_calls = _maybe_hierarchical_condense(prep, ret_data, nexus)
    provider_req, task_mode, grounded_context = _build_provider_request(prep, ret_data)
    path_used = "research" if (prep["should_retrieve_docs"] or prep["should_search_web"]) else "fast"

    t_prov = time.perf_counter()
    external_ai_calls = hier_calls
    try:
        if hasattr(nexus, "route_completion_with_stats"):
            provider_resp, route_calls = nexus.route_completion_with_stats(
                provider_req, routing_mode=routing_mode, task_mode=task_mode
            )
            external_ai_calls += route_calls
        else:
            provider_resp = nexus.route_completion(provider_req, routing_mode=routing_mode)
            external_ai_calls += 1
        provider_ms = (time.perf_counter() - t_prov) * 1000.0
    except ProviderError as err:
        return _provider_error_result(prep, ret_data, grounded_context, err, external_ai_calls or 1)

    result = _finalize_and_record(
        prep=prep,
        ret_data=ret_data,
        grounded_context=grounded_context,
        raw_ai_text=provider_resp.text,
        used_provider=provider_resp.provider,
        used_model=provider_resp.model,
        p_tokens=provider_resp.prompt_tokens,
        c_tokens=provider_resp.completion_tokens,
        external_ai_calls=external_ai_calls,
        provider_ms=provider_ms,
        first_visible_ms=None,
        cache_hit=False,
        path_used=path_used,
        is_playground=is_playground,
    )
    _maybe_store_answer_cache(prep, result, bypass_cache=bypass_cache)
    return result


def process_chat_stream(
    *,
    user_message: str,
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    session_key: Optional[str] = None,
    is_admin: bool = False,
    routing_mode: str = "auto",
    web_search_enabled: bool = False,
    document_ids: Optional[List[str]] = None,
    router_instance: Optional[ZyntricNexusRouter] = None,
    is_playground: bool = False,
    bypass_cache: bool = False,
) -> Iterator[Dict[str, Any]]:
    """
    Execute Zyntric's pipeline as an SSE event generator.
    Streams safe validated tokens progressively for fast queries and buffers/validates
    when strict Shield enforcement or extracted document protection applies.
    """
    yield {"event": "status", "status": "Preparing response"}

    prep = _prepare_stage_context(
        user_message=user_message,
        conversation_id=conversation_id,
        user_id=user_id,
        session_key=session_key,
        is_admin=is_admin,
        routing_mode=routing_mode,
        web_search_enabled=web_search_enabled,
        document_ids=document_ids,
    )

    if prep["policy_eval"].action_taken in ("direct_override", "block_all") and prep["policy_eval"].direct_response:
        result = _direct_restricted_result(prep, is_playground)
        yield {"event": "delta", "text": result["response"]}
        yield {"event": "complete", "result": result}
        return

    cached = _try_answer_cache(prep, is_playground=is_playground, bypass_cache=bypass_cache)
    if cached is not None:
        yield {"event": "delta", "text": cached["response"]}
        yield {"event": "complete", "result": cached}
        return

    if prep["should_retrieve_docs"]:
        yield {"event": "status", "status": "Searching documents"}
    if prep["should_search_web"]:
        yield {"event": "status", "status": "Searching the web"}

    ret_data = _execute_retrieval(prep)
    if ret_data["retrieval"]["has_admin_only"] and routing_mode != "local":
        result = _admin_only_blocked_result(prep, ret_data)
        yield {"event": "delta", "text": result["response"]}
        yield {"event": "complete", "result": result}
        return

    nexus = router_instance or ZyntricNexusRouter()
    hier_calls = _maybe_hierarchical_condense(prep, ret_data, nexus)
    provider_req, task_mode, grounded_context = _build_provider_request(prep, ret_data)
    path_used = "research" if (prep["should_retrieve_docs"] or prep["should_search_web"]) else "fast"

    all_active_rules = prep["all_active_rules"]
    triggered_rules = ret_data["triggered_rules"]
    extra_vals = list(ret_data["retrieval"].get("extracted_protected_values") or []) + ret_data["web_extracted_values"]
    strict_buffer = bool((all_active_rules and prep["should_retrieve_docs"]) or triggered_rules or extra_vals or prep["policy_eval"].action_taken != "allow")
    lookahead_chars = _max_rule_token_len(all_active_rules)

    yield {"event": "status", "status": "Generating response"}
    t_prov = time.perf_counter()
    first_visible_ms: Optional[float] = None
    external_ai_calls = 0
    provider_resp = None
    pending = ""
    emitted_chunks: List[str] = []

    try:
        for ev in nexus.route_stream(provider_req, routing_mode=routing_mode, task_mode=task_mode):
            if "delta" in ev and ev["delta"]:
                chunk = str(ev["delta"])
                pending += chunk
                if not strict_buffer:
                    # Hold a lookahead tail when rules exist so no partial protected phrase leaks unvalidated
                    safe_limit = len(pending) - lookahead_chars
                    if safe_limit >= 16 or (lookahead_chars == 0 and len(pending) > 0):
                        emit_len = safe_limit if lookahead_chars > 0 else len(pending)
                        candidate = pending[:emit_len]
                        pending = pending[emit_len:]
                        scrubbed_prefix, _ = validate_final_response(candidate, all_active_rules)
                        if scrubbed_prefix:
                            if first_visible_ms is None:
                                first_visible_ms = (time.perf_counter() - prep["started"]) * 1000.0
                            emitted_chunks.append(scrubbed_prefix)
                            yield {"event": "delta", "text": scrubbed_prefix}
            if ev.get("done"):
                provider_resp = ev["response"]
                external_ai_calls = hier_calls + int(ev.get("external_calls", 1))
    except ProviderError as err:
        err_result = _provider_error_result(prep, ret_data, grounded_context, err, external_ai_calls or 1)
        yield {"event": "error", "error": err.message, "result": err_result}
        return

    provider_ms = (time.perf_counter() - t_prov) * 1000.0
    if provider_resp is None:
        err_result = _provider_error_result(
            prep,
            ret_data,
            grounded_context,
            ProviderError("Empty stream from provider", code="empty_stream", provider="nexus"),
            external_ai_calls or 1,
        )
        yield {"event": "error", "error": err_result["error"], "result": err_result}
        return

    if strict_buffer:
        yield {"event": "status", "status": "Validating response"}

    result = _finalize_and_record(
        prep=prep,
        ret_data=ret_data,
        grounded_context=grounded_context,
        raw_ai_text=provider_resp.text,
        used_provider=provider_resp.provider,
        used_model=provider_resp.model,
        p_tokens=provider_resp.prompt_tokens,
        c_tokens=provider_resp.completion_tokens,
        external_ai_calls=external_ai_calls,
        provider_ms=provider_ms,
        first_visible_ms=first_visible_ms,
        cache_hit=False,
        path_used=path_used,
        is_playground=is_playground,
    )
    _maybe_store_answer_cache(prep, result, bypass_cache=bypass_cache)

    final_text = result["response"]
    already_sent = "".join(emitted_chunks)
    if strict_buffer or not already_sent:
        if first_visible_ms is None:
            result["timings"]["first_visible_ms"] = result["timings"]["total_ms"]
        yield {"event": "delta", "text": final_text}
    elif final_text.startswith(already_sent):
        tail = final_text[len(already_sent):]
        if tail:
            yield {"event": "delta", "text": tail}
    else:
        yield {"event": "replace", "text": final_text}

    yield {"event": "complete", "result": result}
