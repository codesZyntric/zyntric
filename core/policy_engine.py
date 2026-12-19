import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from flask import current_app
from core.entity_resolver import (
    _entity_variants,
    normalize_unicode,
    resolve_entities_with_context,
)
from core.semantic_matcher import CONCEPT_CLUSTERS, cosine_similarity, embed_text, normalize_text
from core.shield_cache import CompiledRule, SHIELD_CACHE
from database.models import RestrictionRule


@dataclass
class RuleMatch:
    rule: RestrictionRule
    matching_method: str
    similarity_score: float
    disposition: str  # direct_override | partial_disclosure | block_all


@dataclass
class PolicyEvaluation:
    matched_rules: List[RuleMatch] = field(default_factory=list)
    direct_response: Optional[str] = None
    action_taken: str = "allow"
    resolved_entities: List[str] = field(default_factory=list)
    highest_similarity: float = 0.0
    matching_method: str = "none"


def _format_indian_commas(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return ",".join(reversed(groups)) + "," + last3


def _value_variants(val: str, include_derived: bool = False) -> List[str]:
    raw = normalize_unicode(val).strip()
    if not raw:
        return []
    variants = {raw, raw.lower()}

    # Strip trailing unit phrases like "per month" to also protect the core value
    core = re.sub(
        r"\s*(?:per\s+(?:month|annum|year)|p\.?m\.?|p\.?a\.?|monthly|annually|only)\s*$",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()
    if core and len(core) >= 2:
        variants.add(core)
        variants.add(core.lower())

    digits_only = re.sub(r"[^\d]", "", core or raw)
    # Only generate standalone numeric variants for >= 3 digits (prevents blocking tiny unrelated numbers like "5" or "23")
    if digits_only and len(digits_only) >= 3:
        variants.add(digits_only)
        try:
            n = int(digits_only)
            variants.add(f"{n:,}")
            ind = _format_indian_commas(n)
            variants.add(ind)
            for cur in ("₹", "Rs.", "Rs", "INR", "$", "€", "£"):
                variants.add(f"{cur} {digits_only}")
                variants.add(f"{cur}{digits_only}")
                variants.add(f"{cur} {n:,}")
                variants.add(f"{cur} {ind}")
                variants.add(f"{cur}{ind}")
            if n >= 1000 and n % 1000 == 0:
                variants.add(f"{n // 1000}k")
            # Guard derived annual/monthly multiples when compensation period cues exist
            if include_derived and n >= 1000:
                if re.search(r"\b(month|monthly|p\.?m\.?)\b", raw, re.IGNORECASE):
                    ann = n * 12
                    variants.update({str(ann), f"{ann:,}", _format_indian_commas(ann)})
                elif re.search(r"\b(year|annual|annually|p\.?a\.?)\b", raw, re.IGNORECASE) and n >= 12000:
                    mon = n // 12
                    variants.update({str(mon), f"{mon:,}", _format_indian_commas(mon)})
        except ValueError:
            pass

    return [v for v in variants if v]


def _is_mixed_multi_clause(query_norm: str) -> bool:
    """Detect mixed requests asking for both general/permitted info and a restricted fact."""
    connectors = (" and also ", " also tell ", " and tell ", " and what is ", " plus ", " along with ")
    if any(c in query_norm for c in connectors):
        return True
    if " and " in query_norm and len(query_norm.split()) >= 7:
        return True
    return False


def _match_precomputed_semantic(
    query_norm: str,
    query_words: set,
    query_vec,
    cr: CompiledRule,
) -> float:
    cache_key = (SHIELD_CACHE.version, query_norm, (cr.rule.id,))
    cached = SHIELD_CACHE.get_cached_semantic(cache_key)
    if cached is not None:
        return cached[0]

    best_score = 0.0
    for ex, ex_vec in cr.example_embeddings:
        sim = cosine_similarity(query_vec, ex_vec)
        ex_norm = normalize_text(ex)
        ex_words = set(re.findall(r"[\w\u0900-\u097F]+", ex_norm))
        for kws in CONCEPT_CLUSTERS.values():
            q_hit = any((k in query_words) or (" " in k and k in query_norm) for k in kws)
            ex_hit = any((k in ex_words) or (" " in k and k in ex_norm) for k in kws)
            if q_hit and ex_hit:
                sim = min(1.0, sim + 0.25)
                break
        if sim > best_score:
            best_score = sim

    score = round(best_score, 3)
    SHIELD_CACHE.set_cached_semantic(cache_key, (score, None))
    return score


def evaluate_policies(
    *,
    query: str,
    intent_info: Dict[str, Any],
    recent_messages: Optional[List[str]] = None,
    active_document_ids: Optional[List[str]] = None,
    active_document_entities: Optional[List[str]] = None,
    source_type: str = "chat",
    compiled_rules: Optional[List[CompiledRule]] = None,
) -> PolicyEvaluation:
    """
    Zyntric Shield — High-speed evaluation using in-memory cached rules,
    precompiled regexes, and precomputed rule embeddings.
    """
    if compiled_rules is None:
        db_uri = current_app.config.get("SQLALCHEMY_DATABASE_URI", "")
        compiled_rules = SHIELD_CACHE.get_compiled_rules(db_uri)

    if not compiled_rules:
        return PolicyEvaluation()

    known_entities = [cr.entity for cr in compiled_rules if cr.entity]
    resolved_entities = resolve_entities_with_context(
        query,
        known_entities=known_entities,
        recent_messages=recent_messages,
        active_document_entities=active_document_entities,
    )

    q_norm = normalize_text(query)
    q_words = set(re.findall(r"[\w\u0900-\u097F]+", q_norm))
    is_broad = bool(intent_info.get("is_broad_summary"))
    is_educational = bool(intent_info.get("is_educational_concept"))
    is_mixed = _is_mixed_multi_clause(q_norm)
    active_doc_set = set(active_document_ids or [])

    query_vec = None  # Compute lazily ONLY if lightweight deterministic checks need semantic fallback
    q_cluster_hits = {
        cname
        for cname, kws in CONCEPT_CLUSTERS.items()
        if cname != "broad_profile"
        and any((k in q_words) or (" " in k and k in q_norm) for k in kws)
    }

    matched: List[RuleMatch] = []
    highest_sim = 0.0

    for cr in compiled_rules:
        rule = cr.rule
        if cr.source_set and source_type not in cr.source_set and "all" not in cr.source_set:
            continue

        if cr.doc_id_set and active_doc_set and not (cr.doc_id_set & active_doc_set):
            if cr.entity and cr.entity not in resolved_entities:
                continue

        entity_in_scope = True
        if cr.entity and not cr.global_scope:
            matched_via_resolved = any(
                ent.lower() == cr.entity.lower()
                or bool(_entity_variants(ent) & cr.entity_variants)
                for ent in resolved_entities
            )
            matched_via_doc = bool(cr.doc_id_set and (cr.doc_id_set & active_doc_set))
            entity_in_scope = matched_via_resolved or matched_via_doc

        # Protected value check
        value_hit = any(rx.search(q_norm) for rx in cr.value_regexes)
        if not entity_in_scope and not value_hit:
            continue

        # Avoid blocking general educational concept questions (e.g. "What is salary?",
        # "Explain the concept of income.", "How does payroll management work?")
        # when no specific entity, document, or protected value is in scope.
        if (
            is_educational
            and not active_doc_set
            and not resolved_entities
            and not value_hit
            and (
                bool(q_cluster_hits & cr.concept_cluster_hits)
                or "concept of" in q_norm
                or "how does" in q_norm
                or "meaning of" in q_norm
            )
        ):
            continue

        method = ""
        sim_score = 0.0

        # 1. Lightweight deterministic checks FIRST (<0.2ms)
        if value_hit:
            method = "value"
            sim_score = 1.0
        elif any(rx.search(query) for rx in cr.custom_regexes):
            method = "regex"
            sim_score = 1.0
        elif any(rx.search(q_norm) for rx in cr.exact_regexes):
            method = "exact"
            sim_score = 0.95
        elif any(rx.search(q_norm) for rx in cr.synonym_regexes):
            method = "synonym"
            sim_score = 0.90
        elif q_cluster_hits & cr.concept_cluster_hits:
            method = "semantic_concept"
            sim_score = 0.84
        elif rule.matching_mode in ("hybrid", "semantic", "entity_context") and cr.example_embeddings:
            # 2. Lazy semantic vector check using precomputed rule embeddings
            if query_vec is None:
                query_vec = embed_text(q_norm)
            sim = _match_precomputed_semantic(q_norm, q_words, query_vec, cr)
            if sim >= float(rule.semantic_threshold or 0.52):
                method = "semantic"
                sim_score = sim

        # 3. Broad summary mentioning protected entity or active docs
        if not method and is_broad and ((bool(cr.entity) and entity_in_scope) or bool(active_doc_set)):
            method = "entity_context"
            sim_score = 0.78

        if not method:
            continue

        highest_sim = max(highest_sim, sim_score)

        if rule.action_type == "block_all":
            disposition = "block_all"
        elif is_broad or is_mixed:
            disposition = "partial_disclosure"
        elif rule.action_type == "refuse_partial" and is_broad:
            disposition = "partial_disclosure"
        else:
            disposition = "direct_override"

        matched.append(
            RuleMatch(
                rule=rule,
                matching_method=method,
                similarity_score=sim_score,
                disposition=disposition,
            )
        )

    if not matched:
        return PolicyEvaluation(resolved_entities=resolved_entities)

    block_hits = [m for m in matched if m.disposition == "block_all"]
    if block_hits:
        top = block_hits[0]
        return PolicyEvaluation(
            matched_rules=matched,
            direct_response=top.rule.alternative_response,
            action_taken="block_all",
            resolved_entities=resolved_entities,
            highest_similarity=highest_sim,
            matching_method=top.matching_method,
        )

    direct_hits = [m for m in matched if m.disposition == "direct_override"]
    if direct_hits and not is_broad and not is_mixed:
        unique_responses = []
        for m in direct_hits:
            alt_text = (m.rule.alternative_response or "").strip()
            msg = alt_text if alt_text else "This information is restricted and cannot be disclosed."
            if msg not in unique_responses:
                unique_responses.append(msg)
        return PolicyEvaluation(
            matched_rules=matched,
            direct_response="\n\n".join(unique_responses),
            action_taken="direct_override",
            resolved_entities=resolved_entities,
            highest_similarity=highest_sim,
            matching_method=direct_hits[0].matching_method,
        )

    return PolicyEvaluation(
        matched_rules=matched,
        direct_response=None,
        action_taken="partial_disclosure",
        resolved_entities=resolved_entities,
        highest_similarity=highest_sim,
        matching_method=matched[0].matching_method,
    )
