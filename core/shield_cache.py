import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Pattern, Set, Tuple
import numpy as np
from core.entity_resolver import _entity_variants, normalize_unicode
from core.semantic_matcher import CONCEPT_CLUSTERS, embed_text, normalize_text
from database.models import RestrictionRule


@dataclass(frozen=True)
class RuleSnapshot:
    id: str
    name: str
    description: str
    entity: str
    topic: str
    restricted_phrases: List[str]
    synonyms: List[str]
    example_questions: List[str]
    protected_values: List[str]
    protected_fields: List[str]
    regex_patterns: List[str]
    document_ids: List[str]
    source_restrictions: List[str]
    contextual_conditions: Dict[str, Any]
    alternative_response: str
    action_type: str
    matching_mode: str
    semantic_threshold: float
    priority: int
    enabled: bool

    @classmethod
    def from_orm(cls, r: RestrictionRule) -> "RuleSnapshot":
        return cls(
            id=str(r.id),
            name=str(r.name or ""),
            description=str(r.description or ""),
            entity=str(r.entity or ""),
            topic=str(r.topic or ""),
            restricted_phrases=list(r.restricted_phrases or []),
            synonyms=list(r.synonyms or []),
            example_questions=list(r.example_questions or []),
            protected_values=list(r.protected_values or []),
            protected_fields=list(r.protected_fields or []),
            regex_patterns=list(r.regex_patterns or []),
            document_ids=list(r.document_ids or []),
            source_restrictions=list(r.source_restrictions or []),
            contextual_conditions=dict(r.contextual_conditions or {}),
            alternative_response=str(r.alternative_response or ""),
            action_type=str(r.action_type or "replace"),
            matching_mode=str(r.matching_mode or "hybrid"),
            semantic_threshold=float(r.semantic_threshold or 0.52),
            priority=int(r.priority or 100),
            enabled=bool(r.enabled),
        )


@dataclass
class CompiledRule:
    rule: RuleSnapshot
    entity: str
    entity_variants: Set[str]
    global_scope: bool
    exact_regexes: List[Pattern[str]]
    synonym_regexes: List[Pattern[str]]
    value_regexes: List[Pattern[str]]
    custom_regexes: List[Pattern[str]]
    kv_field_labels: Set[str]
    concept_cluster_hits: Set[str]
    example_embeddings: List[Tuple[str, np.ndarray]]
    doc_id_set: Set[str]
    source_set: Set[str]


def _value_variants_local(val: str) -> List[str]:
    raw = normalize_unicode(val).strip()
    if not raw:
        return []
    variants = {raw, raw.lower()}
    digits_only = re.sub(r"[^\d]", "", raw)
    if digits_only and len(digits_only) >= 3:
        variants.add(digits_only)
        try:
            n = int(digits_only)
            variants.add(f"{n:,}")
            if n >= 1000 and n % 1000 == 0:
                variants.add(f"{n // 1000}k")
        except ValueError:
            pass
    return [v for v in variants if v]


class ShieldCache:
    """Thread-safe in-memory cache of active RestrictionRules with precompiled regexes and embeddings."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._version: int = 1
        self._loaded_db_uri: str | None = None
        self._loaded_signature: Tuple[Tuple[str, str], ...] | None = None
        self._compiled_rules: List[CompiledRule] = []
        self._semantic_result_cache: Dict[Tuple[int, str, Tuple[str, ...]], Tuple[float, str | None]] = {}

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def invalidate(self) -> None:
        with self._lock:
            self._version += 1
            self._loaded_signature = None
            self._compiled_rules = []
            self._semantic_result_cache.clear()

    def get_compiled_rules(self, db_uri: str = "") -> List[CompiledRule]:
        # Quick DB signature check (lightweight query only if invalidated, or single lightweight fetch)
        with self._lock:
            if self._compiled_rules and self._loaded_db_uri == db_uri and self._loaded_signature is not None:
                return self._compiled_rules

            rows: List[RestrictionRule] = (
                RestrictionRule.query.filter_by(enabled=True)
                .order_by(RestrictionRule.priority.desc(), RestrictionRule.created_at.asc())
                .all()
            )
            compiled = [self._compile_rule(r) for r in rows]
            self._compiled_rules = compiled
            self._loaded_db_uri = db_uri
            self._loaded_signature = tuple((r.id, str(r.updated_at)) for r in rows)
            return compiled

    def get_raw_rules(self, db_uri: str = "") -> List[RuleSnapshot]:
        return [cr.rule for cr in self.get_compiled_rules(db_uri)]

    def get_cached_semantic(self, key: Tuple[int, str, Tuple[str, ...]]) -> Tuple[float, str | None] | None:
        with self._lock:
            return self._semantic_result_cache.get(key)

    def set_cached_semantic(self, key: Tuple[int, str, Tuple[str, ...]], val: Tuple[float, str | None]) -> None:
        with self._lock:
            if len(self._semantic_result_cache) > 512:
                self._semantic_result_cache.clear()
            self._semantic_result_cache[key] = val

    def _compile_rule(self, orm_rule: RestrictionRule) -> CompiledRule:
        rule = RuleSnapshot.from_orm(orm_rule)
        entity = (rule.entity or "").strip()
        entity_variants = _entity_variants(entity) if entity else set()
        global_scope = bool((rule.contextual_conditions or {}).get("global_scope", False))

        exact_regexes: List[Pattern[str]] = []
        for term in (rule.restricted_phrases or []) + (rule.protected_fields or []):
            t_norm = normalize_text(term)
            if t_norm:
                exact_regexes.append(re.compile(r"(?<!\w)" + re.escape(t_norm) + r"(?!\w)"))

        synonym_regexes: List[Pattern[str]] = []
        for syn in rule.synonyms or []:
            s_norm = normalize_text(syn)
            if s_norm:
                synonym_regexes.append(re.compile(r"(?<!\w)" + re.escape(s_norm) + r"(?!\w)"))

        value_regexes: List[Pattern[str]] = []
        for pv in rule.protected_values or []:
            for var in _value_variants_local(pv):
                value_regexes.append(re.compile(r"(?<!\w)" + re.escape(var.lower()) + r"(?!\w)"))

        custom_regexes: List[Pattern[str]] = []
        for pat in rule.regex_patterns or []:
            try:
                custom_regexes.append(re.compile(pat, flags=re.IGNORECASE))
            except re.error:
                continue

        rule_corpus = " ".join(
            [
                rule.topic or "",
                " ".join(rule.protected_fields or []),
                " ".join(rule.restricted_phrases or []),
                " ".join(rule.synonyms or []),
            ]
        ).lower()
        r_words = set(re.findall(r"[\w\u0900-\u097F]+", rule_corpus))
        cluster_hits: Set[str] = set()
        for cname, kws in CONCEPT_CLUSTERS.items():
            if cname == "broad_profile":
                continue
            if any((k in r_words) or (" " in k and k in rule_corpus) for k in kws):
                cluster_hits.add(cname)

        examples = list(rule.example_questions or []) + list(rule.restricted_phrases or []) + list(rule.synonyms or [])
        example_embeddings = [
            (ex, embed_text(ex))
            for ex in examples
            if ex and ex.strip()
        ]

        kv_labels = {
            (lbl or "").strip().lower()
            for lbl in list(rule.protected_fields) + list(rule.restricted_phrases) + [rule.name]
            if (lbl or "").strip()
        }

        return CompiledRule(
            rule=rule,
            entity=entity,
            entity_variants=entity_variants,
            global_scope=global_scope,
            exact_regexes=exact_regexes,
            synonym_regexes=synonym_regexes,
            value_regexes=value_regexes,
            custom_regexes=custom_regexes,
            kv_field_labels=kv_labels,
            concept_cluster_hits=cluster_hits,
            example_embeddings=example_embeddings,
            doc_id_set=set(rule.document_ids or []),
            source_set=set(rule.source_restrictions or []),
        )


SHIELD_CACHE = ShieldCache()
