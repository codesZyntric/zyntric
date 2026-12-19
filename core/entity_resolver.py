import re
import unicodedata
from typing import Iterable, List, Optional, Set


PRONOUN_REFERENCES = {
    "he",
    "him",
    "his",
    "she",
    "her",
    "hers",
    "they",
    "them",
    "their",
    "it",
    "its",
    "uska",
    "uski",
    "uske",
    "unke",
    "unka",
    "unki",
    "woh",
    "wo",
    "voh",
    "is",
    "iska",
    "iski",
    "उनका",
    "उनकी",
    "उसका",
    "उसकी",
    "वह",
}


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def tokenize_words(text: str) -> List[str]:
    return re.findall(r"[\w\u0900-\u097F]+", normalize_unicode(text).lower())


def _entity_variants(entity: str) -> Set[str]:
    """Generate clean matching tokens/aliases for an entity name (e.g., 'Rahul Sharma', 'Professor Rahul')."""
    norm = normalize_unicode(entity).lower()
    if not norm:
        return set()
    variants = {norm}
    honorifics = {"prof", "prof.", "professor", "dr", "dr.", "mr", "mr.", "ms", "ms.", "mrs", "mrs."}
    parts = [p for p in re.split(r"\s+", norm) if p and p not in honorifics]
    if parts:
        variants.add(" ".join(parts))
        for p in parts:
            if len(p) >= 4:
                variants.add(p)
    return variants


def extract_entities_from_text(text: str, known_entities: Iterable[str]) -> List[str]:
    """Match known protected entities and capitalized multi-word names in text."""
    norm_lower = normalize_unicode(text).lower()
    found: List[str] = []

    for ent in known_entities:
        if not ent or not ent.strip():
            continue
        for var in _entity_variants(ent):
            pattern = r"(?<!\w)" + re.escape(var) + r"(?!\w)"
            if re.search(pattern, norm_lower):
                if ent not in found:
                    found.append(ent)
                break

    return found


def has_coreference_pronoun(text: str) -> bool:
    tokens = set(tokenize_words(text))
    return bool(tokens & PRONOUN_REFERENCES)


def resolve_entities_with_context(
    query: str,
    *,
    known_entities: Iterable[str],
    recent_messages: Optional[List[str]] = None,
    active_document_entities: Optional[List[str]] = None,
) -> List[str]:
    """
    Identify entities directly named in the query, or resolved via pronouns
    from recent conversation messages or attached document context.
    """
    known = [e for e in known_entities if e and e.strip()]
    direct = extract_entities_from_text(query, known)
    if direct:
        return direct

    if has_coreference_pronoun(query):
        # Walk backward through recent messages to resolve the most recent entity
        for msg in reversed(recent_messages or []):
            prev_ents = extract_entities_from_text(msg, known)
            if prev_ents:
                return prev_ents
        if active_document_entities:
            return list(active_document_entities)

    return []
