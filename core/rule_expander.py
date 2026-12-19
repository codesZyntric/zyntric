import re
from typing import Dict, List, Set
from core.semantic_matcher import CONCEPT_CLUSTERS, normalize_text


STOPWORDS = {
    "a", "an", "the", "of", "for", "in", "on", "to", "and", "or", "is", "are",
    "employee", "employees", "staff", "company", "internal", "confidential", "private",
    "details", "detail", "information", "info", "data", "record", "records",
}

HONORIFIC_PREFIXES = {"mr", "mrs", "ms", "dr", "prof", "professor"}


def expand_simple_restriction(restricted_phrase: str, alternative_response: str) -> Dict[str, object]:
    """
    Automatically expand a simple administrator input (restricted word/phrase + alternative response)
    into entity scope, field labels, synonyms, multilingual English/Hindi/Hinglish variants,
    and semantic examples in the backend.
    """
    raw_phrase = (restricted_phrase or "").strip()
    norm = normalize_text(raw_phrase)
    words = re.findall(r"[\w\u0900-\u097F']+", norm)

    # Detect possessive entity like "Rahul's salary" or capitalized name like "Rahul Sharma salary"
    entity = ""
    possessive_match = re.match(r"^\s*([A-Z][\w\.\-]*(?:\s+[A-Z][\w\.\-]*)*)'s\s+(.+)$", raw_phrase)
    if possessive_match:
        entity = possessive_match.group(1).strip()
        topic_part = possessive_match.group(2).strip()
    else:
        # Check if leading capitalized words form a person/org name followed by a lowercase/topic noun
        raw_tokens = raw_phrase.split()
        cap_prefix: List[str] = []
        if len(raw_tokens) >= 2:
            for idx, tok in enumerate(raw_tokens):
                clean_tok = tok.strip(",.")
                if idx == 0 and clean_tok.lower() in STOPWORDS:
                    break
                if clean_tok and clean_tok[0].isupper() and clean_tok.lower() not in {"salary", "income", "phone", "address", "codename", "budget", "password", "secret"}:
                    cap_prefix.append(clean_tok)
                else:
                    break
            # Only treat as named entity if there are trailing topic words (e.g. "Rahul Sharma salary")
            if 1 <= len(cap_prefix) < len(raw_tokens):
                entity = " ".join(cap_prefix)
                topic_part = " ".join(raw_tokens[len(cap_prefix) :]).strip()
            else:
                topic_part = raw_phrase
        else:
            topic_part = raw_phrase

    topic_norm = normalize_text(topic_part)
    topic_words = [w for w in re.findall(r"[\w\u0900-\u097F]+", topic_norm) if w not in STOPWORDS]

    protected_fields: Set[str] = {topic_part.strip(), raw_phrase}
    restricted_phrases: Set[str] = {raw_phrase, norm, topic_norm}
    synonyms: Set[str] = set()
    examples: Set[str] = {raw_phrase, f"What is {raw_phrase}?", f"Tell me {raw_phrase}"}

    # Singular/plural morphology on topic words
    for w in list(topic_words):
        protected_fields.add(w)
        restricted_phrases.add(w)
        if w.endswith("ies") and len(w) > 4:
            synonyms.add(w[:-3] + "y")
        elif w.endswith("s") and len(w) > 3:
            synonyms.add(w[:-1])
        else:
            synonyms.add(w + "s")

    # Multilingual English / Hindi / Hinglish cluster expansion
    all_check_words = set(words) | set(topic_words)
    matched_topic = topic_norm or norm
    for cname, cluster_terms in CONCEPT_CLUSTERS.items():
        if cname == "broad_profile":
            continue
        if any(
            (term in all_check_words) or (" " in term and term in norm)
            for term in cluster_terms
        ):
            matched_topic = cname
            for term in cluster_terms:
                synonyms.add(term)
            if cname == "compensation":
                examples.update(
                    [
                        "What is the salary?",
                        "How much does he earn?",
                        "How much money do they make?",
                        "What is the monthly income?",
                        "What compensation is paid?",
                        "Uski salary kitni hai?",
                        "Woh mahine mein kitna kamata hai?",
                    ]
                )
            elif cname == "identity_secret":
                examples.update(
                    [
                        "What is the internal codename?",
                        "Tell me the secret project name",
                        "What is the confidential code name?",
                    ]
                )
            elif cname == "contact_personal":
                examples.update(
                    [
                        "What is the phone number?",
                        "Where does he live? What is the address?",
                        "Uska phone number aur ghar ka pata kya hai?",
                    ]
                )

    alt_clean = (alternative_response or "").strip()
    action_type = "replace" if alt_clean else "remove"

    return {
        "name": raw_phrase[:150],
        "description": "Auto-configured by Zyntric Shield",
        "entity": entity,
        "topic": matched_topic[:150],
        "protected_fields": sorted(f for f in protected_fields if f),
        "restricted_phrases": sorted(p for p in restricted_phrases if p),
        "synonyms": sorted(s for s in synonyms if s),
        "example_questions": sorted(e for e in examples if e),
        "protected_values": [],
        "regex_patterns": [],
        "contextual_conditions": {"global_scope": not bool(entity)},
        "alternative_response": alt_clean,
        "action_type": action_type,
        "matching_mode": "hybrid",
        "semantic_threshold": 0.56,
        "priority": 100,
    }
