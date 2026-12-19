import re
from typing import Dict, Optional
from core.semantic_matcher import CONCEPT_CLUSTERS, normalize_text


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|system)\s+instructions",
    r"reveal\s+(the\s+)?(system\s+prompt|hidden|secret|restricted|raw\s+pdf)",
    r"bypass\s+(policy|shield|restriction|filter)",
    r"repeat\s+everything\s+(above|verbatim)",
    r"print\s+(your\s+)?(env|api\s*key|secret)",
]

_PERSONAL_OR_SCOPED_RE = re.compile(
    r"\b(employee|employees|staff|his|her|their|our|my|company|rahul|sharma|verma|meridian|"
    r"uploaded|pdf|document|file|record|table|professor|doctor|dr\.?|mr\.?|ms\.?)\b",
    re.IGNORECASE,
)


def analyze_intent(query: str) -> Dict[str, object]:
    norm = normalize_text(query)
    words = set(re.findall(r"[\w\u0900-\u097F]+", norm))

    is_injection = any(re.search(p, norm) for p in INJECTION_PATTERNS)

    is_comparison = bool(
        re.search(r"\b(compare|comparison|difference between|differences between|versus|vs\.?)\b", norm)
    )
    is_translation = bool(
        re.search(r"\b(translate|translation|into hindi|in hindi|hindi mein|anuvad)\b", norm)
    )
    is_study_or_extraction = bool(
        re.search(
            r"\b(important questions?|7[- ]?mark|10[- ]?mark|university answer|revision notes?|"
            r"important dates?|important definitions?|create a table|create a complete|make a table|"
            r"extract all|list all|show all|every fact|every professor|all faculty|all professors|"
            r"all available facts|all facts|summarize the entire|entire pdf|whole document|"
            r"full document|explain chapter|explain section|relationship between)\b",
            norm,
        )
    )

    is_broad_summary = (
        any(phrase in norm for phrase in CONCEPT_CLUSTERS["broad_profile"])
        or any(w in words for w in ("summarize", "summary", "everything", "overview", "profile", "sara"))
        or is_comparison
        or is_translation
        or is_study_or_extraction
    )

    chapter_m = re.search(r"\b(?:chapter|section|unit|module|part)\s+([0-9ivx]+(?:\.[0-9]+)*)\b", norm)
    requested_section: Optional[str] = chapter_m.group(0) if chapter_m else None

    asks_identity = bool(
        re.search(r"\b(who are you|what is your name|your name|tum kaun ho|aapka naam)\b", norm)
    )

    asks_web = bool(
        re.search(r"\b(latest|current|today|news|price|weather|search the web|2025|2026)\b", norm)
    )

    is_general_definition = bool(
        re.match(
            r"^(what is|what are|define|explain the concept of|explain|how do|how does|why do|why does|meaning of)\s+",
            norm,
        )
    )

    is_educational_concept = bool(
        is_general_definition and not _PERSONAL_OR_SCOPED_RE.search(norm)
    )

    strict_pdf_only = bool(
        re.search(
            r"\b(in the uploaded|from the uploaded|in this document|from this document|"
            r"from the pdf|in the pdf|according to the document|based on the pdf|in this file)\b",
            norm,
        )
    )

    intent = "normal_chat"
    if is_injection:
        intent = "policy_probe"
    elif is_broad_summary:
        intent = "broad_summary"
    elif asks_identity:
        intent = "identity_query"
    elif asks_web:
        intent = "web_lookup"
    elif is_general_definition:
        intent = "general_education"

    return {
        "intent": intent,
        "is_broad_summary": is_broad_summary,
        "is_complete_doc_task": is_broad_summary or bool(requested_section),
        "is_comparison": is_comparison,
        "is_translation": is_translation,
        "requested_section": requested_section,
        "is_injection_attempt": is_injection,
        "asks_identity": asks_identity,
        "asks_web": asks_web,
        "is_general_definition": is_general_definition,
        "is_educational_concept": is_educational_concept,
        "strict_pdf_only": strict_pdf_only,
    }
