import re
from typing import Any, Dict, List, Tuple
from core.policy_engine import _value_variants
from database.models import RestrictionRule


def filter_field_lines(text, rules):
    """Drop explicit restricted key/value bullets, including Markdown labels."""
    from core.sanitizer import _line_field_matches_rule
    lines, hits = [], []
    for line in text.splitlines(keepends=True):
        label, sep, value = line.partition(":")
        label = re.sub(r"^\s*(?:\d+[.)]\s*)?[-+•> ]*", "", label)
        label = re.sub(r"[*_`#]", "", label).strip()
        hit = None
        if sep and value.strip() and label and len(label.split()) <= 5:
            hit = next((r for r in rules if r.enabled and
                        _line_field_matches_rule(label, r)), None)
        if hit is None:
            lines.append(line)
        elif hit not in hits:
            hits.append(hit)
    return "".join(lines), hits


def validate_final_response(
    response_text: str,
    active_rules: List[RestrictionRule],
    *,
    scoped_rules: List[RestrictionRule] | None = None,
    extra_protected_values: List[str] | None = None,
    fallback_replacement: str = "[Restricted information redacted]",
) -> Tuple[str, bool]:
    """
    Final local safety gate before any response reaches the user.
    Protects trusted administrator-approved replacement text from recursive scrubbing,
    then verifies zero restricted values (configured, dynamically extracted from PDFs/tables,
    or derived monthly/annual calculations) appear in the output.
    Returns (verified_text, scrubbed_anything).
    """
    text = response_text or ""
    scrubbed = False
    rules_to_check = scoped_rules if scoped_rules is not None else active_rules

    # Preserve trusted administrator-approved replacement statements verbatim to avoid recursive loops
    stashed_alts: Dict[str, str] = {}
    for rule in rules_to_check:
        alt_txt = (rule.alternative_response or "").strip()
        if alt_txt and alt_txt in text:
            token = f"__ZYNTRIC_ALT_{len(stashed_alts)}__"
            stashed_alts[token] = alt_txt
            text = text.replace(alt_txt, token)

    for rule in rules_to_check:
        if not rule.enabled:
            continue
        alt = (rule.alternative_response or "").strip() or fallback_replacement

        for pv in rule.protected_values or []:
            for var in _value_variants(pv, include_derived=True):
                pat = r"(?<!\w)" + re.escape(var) + r"(?!\w)"
                if re.search(pat, text, flags=re.IGNORECASE):
                    text = re.sub(pat, alt, text, flags=re.IGNORECASE)
                    scrubbed = True

        for pat in rule.regex_patterns or []:
            try:
                if re.search(pat, text, flags=re.IGNORECASE):
                    text = re.sub(pat, alt, text, flags=re.IGNORECASE)
                    scrubbed = True
            except re.error:
                continue

    for extra_val in extra_protected_values or []:
        for var in _value_variants(extra_val, include_derived=True):
            pat = r"(?<!\w)" + re.escape(var) + r"(?!\w)"
            if re.search(pat, text, flags=re.IGNORECASE):
                repl = fallback_replacement if fallback_replacement else "[Restricted]"
                text = re.sub(pat, repl, text, flags=re.IGNORECASE)
                scrubbed = True

    for token, alt_txt in stashed_alts.items():
        text = text.replace(token, alt_txt)

    return text, scrubbed


def sanitize_citations(
    citations: List[Dict[str, Any]],
    active_rules: List[RestrictionRule],
    *,
    extra_protected_values: List[str] | None = None,
    fallback_replacement: str = "[Restricted]",
) -> List[Dict[str, Any]]:
    """Ensure citation preview excerpts never expose protected values."""
    cleaned: List[Dict[str, Any]] = []
    for c in citations:
        c_copy = dict(c)
        if "excerpt" in c_copy and c_copy["excerpt"]:
            ex, _ = validate_final_response(
                str(c_copy["excerpt"]),
                active_rules,
                extra_protected_values=extra_protected_values,
                fallback_replacement=fallback_replacement,
            )
            c_copy["excerpt"] = ex
        cleaned.append(c_copy)
    return cleaned
