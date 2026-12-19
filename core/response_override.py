from typing import List
from database.models import RestrictionRule


def apply_approved_overrides(
    response_text: str,
    triggered_rules: List[RestrictionRule],
) -> str:
    """
    Deterministically guarantee that administrator-approved alternative statements
    appear verbatim in the final response when partial disclosure rules apply.
    """
    text = (response_text or "").strip()
    if not triggered_rules:
        return text

    for rule in triggered_rules:
        if not rule.enabled or rule.action_type == "remove":
            continue
        alt = (rule.alternative_response or "").strip()
        if alt and alt.lower() not in text.lower():
            if text:
                text = f"{text}\n\n{alt}"
            else:
                text = alt

    return text
