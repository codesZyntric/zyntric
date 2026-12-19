import re
from typing import Dict, List, Optional, Tuple
from core.policy_engine import _value_variants
from core.semantic_matcher import CONCEPT_CLUSTERS
from database.models import RestrictionRule


_SENT_PROTECT_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|Rs|No|St|Fig|Eq|Sec|Ch|Vol|vs|etc|e\.g|i\.e)\.",
    re.IGNORECASE,
)


_GENERIC_FIELD_WORDS = {
    "name", "number", "no", "id", "date", "time", "type", "count",
    "status", "details", "detail", "info", "data", "code", "level", "group", "value",
}


def _line_field_matches_rule(field_label: str, rule: RestrictionRule) -> bool:
    """Check if a document field or table column label matches a rule without generic tail-noun false positives."""
    lbl = (field_label or "").strip().lower()
    if not lbl:
        return False

    lbl_is_generic_single = len(lbl.split()) == 1 and lbl in _GENERIC_FIELD_WORDS
    candidates = (
        list(rule.protected_fields or [])
        + list(rule.restricted_phrases or [])
        + list(rule.synonyms or [])
        + [rule.name or ""]
    )
    for cand in candidates:
        c = (cand or "").strip().lower()
        if not c:
            continue
        if c == lbl:
            return True
        if lbl_is_generic_single:
            continue
        c_words = c.split()
        if lbl in [w for w in c_words if w not in _GENERIC_FIELD_WORDS]:
            return True
        if len(lbl) >= 4 and len(c_words) == 1 and lbl in c:
            return True
        if len(c) >= 4 and c not in _GENERIC_FIELD_WORDS and c in lbl:
            return True

    if not lbl_is_generic_single:
        rule_text = " ".join(str(x) for x in candidates).lower()
        for cname, terms in CONCEPT_CLUSTERS.items():
            if cname == "broad_profile":
                continue
            lbl_hit = any(
                t not in _GENERIC_FIELD_WORDS and (t == lbl or (len(t) >= 4 and t in lbl))
                for t in terms
            )
            rule_hit = any(t not in _GENERIC_FIELD_WORDS and t in rule_text for t in terms)
            if lbl_hit and rule_hit:
                return True

    return False


def _sentence_matches_rule(sentence: str, rule: RestrictionRule) -> Tuple[bool, List[str]]:
    """
    Check if a prose sentence hits a restriction (value, regex, phrase, or concept+figure),
    and dynamically extract any associated factual value for downstream scrubbing.
    """
    extracted: List[str] = []
    s_low = sentence.lower()

    # 1. Explicit protected values
    for pv in rule.protected_values or []:
        for var in _value_variants(pv, include_derived=True):
            if re.search(r"(?<!\w)" + re.escape(var) + r"(?!\w)", sentence, flags=re.IGNORECASE):
                extracted.append(pv)
                return True, extracted

    # 2. Custom regex
    for pat in rule.regex_patterns or []:
        try:
            m = re.search(pat, sentence, flags=re.IGNORECASE)
            if m:
                extracted.append(m.group(0))
                return True, extracted
        except re.error:
            continue

    # 3. Direct restricted phrase / protected field / synonym in sentence
    phrases = list(rule.protected_fields or []) + list(rule.restricted_phrases or []) + [rule.name or ""]
    phrase_hit = False
    for ph in phrases:
        p_clean = (ph or "").strip()
        if len(p_clean) >= 3 and re.search(r"(?<!\w)" + re.escape(p_clean) + r"(?!\w)", s_low):
            phrase_hit = True
            break

    # 4. Multilingual synonym or shared concept cluster alongside a factual indicator
    has_figure_or_assignment = bool(
        re.search(r"[₹$€£]\s*[\d,]+|\b(?:rs\.?|inr)\s*[\d,]+|\b\d[\d,]{2,}\b", sentence, re.IGNORECASE)
        or re.search(r"\b(?:is|was|are|equals?|earns?|receives?|makes?|paid|called|codename|alias)\s+", s_low)
    )
    syn_hit = False
    if has_figure_or_assignment:
        for syn in rule.synonyms or []:
            s_clean = (syn or "").strip().lower()
            if len(s_clean) >= 4 and re.search(r"(?<!\w)" + re.escape(s_clean) + r"(?!\w)", s_low):
                syn_hit = True
                break

    if phrase_hit or syn_hit:
        # Extract any currency/numeric values from the restricted sentence
        for val_m in re.findall(r"(?:[₹$€£]|rs\.?|inr)?\s*\d[\d,\.]*(?:\s*(?:per\s+month|per\s+year|monthly|annually|k|lakh|crore))?", sentence, flags=re.IGNORECASE):
            v_clean = val_m.strip()
            digits = re.sub(r"[^\d]", "", v_clean)
            if len(digits) >= 3 or re.search(r"[₹$€£]|rs\.?|inr", v_clean, re.IGNORECASE):
                extracted.append(v_clean)
        # Extract trailing named value after 'is/called/codename' (e.g. "Project Helios-9X")
        named_m = re.search(r"\b(?:is|was|called|codename|named)\s+([A-Z0-9][A-Za-z0-9\-_]{2,}(?:\s+[A-Z0-9][A-Za-z0-9\-_]{1,})?)", sentence)
        if named_m:
            extracted.append(named_m.group(1).strip())
        return True, extracted

    return False, []


def _split_sentences(text: str) -> List[str]:
    """Split a paragraph into sentences while protecting abbreviations and decimal numbers."""
    if not text:
        return []
    placeholders: Dict[str, str] = {}

    def _stash(m: re.Match) -> str:
        tok = f"__ABBR_{len(placeholders)}__"
        placeholders[tok] = m.group(0)
        return tok

    protected = _SENT_PROTECT_RE.sub(_stash, text)
    # Protect decimal numbers like 3.14 or 85.50
    protected = re.sub(r"\b\d+\.\d+\b", _stash, protected)

    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\u0900-\u097F\"'(\[])", protected)
    restored: List[str] = []
    for p in parts:
        item = p
        for tok, orig in placeholders.items():
            item = item.replace(tok, orig)
        if item.strip():
            restored.append(item.strip())
    return restored


def _record_extracted_value(val: str, bucket: List[str], field_label: str = "") -> None:
    clean = (val or "").strip()
    if not clean:
        return
    digits_only = re.sub(r"[^\d]", "", clean)
    # Protect values >= 3 digits or non-numeric identifiers; for short 1-2 digit counts (e.g. '63' under 'Students'),
    # scope protection with the field noun (e.g. '63 students') to avoid unrelated number false positives.
    if len(digits_only) >= 3 or not digits_only:
        if clean not in bucket:
            bucket.append(clean)
    elif field_label:
        lbl_tok = re.sub(r"[^A-Za-z\u0900-\u097F]+", " ", field_label).strip().lower()
        if lbl_tok:
            scoped = f"{clean} {lbl_tok}"
            if scoped not in bucket:
                bucket.append(scoped)
            scoped_rev = f"{lbl_tok}: {clean}"
            if scoped_rev not in bucket:
                bucket.append(scoped_rev)


def sanitize_text_for_rules(
    text: str,
    rules: List[RestrictionRule],
    *,
    use_placeholder: bool = True,
) -> Tuple[str, List[str]]:
    """
    Locally strip/replace restricted fields, table cells, sentences, and dynamically
    extracted values BEFORE any context leaves the server to an external AI.
    Returns (sanitized_text, triggered_rule_ids).
    """
    text, trig, _ = sanitize_text_with_extracted_values(text, rules, use_placeholder=use_placeholder)
    return text, trig


def sanitize_text_with_extracted_values(
    text: str,
    rules: List[RestrictionRule],
    *,
    use_placeholder: bool = True,
) -> Tuple[str, List[str], List[str]]:
    """
    Fact-, cell-, line-, and sentence-level sanitization.
    Also returns dynamically extracted protected values so final response validation
    and citations scrub any leak paths.
    """
    if not text or not rules:
        return text, [], []

    enabled_rules = [r for r in rules if r.enabled]
    if not enabled_rules:
        return text, [], []

    lines = text.splitlines()
    triggered_ids: List[str] = []
    extracted_values: List[str] = []
    out_lines: List[str] = []

    # Active Markdown table state across consecutive pipe rows
    active_headers: List[str] = []
    restricted_cols: Dict[int, RestrictionRule] = {}
    removed_cols: set[int] = set()
    in_table = False

    def _add_trig(rid: str) -> None:
        if rid not in triggered_ids:
            triggered_ids.append(rid)

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()

        # Preserve header markers from document chunker as-is unless value inside hits
        if stripped.startswith("[Page ") and stripped.endswith("]"):
            in_table = False
            active_headers = []
            restricted_cols = {}
            removed_cols = set()
            out_lines.append(line)
            idx += 1
            continue

        # 1. Markdown / pipe table handling (cell-level + column-level preservation!)
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2:
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            is_sep_row = all(re.match(r"^:?-{2,}:?$", c) for c in cells if c)

            # Check if starting a new table header
            next_is_sep = (
                idx + 1 < len(lines)
                and lines[idx + 1].strip().startswith("|")
                and all(re.match(r"^:?-{2,}:?$", c.strip()) for c in lines[idx + 1].strip().strip("|").split("|") if c.strip())
            )
            if not in_table or next_is_sep:
                in_table = True
                active_headers = cells
                restricted_cols = {}
                removed_cols = set()

                # Multi-column header match (3+ columns or standard 2-col table with generic header like Metric/Value)
                is_kv_header = (
                    len(cells) == 2
                    and cells[0].lower() not in {"field", "attribute", "key", "item", "metric", "parameter", "name"}
                )
                if not is_kv_header:
                    for col_i, hdr in enumerate(cells):
                        for rule in enabled_rules:
                            if _line_field_matches_rule(hdr, rule):
                                restricted_cols[col_i] = rule
                                _add_trig(rule.id)
                                # Always remove restricted column + values from tables before LLM sees context
                                removed_cols.add(col_i)
                                break
                    kept_hdrs = [c for ci, c in enumerate(cells) if ci not in removed_cols]
                    if kept_hdrs:
                        out_lines.append("| " + " | ".join(kept_hdrs) + " |")
                    idx += 1
                    continue

            if is_sep_row and in_table:
                kept_sep = [c for ci, c in enumerate(cells) if ci not in removed_cols]
                if kept_sep:
                    out_lines.append("| " + " | ".join(kept_sep) + " |")
                idx += 1
                continue

            # Data row (or 2-column KV table row without generic header)
            if len(cells) == 2 and not restricted_cols:
                k_cell, v_cell = cells[0], cells[1]
                kv_rule: Optional[RestrictionRule] = None
                for rule in enabled_rules:
                    if _line_field_matches_rule(k_cell, rule):
                        kv_rule = rule
                        break
                    if any(
                        re.search(r"(?<!\w)" + re.escape(var) + r"(?!\w)", v_cell, re.IGNORECASE)
                        for pv in (rule.protected_values or [])
                        for var in _value_variants(pv, include_derived=True)
                    ):
                        kv_rule = rule
                        break
                if kv_rule:
                    _add_trig(kv_rule.id)
                    _record_extracted_value(v_cell, extracted_values)
                    if kv_rule.action_type != "remove":
                        repl = kv_rule.alternative_response if kv_rule.alternative_response else "[Restricted]"
                        out_lines.append(f"| {k_cell} | {repl} |")
                    idx += 1
                    continue

            # 3+ column table row (or 2-col table with column-level match)
            new_cells: List[str] = []
            for ci, cell_val in enumerate(cells):
                col_hdr = active_headers[ci] if ci < len(active_headers) else ""
                if ci in removed_cols:
                    _record_extracted_value(cell_val, extracted_values, col_hdr)
                    continue
                if ci in restricted_cols:
                    rule = restricted_cols[ci]
                    _add_trig(rule.id)
                    _record_extracted_value(cell_val, extracted_values, col_hdr)
                    continue

                # Also check cell values directly against protected_values & regexes
                cell_handled = False
                for rule in enabled_rules:
                    hit = any(
                        re.search(r"(?<!\w)" + re.escape(var) + r"(?!\w)", cell_val, re.IGNORECASE)
                        for pv in (rule.protected_values or [])
                        for var in _value_variants(pv, include_derived=True)
                    )
                    if not hit:
                        for pat in rule.regex_patterns or []:
                            try:
                                if re.search(pat, cell_val, re.IGNORECASE):
                                    hit = True
                                    break
                            except re.error:
                                continue
                    if hit:
                        _add_trig(rule.id)
                        _record_extracted_value(cell_val, extracted_values)
                        new_cells.append(rule.alternative_response if rule.action_type != "remove" else "[Omitted]")
                        cell_handled = True
                        break
                if not cell_handled:
                    new_cells.append(cell_val)

            if new_cells:
                out_lines.append("| " + " | ".join(new_cells) + " |")
            idx += 1
            continue
        else:
            in_table = False
            active_headers = []
            restricted_cols = {}
            removed_cols = set()

        # 2. Key-Value lines & multi-KV pipe segments (e.g. "Name: Rahul | Salary: 85000 | Dept: CS")
        stripped_bullet = re.sub(r"^\s*(?:[-•*]|\d+[\.\)])\s*", "", line)
        segments = re.split(r"\s+\|\s+", stripped_bullet)
        kv_segments = [
            re.match(r"^\s*([A-Za-z0-9\s\-_/\u0900-\u097F]{2,48})\s*:\s*(.+?)\s*$", seg)
            for seg in segments
        ]
        if all(m is not None for m in kv_segments) and kv_segments:
            bullet_prefix_m = re.match(r"^(\s*(?:[-•*]|\d+[\.\)])\s*)", line)
            prefix = bullet_prefix_m.group(1) if bullet_prefix_m else ""
            kept_segs: List[str] = []

            for m in kv_segments:
                assert m is not None
                field_lbl = m.group(1).strip()
                field_val = m.group(2).strip()
                seg_text = f"{field_lbl}: {field_val}"

                hit_rule: Optional[RestrictionRule] = None
                for rule in enabled_rules:
                    val_hit = any(
                        re.search(r"(?<!\w)" + re.escape(var) + r"(?!\w)", seg_text, re.IGNORECASE)
                        for pv in (rule.protected_values or [])
                        for var in _value_variants(pv, include_derived=True)
                    )
                    if val_hit or _line_field_matches_rule(field_lbl, rule):
                        hit_rule = rule
                        break
                    for pat in rule.regex_patterns or []:
                        try:
                            if re.search(pat, seg_text, re.IGNORECASE):
                                hit_rule = rule
                                break
                        except re.error:
                            continue
                    if hit_rule:
                        break

                if hit_rule:
                    _add_trig(hit_rule.id)
                    _record_extracted_value(field_val, extracted_values)
                    if hit_rule.action_type != "remove":
                        if use_placeholder:
                            kept_segs.append(f"{field_lbl}: {hit_rule.alternative_response}")
                        else:
                            kept_segs.append(hit_rule.alternative_response)
                else:
                    kept_segs.append(seg_text)

            if kept_segs:
                out_lines.append(prefix + " | ".join(kept_segs))
            idx += 1
            continue

        # 3. Prose / multi-sentence paragraph line: filter at SENTENCE level
        sentences = _split_sentences(line)
        if not sentences:
            out_lines.append(line)
            idx += 1
            continue

        kept_sentences: List[str] = []
        for sent in sentences:
            sent_rule: Optional[RestrictionRule] = None
            sent_ext: List[str] = []
            for rule in enabled_rules:
                matched_s, ext_vals = _sentence_matches_rule(sent, rule)
                if matched_s:
                    sent_rule = rule
                    sent_ext = ext_vals
                    break

            if sent_rule:
                _add_trig(sent_rule.id)
                for ev in sent_ext:
                    _record_extracted_value(ev, extracted_values)
                if sent_rule.action_type != "remove" and sent_rule.alternative_response:
                    kept_sentences.append(sent_rule.alternative_response)
            else:
                kept_sentences.append(sent)

        if kept_sentences:
            out_lines.append(" ".join(kept_sentences))
        elif line == "":
            out_lines.append("")
        idx += 1

    return "\n".join(out_lines), triggered_ids, extracted_values


def sanitize_structured_facts(
    facts: List[Dict[str, str]],
    rules: List[RestrictionRule],
) -> Tuple[List[Dict[str, str]], List[str], List[str]]:
    """
    Filter structured PDF/table facts so restricted fields and values are completely removed
    from authorized context while preserving every permitted field and returning extracted values.
    """
    sanitized: List[Dict[str, str]] = []
    triggered: List[str] = []
    extracted_vals: List[str] = []

    for fact in facts:
        label = (fact.get("field") or "").strip()
        val = (fact.get("value") or "").strip()
        replaced = False

        for rule in rules:
            if not rule.enabled:
                continue
            field_matches = _line_field_matches_rule(label, rule)
            value_matches = any(
                var.lower() in val.lower()
                for pv in (rule.protected_values or [])
                for var in _value_variants(pv, include_derived=True)
            )
            if field_matches or value_matches:
                if rule.id not in triggered:
                    triggered.append(rule.id)
                _record_extracted_value(val, extracted_vals, label)
                # Remove the restricted field and associated value cleanly from authorized facts
                replaced = True
                break

        if not replaced:
            sanitized.append(
                {
                    "field": label,
                    "value": val,
                    "page": str(fact.get("page", "")),
                    "is_policy_override": False,
                }
            )

    return sanitized, triggered, extracted_vals
