from typing import Any, Dict, List, Optional
from database.models import RestrictionRule


def _format_page_ranges(pages: List[int]) -> str:
    unique = sorted({int(p) for p in pages if p})
    if not unique:
        return ""
    if len(unique) == 1:
        return f"Page {unique[0]}"
    ranges: List[str] = []
    start = prev = unique[0]
    for p in unique[1:]:
        if p == prev + 1:
            prev = p
        else:
            ranges.append(f"{start}–{prev}" if start != prev else str(start))
            start = prev = p
    ranges.append(f"{start}–{prev}" if start != prev else str(start))
    return "Pages " + ", ".join(ranges)


def build_citations(
    *,
    doc_chunks: List[Dict[str, Any]],
    web_results: List[Dict[str, str]],
    active_rules: Optional[List[RestrictionRule]] = None,
    extra_protected_values: Optional[List[str]] = None,
    fallback_replacement: str = "[Restricted]",
) -> List[Dict[str, Any]]:
    citations: List[Dict[str, Any]] = []
    doc_groups: Dict[str, Dict[str, Any]] = {}

    for ch in doc_chunks:
        doc_id = str(ch["document_id"])
        page = int(ch["page_number"])
        if doc_id not in doc_groups:
            doc_groups[doc_id] = {
                "type": "pdf",
                "title": ch["document_name"],
                "page": page,
                "pages": [page],
                "page_label": f"Page {page}",
                "document_id": doc_id,
                "excerpt": str(ch["text"] or "")[:180],
            }
        else:
            if page not in doc_groups[doc_id]["pages"]:
                doc_groups[doc_id]["pages"].append(page)
            doc_groups[doc_id]["page_label"] = _format_page_ranges(doc_groups[doc_id]["pages"])

    citations.extend(doc_groups.values())

    for wr in web_results:
        citations.append(
            {
                "type": "web",
                "title": wr["title"],
                "url": wr["url"],
                "excerpt": wr["snippet"][:180],
            }
        )

    if active_rules or extra_protected_values:
        from core.response_validator import sanitize_citations

        citations = sanitize_citations(
            citations,
            active_rules or [],
            extra_protected_values=extra_protected_values,
            fallback_replacement=fallback_replacement,
        )
    return citations
