from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from typing import Any, Dict, List, Optional
from bs4 import BeautifulSoup
from flask import current_app
from urllib.parse import parse_qs, unquote, urlparse
from core.cache_manager import get_cached_web, set_cached_web
from core.policy_engine import _value_variants
from core.sanitizer import sanitize_text_with_extracted_values
from core.shield_cache import SHIELD_CACHE
from database.models import RestrictionRule
from knowledge.web_scraper import (
    fetch_safe_webpage_text,
    get_web_http_client,
    validate_safe_public_url,
)


def sanitize_search_query(query: str, rules: List[RestrictionRule]) -> str:
    """Never transmit confidential values or private document contents in external search queries."""
    clean = (query or "").strip()
    for rule in rules:
        if not rule.enabled:
            continue
        for pv in rule.protected_values or []:
            for var in _value_variants(pv):
                clean = re.sub(
                    r"(?<!\w)" + re.escape(var) + r"(?!\w)",
                    "",
                    clean,
                    flags=re.IGNORECASE,
                )
    return re.sub(r"\s+", " ", clean).strip()[:180]


def _extract_ddg_target(href: str) -> str:
    if "uddg=" in href:
        qs = parse_qs(urlparse(href).query)
        if "uddg" in qs:
            return unquote(qs["uddg"][0])
    return href


def search_web_sources(
    query: str,
    *,
    max_results: int = 3,
    fetch_pages: bool = True,
    rules: Optional[List[RestrictionRule]] = None,
) -> Dict[str, Any]:
    """
    Search public web sources using DuckDuckGo HTML endpoint, fetch readable text
    concurrently with SSRF protection + connection pooling, and apply Zyntric Shield.
    """
    if rules is None:
        try:
            db_uri = current_app.config.get("SQLALCHEMY_DATABASE_URI", "")
            rules = SHIELD_CACHE.get_raw_rules(db_uri)
        except RuntimeError:
            rules = RestrictionRule.query.filter_by(enabled=True).all()

    safe_query = sanitize_search_query(query, rules)
    if not safe_query:
        return {"results": [], "extracted_protected_values": [], "error": "Search query became empty after sanitization."}

    policy_ver = SHIELD_CACHE.version
    cached = get_cached_web(f"v{policy_ver}:{safe_query}", max_results=max_results)
    if cached is not None:
        return cached

    try:
        timeout = min(float(current_app.config.get("WEB_SEARCH_TIMEOUT_SECONDS", 4.5)), 4.5)
    except RuntimeError:
        timeout = 4.5

    results: List[Dict[str, str]] = []
    extracted_values: List[str] = []

    try:
        client = get_web_http_client(timeout=timeout)
        resp = client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": safe_query},
            headers={"User-Agent": "ZyntricSearch/1.0"},
            timeout=timeout,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        candidates: List[Dict[str, str]] = []
        for node in soup.select(".result")[: max_results * 2]:
            link_el = node.select_one("a.result__a")
            snip_el = node.select_one(".result__snippet")
            if not link_el:
                continue
            raw_href = link_el.get("href", "")
            url = _extract_ddg_target(raw_href)
            try:
                validate_safe_public_url(url)
            except Exception:
                continue

            title = " ".join(link_el.get_text(" ").split())
            snippet = " ".join(snip_el.get_text(" ").split()) if snip_el else ""
            candidates.append({"title": title, "url": url, "snippet": snippet})
            if len(candidates) >= max_results:
                break

        page_texts: Dict[str, str] = {}
        if fetch_pages and candidates:
            targets = [c["url"] for c in candidates[:2]]
            with ThreadPoolExecutor(max_workers=len(targets)) as pool:
                future_map = {
                    pool.submit(fetch_safe_webpage_text, u, timeout=min(timeout, 3.5)): u
                    for u in targets
                }
                for fut in as_completed(future_map, timeout=4.2):
                    u = future_map[fut]
                    try:
                        page_texts[u] = fut.result()
                    except Exception:
                        page_texts[u] = ""

        for cand in candidates:
            page_excerpt = page_texts.get(cand["url"], "")
            combined_raw = f"{cand['title']}\n{cand['snippet']}\n{page_excerpt}".strip()
            sanitized_text, _, ext_vals = sanitize_text_with_extracted_values(
                combined_raw, rules, use_placeholder=True
            )
            for ev in ext_vals:
                if ev not in extracted_values:
                    extracted_values.append(ev)

            results.append(
                {
                    "title": cand["title"],
                    "url": cand["url"],
                    "snippet": sanitized_text[:1200],
                }
            )
    except Exception as exc:
        return {
            "results": [],
            "extracted_protected_values": [],
            "error": f"Web search could not be completed ({type(exc).__name__}).",
        }

    out = {
        "results": results,
        "extracted_protected_values": extracted_values,
        "error": None,
    }
    if results and not extracted_values:
        set_cached_web(f"v{policy_ver}:{safe_query}", max_results=max_results, result=out)
    return out
