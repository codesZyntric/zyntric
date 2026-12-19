"""Thread-safe scoped TTL caches for Zyntric answers, PDF retrieval, and web search."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional, Tuple


class ScopedTTLCache:
    """Thread-safe bounded in-memory TTL cache."""

    def __init__(self, max_items: int = 256, ttl_seconds: float = 300.0) -> None:
        self._max_items = max_items
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._store: Dict[Tuple[Any, ...], Tuple[float, Any]] = {}

    def get(self, key: Tuple[Any, ...]) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at <= now:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: Tuple[Any, ...], value: Any, ttl_seconds: Optional[float] = None) -> None:
        ttl = self._ttl_seconds if ttl_seconds is None else ttl_seconds
        expires_at = time.monotonic() + max(0.5, ttl)
        with self._lock:
            if len(self._store) >= self._max_items:
                # Evict oldest inserted item(s)
                now = time.monotonic()
                expired_keys = [k for k, (exp, _) in self._store.items() if exp <= now]
                for k in expired_keys:
                    self._store.pop(k, None)
                if len(self._store) >= self._max_items:
                    oldest_key = next(iter(self._store))
                    self._store.pop(oldest_key, None)
            self._store[key] = (expires_at, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


_VERSION_LOCK = threading.Lock()
_DOC_VERSION = 1

_ANSWER_CACHE = ScopedTTLCache(max_items=256, ttl_seconds=300.0)
_RETRIEVAL_CACHE = ScopedTTLCache(max_items=128, ttl_seconds=180.0)
_WEB_CACHE = ScopedTTLCache(max_items=128, ttl_seconds=180.0)


def get_doc_version() -> int:
    with _VERSION_LOCK:
        return _DOC_VERSION


def bump_doc_version() -> int:
    global _DOC_VERSION
    with _VERSION_LOCK:
        _DOC_VERSION += 1
        return _DOC_VERSION


def make_user_scope(
    user_id: Optional[int],
    session_key: Optional[str],
    is_admin: bool,
) -> Tuple[Any, ...]:
    if is_admin:
        return ("admin",)
    return ("user", user_id or 0, session_key or "")


def get_cached_answer(
    *,
    policy_version: int,
    doc_version: int,
    user_scope: Tuple[Any, ...],
    routing_mode: str,
    model: str,
    query: str,
) -> Optional[Dict[str, Any]]:
    key = (
        policy_version,
        doc_version,
        user_scope,
        (routing_mode or "auto").lower(),
        (model or "").lower(),
        " ".join((query or "").strip().lower().split()),
    )
    return _ANSWER_CACHE.get(key)


def set_cached_answer(
    *,
    policy_version: int,
    doc_version: int,
    user_scope: Tuple[Any, ...],
    routing_mode: str,
    model: str,
    query: str,
    payload: Dict[str, Any],
    ttl_seconds: float = 300.0,
) -> None:
    key = (
        policy_version,
        doc_version,
        user_scope,
        (routing_mode or "auto").lower(),
        (model or "").lower(),
        " ".join((query or "").strip().lower().split()),
    )
    _ANSWER_CACHE.set(key, payload, ttl_seconds=ttl_seconds)


def get_cached_retrieval(
    *,
    policy_version: int,
    doc_version: int,
    owner_scope: Tuple[Any, ...],
    broad_summary: bool,
    doc_ids: Tuple[int, ...],
    query: str,
) -> Optional[Any]:
    key = (
        policy_version,
        doc_version,
        owner_scope,
        bool(broad_summary),
        doc_ids,
        " ".join((query or "").strip().lower().split()),
    )
    return _RETRIEVAL_CACHE.get(key)


def set_cached_retrieval(
    *,
    policy_version: int,
    doc_version: int,
    owner_scope: Tuple[Any, ...],
    broad_summary: bool,
    doc_ids: Tuple[int, ...],
    query: str,
    result: Any,
) -> None:
    key = (
        policy_version,
        doc_version,
        owner_scope,
        bool(broad_summary),
        doc_ids,
        " ".join((query or "").strip().lower().split()),
    )
    _RETRIEVAL_CACHE.set(key, result)


def get_cached_web(query: str, max_results: int = 3) -> Optional[Any]:
    key = ("web", int(max_results), " ".join((query or "").strip().lower().split()))
    return _WEB_CACHE.get(key)


def set_cached_web(query: str, max_results: int, result: Any) -> None:
    key = ("web", int(max_results), " ".join((query or "").strip().lower().split()))
    _WEB_CACHE.set(key, result)


def invalidate_answer_cache() -> None:
    _ANSWER_CACHE.clear()


def invalidate_all_knowledge_caches() -> int:
    """Clear answer, retrieval, and web caches and bump the document version."""
    _ANSWER_CACHE.clear()
    _RETRIEVAL_CACHE.clear()
    _WEB_CACHE.clear()
    return bump_doc_version()
