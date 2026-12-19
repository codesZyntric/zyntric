"""In-memory rolling performance metrics collector for Zyntric diagnostics."""

from __future__ import annotations

from collections import deque
import math
import threading
import time
from typing import Any, Deque, Dict, List, Optional


class PerfMetricsTracker:
    """Thread-safe rolling window tracker of recent request latency metrics."""

    def __init__(self, maxlen: int = 200) -> None:
        self._lock = threading.Lock()
        self._samples: Deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self._cache_hits = 0
        self._cache_misses = 0

    def record(
        self,
        *,
        path_used: str,
        provider: str,
        model: str,
        external_ai_calls: int,
        cache_hit: bool,
        restriction_ms: float,
        retrieval_ms: float,
        provider_ms: float,
        validation_ms: float,
        first_visible_ms: float,
        total_ms: float,
        classification: str = "safe",
    ) -> Dict[str, Any]:
        sample = {
            "timestamp": time.time(),
            "path_used": path_used,
            "provider": provider or "none",
            "model": model or "none",
            "external_ai_calls": int(external_ai_calls),
            "cache_hit": bool(cache_hit),
            "restriction_ms": round(float(restriction_ms), 2),
            "retrieval_ms": round(float(retrieval_ms), 2),
            "provider_ms": round(float(provider_ms), 2),
            "validation_ms": round(float(validation_ms), 2),
            "first_visible_ms": round(float(first_visible_ms), 2),
            "total_ms": round(float(total_ms), 2),
            "classification": classification,
        }
        with self._lock:
            self._samples.append(sample)
            if cache_hit:
                self._cache_hits += 1
            else:
                self._cache_misses += 1
        return sample

    def _percentile(self, sorted_vals: List[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = max(0, min(len(sorted_vals) - 1, math.ceil(pct * len(sorted_vals)) - 1))
        return round(sorted_vals[idx], 2)

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
            hits = self._cache_hits
            misses = self._cache_misses

        if not samples:
            return {
                "sample_count": 0,
                "cache_hits": hits,
                "cache_misses": misses,
                "cache_hit_rate": 0.0,
                "avg_total_ms": 0.0,
                "p50_total_ms": 0.0,
                "p95_total_ms": 0.0,
                "avg_first_visible_ms": 0.0,
                "p50_first_visible_ms": 0.0,
                "p95_first_visible_ms": 0.0,
                "last_request": None,
                "recent_requests": [],
            }

        totals = sorted(s["total_ms"] for s in samples)
        firsts = sorted(s["first_visible_ms"] for s in samples)
        total_req = hits + misses
        return {
            "sample_count": len(samples),
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_hit_rate": round((hits / total_req) * 100.0, 1) if total_req else 0.0,
            "avg_total_ms": round(sum(totals) / len(totals), 2),
            "p50_total_ms": self._percentile(totals, 0.50),
            "p95_total_ms": self._percentile(totals, 0.95),
            "avg_first_visible_ms": round(sum(firsts) / len(firsts), 2),
            "p50_first_visible_ms": self._percentile(firsts, 0.50),
            "p95_first_visible_ms": self._percentile(firsts, 0.95),
            "last_request": samples[-1],
            "recent_requests": list(reversed(samples[-15:])),
        }

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._cache_hits = 0
            self._cache_misses = 0


PERF_METRICS = PerfMetricsTracker()
