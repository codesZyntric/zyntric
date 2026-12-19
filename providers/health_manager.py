from datetime import datetime, timedelta, timezone
import threading
from typing import Dict, Optional
from database.connection import db
from database.models import ProviderConfig


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


class ProviderHealthManager:
    """
    Tracks provider availability, cooldowns, latency, and token usage
    with an in-memory cache to avoid redundant SQLite roundtrips on hot chat paths.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cooldowns: Dict[str, datetime] = {}

    def is_in_cooldown(self, provider_name: str) -> bool:
        with self._lock:
            mem_until = self._cooldowns.get(provider_name)
            if mem_until is not None:
                if mem_until > datetime.now(timezone.utc):
                    return True
                self._cooldowns.pop(provider_name, None)
                return False

        cfg = ProviderConfig.query.filter_by(name=provider_name).first()
        if not cfg or not cfg.cooldown_until:
            return False
        until = _ensure_utc(cfg.cooldown_until)
        if until and until > datetime.now(timezone.utc):
            with self._lock:
                self._cooldowns[provider_name] = until
            return True
        return False

    def record_success(
        self,
        provider_name: str,
        *,
        latency_ms: int,
        tokens: int,
        resolved_model: Optional[str] = None,
    ) -> None:
        with self._lock:
            self._cooldowns.pop(provider_name, None)
        cfg = ProviderConfig.query.filter_by(name=provider_name).first()
        if not cfg:
            return
        cfg.connection_status = "connected"
        cfg.cooldown_until = None
        cfg.last_error_sanitized = None
        cfg.last_checked_at = datetime.now(timezone.utc)
        cfg.request_count += 1
        cfg.total_tokens += max(0, int(tokens))
        cfg.total_latency_ms += max(0, int(latency_ms))
        if resolved_model and cfg.model_name != resolved_model:
            cfg.model_name = resolved_model
        db.session.commit()

    def record_failure(
        self,
        provider_name: str,
        *,
        error_message: str,
        cooldown_seconds: Optional[float] = None,
        status: str = "degraded",
    ) -> None:
        until = None
        if cooldown_seconds and cooldown_seconds > 0:
            until = datetime.now(timezone.utc) + timedelta(seconds=min(300.0, cooldown_seconds))
            with self._lock:
                self._cooldowns[provider_name] = until
        cfg = ProviderConfig.query.filter_by(name=provider_name).first()
        if not cfg:
            return
        cfg.connection_status = status
        cfg.last_checked_at = datetime.now(timezone.utc)
        cfg.last_error_sanitized = (error_message or "")[:280]
        if until:
            cfg.cooldown_until = until
        db.session.commit()
