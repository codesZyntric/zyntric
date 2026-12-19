import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from database.connection import db
from database.models import AuditLog


def record_audit_event(
    *,
    request_id: Optional[str] = None,
    user_id: Optional[str] = None,
    triggered_rule_id: Optional[str] = None,
    matching_method: str = "none",
    selected_provider: str = "none",
    action_taken: str = "allow",
    success: bool = True,
    latency_ms: int = 0,
    details_sanitized: Optional[Dict[str, Any]] = None,
) -> AuditLog:
    """
    Record a sanitized audit event. Never stores confidential values, API keys,
    or sensitive raw user messages.
    """
    entry = AuditLog(
        request_id=request_id or uuid.uuid4().hex[:16],
        user_id=user_id,
        triggered_rule_id=triggered_rule_id,
        matching_method=matching_method,
        selected_provider=selected_provider,
        action_taken=action_taken,
        success=success,
        latency_ms=max(0, int(latency_ms)),
        details_sanitized=details_sanitized or {},
    )
    db.session.add(entry)
    db.session.commit()
    return entry


def purge_expired_audit_logs(retention_days: int = 90) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, retention_days))
    deleted = AuditLog.query.filter(AuditLog.created_at < cutoff).delete()
    db.session.commit()
    return int(deleted)
