import secrets
import time
from collections import defaultdict, deque
from functools import wraps
from typing import Any, Callable, Optional
import bleach
import markdown as md_lib
from flask import current_app, g, jsonify, redirect, request, session, url_for
from database.connection import db
from database.models import User


_RATE_BUCKETS: dict[str, deque] = defaultdict(deque)

ALLOWED_HTML_TAGS = list(bleach.sanitizer.ALLOWED_TAGS) + [
    "p", "pre", "code", "h1", "h2", "h3", "h4", "ul", "ol", "li", "blockquote", "br", "hr", "table", "thead", "tbody", "tr", "th", "td",
]


def render_safe_markdown(text: str) -> str:
    html = md_lib.markdown(text or "", extensions=["fenced_code", "tables"])
    return bleach.clean(html, tags=ALLOWED_HTML_TAGS, strip=True)


def get_or_create_csrf_token() -> str:
    tok = session.get("csrf_token")
    if not tok:
        tok = secrets.token_urlsafe(32)
        session["csrf_token"] = tok
    return tok


def verify_csrf() -> bool:
    if current_app.config.get("TESTING"):
        return True
    expected = session.get("csrf_token")
    if not expected:
        return False
    supplied = (
        request.headers.get("X-CSRF-Token")
        or request.form.get("csrf_token")
        or (request.get_json(silent=True) or {}).get("csrf_token")
    )
    return bool(supplied and secrets.compare_digest(str(supplied), str(expected)))


def get_client_session_key() -> str:
    key = session.get("zyntric_client_key")
    if not key:
        key = secrets.token_hex(16)
        session["zyntric_client_key"] = key
    return key


def get_current_user() -> Optional[User]:
    uid = session.get("user_id")
    if not uid:
        return None
    user = db.session.get(User, uid)
    if user and not user.is_active:
        return None
    return user


def require_csrf(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any):
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and not verify_csrf():
            return jsonify({"error": "Invalid or missing CSRF token."}), 403
        return fn(*args, **kwargs)

    return wrapper


def require_rate_limit(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any):
        limit = int(current_app.config.get("RATE_LIMIT_REQUESTS_PER_MIN", 60))
        ip = request.remote_addr or "local"
        now = time.monotonic()
        bucket = _RATE_BUCKETS[ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= limit:
            return jsonify({"error": "Rate limit exceeded. Please wait briefly."}), 429
        bucket.append(now)
        return fn(*args, **kwargs)

    return wrapper


def require_admin_api(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any):
        user = get_current_user()
        if not user:
            return jsonify({"error": "Authentication required."}), 401
        if user.role != "admin":
            return jsonify({"error": "Administrator privileges required."}), 403
        g.current_user = user
        return fn(*args, **kwargs)

    return wrapper


def require_admin_page(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any):
        user = get_current_user()
        if not user or user.role != "admin":
            return redirect(url_for("auth.login_page", next=request.path))
        g.current_user = user
        return fn(*args, **kwargs)

    return wrapper
