import ipaddress
import socket
import threading
from urllib.parse import urlparse
import httpx
from bs4 import BeautifulSoup
from flask import current_app


class SSRFError(Exception):
    pass


_SCRAPER_CLIENT_LOCK = threading.Lock()
_SCRAPER_CLIENT: httpx.Client | None = None


def get_web_http_client(timeout: float = 4.0) -> httpx.Client:
    """Return a shared persistent HTTPX client with connection pooling."""
    global _SCRAPER_CLIENT
    with _SCRAPER_CLIENT_LOCK:
        if _SCRAPER_CLIENT is None:
            _SCRAPER_CLIENT = httpx.Client(
                timeout=httpx.Timeout(timeout, connect=2.0),
                follow_redirects=False,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return _SCRAPER_CLIENT


def validate_safe_public_url(url: str) -> str:
    """Block internal network, loopback, link-local, metadata, and non-HTTP(S) URLs."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SSRFError("Only public HTTP/HTTPS URLs are permitted.")

    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.endswith(".local"):
        raise SSRFError("Internal hostnames are blocked.")

    try:
        addr_info = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise SSRFError("Could not resolve host.") from exc

    for item in addr_info:
        ip_str = item[4][0]
        ip = ipaddress.ip_address(ip_str)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise SSRFError("Requests to private or reserved IP ranges are blocked.")

    return url


def fetch_safe_webpage_text(
    url: str,
    *,
    timeout: float | None = None,
    max_bytes: int | None = None,
) -> str:
    validate_safe_public_url(url)
    if timeout is None:
        try:
            timeout = float(current_app.config.get("WEB_SEARCH_TIMEOUT_SECONDS", 4.0))
        except RuntimeError:
            timeout = 4.0
    timeout = min(timeout, 4.0)
    if max_bytes is None:
        try:
            max_bytes = int(current_app.config.get("WEB_FETCH_MAX_BYTES", 200000))
        except RuntimeError:
            max_bytes = 200000

    client = get_web_http_client(timeout=timeout)
    resp = client.get(
        url,
        headers={"User-Agent": "ZyntricKnowledgeBot/1.0 (+https://zyntric.local)"},
        timeout=timeout,
    )
    if resp.is_redirect and resp.headers.get("Location"):
        next_url = resp.headers["Location"]
        validate_safe_public_url(next_url)
        resp = client.get(
            next_url,
            headers={"User-Agent": "ZyntricKnowledgeBot/1.0 (+https://zyntric.local)"},
            timeout=timeout,
        )
    resp.raise_for_status()
    content_type = resp.headers.get("content-type", "").lower()
    if "text/html" not in content_type and "text/plain" not in content_type:
        return ""
    raw = resp.content[:max_bytes].decode("utf-8", errors="ignore")

    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ").split())
    return text[:2500]
