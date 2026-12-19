import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    APP_NAME = os.getenv("APP_NAME", "Zyntric")
    TAGLINE = "Intelligence. Redefined."

    FLASK_ENV = os.getenv("FLASK_ENV", "production")
    DEBUG = _as_bool(os.getenv("FLASK_DEBUG"), default=False)

    SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
    ADMIN_PASSWORD_HASH = os.getenv("ADMIN_PASSWORD_HASH", "")

    INSTANCE_DIR = BASE_DIR / "instance"
    UPLOAD_DIR = BASE_DIR / "uploads"
    SAMPLE_DOCS_DIR = BASE_DIR / "sample_documents"

    raw_db_url = os.getenv("DATABASE_URL", "sqlite:///zyntric.db")
    if raw_db_url.startswith("sqlite:///") and not raw_db_url.startswith("sqlite:////"):
        db_name = raw_db_url.replace("sqlite:///", "", 1)
        if not Path(db_name).is_absolute():
            raw_db_url = f"sqlite:///{(INSTANCE_DIR / db_name).as_posix()}"
    SQLALCHEMY_DATABASE_URI = raw_db_url
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_SIZE_MB * 1024 * 1024

    # AI Provider Keys (read from env, never exposed)
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()

    GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip() or "qwen/qwen3.8-27b"
    GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "").strip() or "qwen/qwen3.8-27b"
    GROQ_REASONING_MODEL = os.getenv("GROQ_REASONING_MODEL", "").strip() or "openai/gpt-oss-120b"
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.5-flash"
    OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "").strip() or "openrouter/free"

    FREE_ONLY_MODE = _as_bool(os.getenv("FREE_ONLY_MODE"), default=True)
    DEFAULT_ROUTING_MODE = os.getenv("DEFAULT_ROUTING_MODE", "auto").strip().lower()
    PROVIDER_PRIORITY = [
        p.strip().lower()
        for p in os.getenv("PROVIDER_PRIORITY", "groq,gemini,openrouter").split(",")
        if p.strip()
    ]

    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    OLLAMA_ENABLED = _as_bool(os.getenv("OLLAMA_ENABLED"), default=False)
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2").strip()

    # Security & Rate Limits
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    AUDIT_RETENTION_DAYS = int(os.getenv("AUDIT_RETENTION_DAYS", "90"))
    RATE_LIMIT_REQUESTS_PER_MIN = int(os.getenv("RATE_LIMIT_REQUESTS_PER_MIN", "60"))

    # Web Search
    WEB_SEARCH_PROVIDER = os.getenv("WEB_SEARCH_PROVIDER", "duckduckgo").strip().lower()
    WEB_SEARCH_TIMEOUT_SECONDS = float(os.getenv("WEB_SEARCH_TIMEOUT_SECONDS", "8"))
    WEB_FETCH_MAX_BYTES = int(os.getenv("WEB_FETCH_MAX_BYTES", "350000"))

    # Semantic Matcher
    SEMANTIC_DEFAULT_THRESHOLD = float(os.getenv("SEMANTIC_DEFAULT_THRESHOLD", "0.52"))


class TestConfig(Config):
    TESTING = True
    DEBUG = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    ADMIN_PASSWORD_HASH = ""
    GROQ_API_KEY = ""
    GEMINI_API_KEY = ""
    OPENROUTER_API_KEY = ""
    FREE_ONLY_MODE = True
