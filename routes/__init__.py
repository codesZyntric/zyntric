from routes.admin import admin_bp
from routes.auth import auth_bp
from routes.chat import chat_bp
from routes.documents import documents_bp
from routes.policies import policies_bp
from routes.providers import providers_bp

__all__ = [
    "admin_bp",
    "auth_bp",
    "chat_bp",
    "documents_bp",
    "policies_bp",
    "providers_bp",
]
