from datetime import datetime, timezone
from flask import Blueprint, current_app, jsonify, request
from database.connection import db
from database.models import ProviderConfig
from providers.router import ZyntricNexusRouter, invalidate_provider_cache
from routes.security import require_admin_api, require_csrf

providers_bp = Blueprint("providers", __name__)

FREE_MODEL_CHOICES = {
    "groq": [
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "allam-2-7b",
    ],
    "gemini": [
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
    ],
    "openrouter": [
        "openrouter/free",
        "meta-llama/llama-3.2-3b-instruct:free",
    ],
}


def _serialize_provider(cfg: ProviderConfig, provider_obj) -> dict:
    return {
        "name": cfg.name,
        "display_name": cfg.display_name,
        "configured": provider_obj.is_configured() if provider_obj else False,
        "connection_status": cfg.connection_status,
        "model_name": cfg.model_name,
        "free_models": FREE_MODEL_CHOICES.get(cfg.name, [cfg.model_name]),
        "enabled": cfg.enabled,
        "priority": cfg.priority,
        "last_error_sanitized": cfg.last_error_sanitized,
    }


@providers_bp.route("/api/admin/providers", methods=["GET"])
@require_admin_api
def list_providers():
    router = ZyntricNexusRouter()
    live_map = router.build_providers()
    rows = (
        ProviderConfig.query.filter(ProviderConfig.name.in_(["groq", "gemini", "openrouter"]))
        .order_by(ProviderConfig.priority.asc())
        .all()
    )
    return jsonify(
        {
            "providers": [
                _serialize_provider(r, live_map.get(r.name)) for r in rows
            ],
            "free_only_mode": bool(current_app.config.get("FREE_ONLY_MODE", True)),
        }
    ), 200


@providers_bp.route("/api/admin/providers/<name>", methods=["PUT"])
@require_admin_api
@require_csrf
def update_provider(name: str):
    cfg = ProviderConfig.query.filter_by(name=name).first()
    if not cfg:
        return jsonify({"error": "Provider not found."}), 404

    data = request.get_json(silent=True) or {}
    router = ZyntricNexusRouter()
    live = router.build_providers().get(name)

    if "model_name" in data and str(data["model_name"]).strip():
        candidate_model = str(data["model_name"]).strip()
        if current_app.config.get("FREE_ONLY_MODE", True) and live and not live.is_free_eligible(candidate_model):
            return jsonify(
                {
                    "error": f"Model '{candidate_model}' is blocked under FREE_ONLY_MODE=true."
                }
            ), 400
        cfg.model_name = candidate_model

    if "enabled" in data:
        cfg.enabled = bool(data["enabled"])

    db.session.commit()
    invalidate_provider_cache()
    return jsonify({"provider": _serialize_provider(cfg, live)}), 200


@providers_bp.route("/api/admin/providers/<name>/test", methods=["POST"])
@require_admin_api
@require_csrf
def test_provider(name: str):
    cfg = ProviderConfig.query.filter_by(name=name).first()
    if not cfg:
        return jsonify({"error": "Provider not found."}), 404

    router = ZyntricNexusRouter()
    live = router.build_providers().get(name)
    if not live:
        return jsonify({"error": "Provider adapter missing."}), 404

    result = live.test_connection()
    cfg.connection_status = result.get("status", "error")
    cfg.last_checked_at = datetime.now(timezone.utc)
    cfg.last_error_sanitized = result.get("error")
    db.session.commit()

    return jsonify({"test": result, "provider": _serialize_provider(cfg, live)}), 200
