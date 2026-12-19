from pathlib import Path
from flask import Flask, jsonify
from config import Config
from database.connection import db
from database.models import Document, ProviderConfig, User
from routes import (
    admin_bp,
    auth_bp,
    chat_bp,
    documents_bp,
    policies_bp,
    providers_bp,
)


def _bootstrap_defaults(app: Flask) -> None:
    """Seed provider rows (without secrets) and optional env-configured admin hash."""
    defaults = [
        ("groq", "Groq", 1, app.config["GROQ_MODEL"], True, bool(app.config.get("GROQ_API_KEY"))),
        ("gemini", "Google Gemini", 2, app.config["GEMINI_MODEL"], True, bool(app.config.get("GEMINI_API_KEY"))),
        ("openrouter", "OpenRouter", 3, app.config["OPENROUTER_MODEL"], True, bool(app.config.get("OPENROUTER_API_KEY"))),
        ("ollama", "Ollama (Local)", 4, app.config["OLLAMA_MODEL"], bool(app.config.get("OLLAMA_ENABLED")), bool(app.config.get("OLLAMA_ENABLED"))),
    ]
    for name, display, prio, model, enabled, is_cfg in defaults:
        row = ProviderConfig.query.filter_by(name=name).first()
        if not row:
            db.session.add(
                ProviderConfig(
                    name=name,
                    display_name=display,
                    priority=prio,
                    model_name=model,
                    enabled=enabled,
                    free_only_enforced=True,
                    connection_status="configured" if is_cfg else "unconfigured",
                )
            )
        else:
            if row.connection_status == "unconfigured" and is_cfg:
                row.connection_status = "configured"

    admin_hash = (app.config.get("ADMIN_PASSWORD_HASH") or "").strip()
    admin_user = (app.config.get("ADMIN_USERNAME") or "admin").strip()
    if admin_hash and not User.query.filter_by(role="admin").first():
        db.session.add(
            User(
                username=admin_user,
                password_hash=admin_hash,
                role="admin",
            )
        )

    db.session.commit()

    # Automatically upgrade any legacy un-tabled documents in SQLite whose source PDF exists on disk
    stale_docs = [d for d in Document.query.all() if not d.structured_facts
                  or not any("| --- |" in c.raw_text for c in d.chunks)]
    if stale_docs:
        from knowledge.retriever import reindex_all_documents

        reindex_all_documents(reextract_if_legacy=True)


def create_app(config_class=Config) -> Flask:
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config.from_object(config_class)

    Path(app.config["INSTANCE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["SAMPLE_DOCS_DIR"]).mkdir(parents=True, exist_ok=True)

    db.init_app(app)

    for bp in (
        auth_bp,
        chat_bp,
        documents_bp,
        policies_bp,
        providers_bp,
        admin_bp,
    ):
        app.register_blueprint(bp)

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "app": app.config["APP_NAME"]}), 200

    with app.app_context():
        db.create_all()
        _bootstrap_defaults(app)

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(
        host="127.0.0.1",
        port=5000,
        debug=application.config["DEBUG"],
        use_reloader=False,
    )
