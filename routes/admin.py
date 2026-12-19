from pathlib import Path
from flask import Blueprint, current_app, jsonify, render_template, request
from core.audit_logger import purge_expired_audit_logs
from core.perf_metrics import PERF_METRICS
from database.connection import db
from database.models import (
    AuditLog,
    Conversation,
    Document,
    Message,
    ProviderConfig,
    RestrictionRule,
)
from knowledge.retriever import reindex_all_documents
from routes.security import (
    get_or_create_csrf_token,
    require_admin_api,
    require_admin_page,
    require_csrf,
)

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.route("", methods=["GET"])
@admin_bp.route("/", methods=["GET"])
@require_admin_page
def dashboard_page():
    return render_template(
        "admin/dashboard.html",
        csrf_token=get_or_create_csrf_token(),
        active_tab="overview",
    )


@admin_bp.route("/policies", methods=["GET"])
@require_admin_page
def policies_page():
    return render_template(
        "admin/policies.html",
        csrf_token=get_or_create_csrf_token(),
        active_tab="policies",
    )


@admin_bp.route("/playground", methods=["GET"])
@require_admin_page
def playground_page():
    return render_template(
        "admin/playground.html",
        csrf_token=get_or_create_csrf_token(),
        active_tab="playground",
    )


@admin_bp.route("/providers", methods=["GET"])
@require_admin_page
def providers_page():
    return render_template(
        "admin/providers.html",
        csrf_token=get_or_create_csrf_token(),
        active_tab="providers",
    )


@admin_bp.route("/knowledge", methods=["GET"])
@require_admin_page
def knowledge_page():
    return render_template(
        "admin/knowledge.html",
        csrf_token=get_or_create_csrf_token(),
        active_tab="knowledge",
    )


@admin_bp.route("/audit", methods=["GET"])
@require_admin_page
def audit_page():
    return render_template(
        "admin/audit.html",
        csrf_token=get_or_create_csrf_token(),
        active_tab="audit",
    )


@admin_bp.route("/api/overview", methods=["GET"])
@require_admin_api
def admin_overview_api():
    total_conversations = Conversation.query.count()
    total_messages = Message.query.count()
    providers = ProviderConfig.query.all()
    configured_providers = sum(
        1
        for p in providers
        if (
            (p.name == "groq" and bool(current_app.config.get("GROQ_API_KEY")))
            or (p.name == "gemini" and bool(current_app.config.get("GEMINI_API_KEY")))
            or (p.name == "openrouter" and bool(current_app.config.get("OPENROUTER_API_KEY")))
            or (p.name == "ollama" and bool(current_app.config.get("OLLAMA_ENABLED")))
        )
    )
    provider_requests = sum(p.request_count for p in providers)
    uploaded_documents = Document.query.count()
    active_rules = RestrictionRule.query.filter_by(enabled=True).count()
    triggered_restrictions = AuditLog.query.filter(
        AuditLog.action_taken != "allow"
    ).count()

    logs_with_latency = AuditLog.query.filter(AuditLog.latency_ms > 0).all()
    avg_response_ms = (
        round(sum(l.latency_ms for l in logs_with_latency) / len(logs_with_latency))
        if logs_with_latency
        else 0
    )

    return jsonify(
        {
            "metrics": {
                "total_conversations": total_conversations,
                "total_messages": total_messages,
                "configured_providers": configured_providers,
                "provider_requests": provider_requests,
                "uploaded_documents": uploaded_documents,
                "active_restriction_rules": active_rules,
                "triggered_restrictions": triggered_restrictions,
                "avg_response_time_ms": avg_response_ms,
            },
            "performance": PERF_METRICS.get_summary(),
        }
    ), 200


@admin_bp.route("/api/documents", methods=["GET"])
@require_admin_api
def admin_documents_api():
    docs = Document.query.order_by(Document.created_at.desc()).all()
    return jsonify(
        {
            "documents": [
                {
                    "id": d.id,
                    "name": d.original_name,
                    "page_count": d.page_count,
                    "access_level": d.access_level,
                    "index_status": d.index_status,
                    "policy_tags": d.policy_tags or [],
                    "created_at": d.created_at.isoformat(),
                }
                for d in docs
            ]
        }
    ), 200


@admin_bp.route("/api/documents/<doc_id>", methods=["PUT", "DELETE"])
@require_admin_api
@require_csrf
def admin_document_modify(doc_id: str):
    doc = db.session.get(Document, doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    if request.method == "DELETE":
        Path(current_app.config["UPLOAD_DIR"], doc.stored_filename).unlink(missing_ok=True)
        db.session.delete(doc)
        db.session.commit()
        return jsonify({"deleted": True}), 200

    data = request.get_json(silent=True) or {}
    if "access_level" in data and data["access_level"] in ("public", "session", "admin_only"):
        doc.access_level = data["access_level"]
    if "policy_tags" in data and isinstance(data["policy_tags"], list):
        doc.policy_tags = data["policy_tags"]
    db.session.commit()
    return jsonify({"updated": True, "access_level": doc.access_level}), 200


@admin_bp.route("/api/documents/reindex", methods=["POST"])
@require_admin_api
@require_csrf
def admin_reindex_documents():
    count = reindex_all_documents()
    return jsonify({"reindexed": count}), 200


@admin_bp.route("/api/audit-logs", methods=["GET", "POST"])
@require_admin_api
@require_csrf
def admin_audit_logs():
    if request.method == "POST":
        days = int((request.get_json(silent=True) or {}).get("retention_days", 90))
        purged = purge_expired_audit_logs(days)
        return jsonify({"purged": purged}), 200

    logs = AuditLog.query.order_by(AuditLog.created_at.desc()).limit(100).all()
    return jsonify(
        {
            "logs": [
                {
                    "id": l.id,
                    "request_id": l.request_id,
                    "triggered_rule_id": l.triggered_rule_id,
                    "matching_method": l.matching_method,
                    "selected_provider": l.selected_provider,
                    "action_taken": l.action_taken,
                    "success": l.success,
                    "latency_ms": l.latency_ms,
                    "created_at": l.created_at.isoformat(),
                }
                for l in logs
            ]
        }
    ), 200
