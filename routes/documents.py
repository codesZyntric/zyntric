import uuid
from pathlib import Path
from flask import Blueprint, current_app, jsonify, request
from werkzeug.utils import secure_filename
from core.cache_manager import invalidate_all_knowledge_caches
from database.connection import db
from database.models import Document
from knowledge.pdf_reader import PDFExtractionError
from knowledge.retriever import get_authorized_documents, index_pdf_document
from routes.security import (
    get_client_session_key,
    get_current_user,
    require_csrf,
    require_rate_limit,
)

documents_bp = Blueprint("documents", __name__)


@documents_bp.route("/api/documents", methods=["GET"])
def list_documents():
    user = get_current_user()
    user_id = user.id if user else None
    is_admin = bool(user and user.role == "admin")
    session_key = get_client_session_key()

    docs = get_authorized_documents(
        user_id=user_id, session_key=session_key, is_admin=is_admin
    )
    return jsonify(
        {
            "documents": [
                {
                    "id": d.id,
                    "name": d.original_name,
                    "page_count": d.page_count,
                    "access_level": d.access_level,
                    "index_status": d.index_status,
                    "created_at": d.created_at.isoformat(),
                }
                for d in docs
            ]
        }
    ), 200


@documents_bp.route("/api/documents/upload", methods=["POST"])
@require_csrf
@require_rate_limit
def upload_document():
    if "file" not in request.files:
        return jsonify({"error": "No PDF file was provided."}), 400

    f = request.files["file"]
    orig_name = secure_filename(f.filename or "document.pdf")
    if not orig_name.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files (.pdf) are supported."}), 400

    user = get_current_user()
    user_id = user.id if user else None
    is_admin = bool(user and user.role == "admin")
    session_key = get_client_session_key()

    requested_access = (request.form.get("access_level") or "session").strip()
    if requested_access not in ("public", "session", "admin_only"):
        requested_access = "session"
    if requested_access in ("public", "admin_only") and not is_admin:
        requested_access = "session"

    upload_dir = Path(current_app.config["UPLOAD_DIR"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    disk_name = f"{uuid.uuid4().hex}.pdf"
    target_path = upload_dir / disk_name
    f.save(target_path)

    try:
        doc = index_pdf_document(
            file_path=target_path,
            original_name=orig_name,
            owner_id=user_id,
            owner_session_key=session_key,
            access_level=requested_access,
        )
    except PDFExtractionError as exc:
        target_path.unlink(missing_ok=True)
        return jsonify({"error": str(exc)}), 400

    return jsonify(
        {
            "document": {
                "id": doc.id,
                "name": doc.original_name,
                "page_count": doc.page_count,
                "access_level": doc.access_level,
                "index_status": doc.index_status,
            }
        }
    ), 201


@documents_bp.route("/api/documents/<doc_id>", methods=["DELETE"])
@require_csrf
def delete_document(doc_id: str):
    user = get_current_user()
    user_id = user.id if user else None
    is_admin = bool(user and user.role == "admin")
    session_key = get_client_session_key()

    doc = db.session.get(Document, doc_id)
    if not doc:
        return jsonify({"error": "Document not found."}), 404

    owns = (
        is_admin
        or (user_id and doc.owner_id == user_id)
        or (doc.owner_session_key == session_key)
    )
    if not owns:
        return jsonify({"error": "Permission denied."}), 403

    disk_path = Path(current_app.config["UPLOAD_DIR"]) / doc.stored_filename
    disk_path.unlink(missing_ok=True)
    db.session.delete(doc)
    db.session.commit()
    invalidate_all_knowledge_caches()
    return jsonify({"deleted": True}), 200
