import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional
from flask import current_app
from core.cache_manager import (
    get_cached_retrieval,
    get_doc_version,
    invalidate_all_knowledge_caches,
    set_cached_retrieval,
)
from core.sanitizer import (
    sanitize_structured_facts,
    sanitize_text_for_rules,
    sanitize_text_with_extracted_values,
)
from core.shield_cache import SHIELD_CACHE
from database.connection import db
from database.models import Document, DocumentChunk, RestrictionRule
from knowledge.document_chunker import chunk_pages
from knowledge.embeddings import compute_embedding
from knowledge.pdf_reader import extract_pdf_pages
from knowledge.vector_store import hybrid_retrieve_chunks


def index_pdf_document(
    *,
    file_path: Path,
    original_name: str,
    owner_id: Optional[str] = None,
    owner_session_key: Optional[str] = None,
    access_level: str = "session",
) -> Document:
    # Duplicate document detection (before expensive extraction/embedding)
    raw_bytes = file_path.read_bytes()
    quick_hash = hashlib.sha256(raw_bytes).hexdigest()
    dup_q = Document.query.filter_by(file_hash=quick_hash, access_level=access_level)
    if owner_id:
        dup_q = dup_q.filter_by(owner_id=owner_id)
    elif owner_session_key:
        dup_q = dup_q.filter_by(owner_session_key=owner_session_key)
    existing = dup_q.first()
    if existing and existing.index_status == "indexed" and existing.chunks:
        file_path.unlink(missing_ok=True)
        return existing

    pages, structured_facts, file_hash = extract_pdf_pages(file_path)
    chunks = chunk_pages(pages)
    rules = RestrictionRule.query.filter_by(enabled=True).all()

    doc = Document(
        owner_id=owner_id,
        owner_session_key=owner_session_key,
        stored_filename=file_path.name,
        original_name=original_name,
        file_hash=file_hash,
        page_count=len(pages),
        access_level=access_level,
        index_status="indexed",
        structured_facts=structured_facts,
    )
    db.session.add(doc)
    db.session.flush()

    for ch in chunks:
        raw = str(ch["text"])
        sanitized, triggered = sanitize_text_for_rules(raw, rules, use_placeholder=True)
        vec = compute_embedding(sanitized)
        db.session.add(
            DocumentChunk(
                document_id=doc.id,
                page_number=int(ch["page_number"]),
                chunk_index=int(ch["chunk_index"]),
                raw_text=raw,
                sanitized_text=sanitized,
                embedding_vector=vec,
                has_restricted_content=bool(triggered),
            )
        )

    db.session.commit()
    invalidate_all_knowledge_caches()
    return doc


def _reextract_doc_from_disk_if_available(doc: Document, rules: List[RestrictionRule]) -> bool:
    """Upgrade legacy/stale DB document chunks directly from disk PDF using coordinate-aware extraction."""
    try:
        upload_dir = Path(current_app.config["UPLOAD_DIR"])
    except RuntimeError:
        return False

    file_path = upload_dir / doc.stored_filename
    if not file_path.exists():
        return False

    try:
        pages, structured_facts, _ = extract_pdf_pages(file_path)
    except Exception:
        return False

    new_chunks = chunk_pages(pages)
    doc.structured_facts = structured_facts
    doc.page_count = len(pages)
    DocumentChunk.query.filter_by(document_id=doc.id).delete()
    for ch in new_chunks:
        raw = str(ch["text"])
        sanitized, triggered = sanitize_text_for_rules(raw, rules, use_placeholder=True)
        vec = compute_embedding(sanitized)
        db.session.add(
            DocumentChunk(
                document_id=doc.id,
                page_number=int(ch["page_number"]),
                chunk_index=int(ch["chunk_index"]),
                raw_text=raw,
                sanitized_text=sanitized,
                embedding_vector=vec,
                has_restricted_content=bool(triggered),
            )
        )
    doc.index_status = "indexed"
    return True


def reindex_all_documents(reextract_if_legacy: bool = True) -> int:
    """Re-apply current Zyntric Shield rules to all stored document chunks when policies change."""
    rules = RestrictionRule.query.filter_by(enabled=True).all()
    docs = Document.query.all()
    count = 0
    for doc in docs:
        needs_reextract = reextract_if_legacy and (
            not doc.structured_facts
            or not any("| --- |" in (c.raw_text or "") for c in doc.chunks)
        )
        if needs_reextract:
            if _reextract_doc_from_disk_if_available(doc, rules):
                count += 1
            else:
                # Never reuse unverified legacy flat text when the PDF is unavailable.
                doc.index_status = "reupload_required"
            continue

        for chunk in doc.chunks:
            sanitized, triggered = sanitize_text_for_rules(
                chunk.raw_text, rules, use_placeholder=True
            )
            chunk.sanitized_text = sanitized
            chunk.embedding_vector = compute_embedding(sanitized)
            chunk.has_restricted_content = bool(triggered)
        doc.index_status = "indexed"
        count += 1
    db.session.commit()
    invalidate_all_knowledge_caches()
    return count


def has_authorized_documents(
    *,
    user_id: Optional[str] = None,
    session_key: Optional[str] = None,
    is_admin: bool = False,
    document_ids: Optional[List[str]] = None,
) -> bool:
    """Fast DB existence check for authorized PDFs without loading chunks."""
    q = db.session.query(Document.id)
    if document_ids:
        q = q.filter(Document.id.in_(document_ids))
    if not is_admin:
        from sqlalchemy import or_

        conditions = [Document.access_level == "public"]
        if user_id:
            conditions.append((Document.access_level == "session") & (Document.owner_id == user_id))
        if session_key:
            conditions.append(
                (Document.access_level == "session") & (Document.owner_session_key == session_key)
            )
        q = q.filter(or_(*conditions))
    return q.first() is not None


def get_authorized_documents(
    *,
    user_id: Optional[str] = None,
    session_key: Optional[str] = None,
    is_admin: bool = False,
    document_ids: Optional[List[str]] = None,
) -> List[Document]:
    query = Document.query
    if document_ids:
        query = query.filter(Document.id.in_(document_ids))

    docs = query.order_by(Document.created_at.desc()).all()
    authorized: List[Document] = []
    for d in docs:
        if is_admin:
            authorized.append(d)
        elif d.access_level == "public":
            authorized.append(d)
        elif d.access_level == "session" and (
            (user_id and d.owner_id == user_id)
            or (session_key and d.owner_session_key == session_key)
        ):
            authorized.append(d)
    return authorized


def _select_complete_doc_chunks(
    docs: List[Document],
    all_chunks: List[DocumentChunk],
    *,
    is_comparison: bool = False,
    requested_section: Optional[str] = None,
    max_chunks: int = 48,
) -> List[tuple]:
    ordered = sorted(all_chunks, key=lambda c: (c.document_id, c.chunk_index))
    if requested_section:
        sec_low = requested_section.lower()
        sec_hits = [c for c in ordered if sec_low in (c.sanitized_text or "").lower()]
        if sec_hits:
            return [(c, 1.0) for c in sec_hits[:max_chunks]]

    if is_comparison and len(docs) >= 2:
        by_doc: Dict[str, List[DocumentChunk]] = {d.id: [] for d in docs}
        for c in ordered:
            by_doc.setdefault(c.document_id, []).append(c)
        balanced: List[DocumentChunk] = []
        per_doc = max(4, max_chunks // len(docs))
        for d in docs:
            balanced.extend(by_doc.get(d.id, [])[:per_doc])
        return [(c, 1.0) for c in balanced[:max_chunks]]

    return [(c, 1.0) for c in ordered[:max_chunks]]


def retrieve_sanitized_knowledge(
    *,
    query: str,
    user_id: Optional[str] = None,
    session_key: Optional[str] = None,
    is_admin: bool = False,
    document_ids: Optional[List[str]] = None,
    top_k: int = 6,
    broad_summary: bool = False,
    complete_doc_task: bool = False,
    is_comparison: bool = False,
    requested_section: Optional[str] = None,
    history_texts: Optional[List[str]] = None,
    rules: Optional[List[RestrictionRule]] = None,
) -> Dict[str, Any]:
    if rules is None:
        try:
            db_uri = current_app.config.get("SQLALCHEMY_DATABASE_URI", "")
            rules = SHIELD_CACHE.get_raw_rules(db_uri)
        except RuntimeError:
            rules = RestrictionRule.query.filter_by(enabled=True).all()

    full_doc_mode = bool(broad_summary or complete_doc_task)
    policy_ver = SHIELD_CACHE.version
    doc_ver = get_doc_version()
    owner_scope = ("admin",) if is_admin else ("user", user_id or "", session_key or "")
    doc_id_key = tuple(sorted(str(d) for d in (document_ids or [])))

    cache_query_key = (
        f"{'full' if full_doc_mode else 'rag'}:"
        f"{'cmp' if is_comparison else 'std'}:"
        f"{requested_section or ''}:{query}"
    )
    if not history_texts:
        cached = get_cached_retrieval(
            policy_version=policy_ver,
            doc_version=doc_ver,
            owner_scope=owner_scope,
            broad_summary=full_doc_mode,
            doc_ids=doc_id_key,
            query=cache_query_key,
        )
        if cached is not None:
            trig_ids = set(cached.get("triggered_rule_ids") or [])
            return {
                "documents": [],
                "chunks": cached["chunks"],
                "sanitized_facts": cached["sanitized_facts"],
                "triggered_rules": [r for r in rules if r.id in trig_ids],
                "extracted_protected_values": cached["extracted_protected_values"],
                "has_admin_only": cached["has_admin_only"],
                "cache_hit": True,
            }

    docs = get_authorized_documents(
        user_id=user_id,
        session_key=session_key,
        is_admin=is_admin,
        document_ids=document_ids,
    )
    docs = [d for d in docs if d.index_status == "indexed"]
    if not docs:
        return {
            "documents": [],
            "chunks": [],
            "sanitized_facts": [],
            "triggered_rules": [],
            "extracted_protected_values": [],
            "has_admin_only": False,
            "cache_hit": False,
        }

    doc_ids = [d.id for d in docs]
    all_chunks = (
        DocumentChunk.query.filter(DocumentChunk.document_id.in_(doc_ids))
        .order_by(DocumentChunk.chunk_index.asc())
        .all()
    )

    if full_doc_mode:
        ranked = _select_complete_doc_chunks(
            docs,
            all_chunks,
            is_comparison=is_comparison,
            requested_section=requested_section,
        )
    else:
        ranked = hybrid_retrieve_chunks(
            query,
            all_chunks,
            top_k=top_k,
            initial_candidates=16,
            history_texts=history_texts,
        )

    doc_map = {d.id: d for d in docs}
    sanitized_chunks: List[Dict[str, Any]] = []
    triggered_rules: List[RestrictionRule] = []
    extracted_protected_values: List[str] = []
    seen_rule_ids = set()

    for chunk, score in ranked:
        doc = doc_map.get(chunk.document_id)
        if not doc:
            continue
        clean_text, trig_ids, ext_vals = sanitize_text_with_extracted_values(
            chunk.raw_text, rules, use_placeholder=True
        )
        for ev in ext_vals:
            if ev not in extracted_protected_values:
                extracted_protected_values.append(ev)
        for rid in trig_ids:
            if rid not in seen_rule_ids:
                seen_rule_ids.add(rid)
                r_obj = next((r for r in rules if r.id == rid), None)
                if r_obj:
                    triggered_rules.append(r_obj)

        sanitized_chunks.append(
            {
                "document_id": doc.id,
                "document_name": doc.original_name,
                "page_number": chunk.page_number,
                "score": round(score, 4),
                "text": clean_text,
            }
        )

    sanitized_facts: List[Dict[str, str]] = []
    for doc in docs:
        facts, fact_trig_ids, fact_ext_vals = sanitize_structured_facts(doc.structured_facts or [], rules)
        for ev in fact_ext_vals:
            if ev not in extracted_protected_values:
                extracted_protected_values.append(ev)
        for f in facts:
            sanitized_facts.append({**f, "document_name": doc.original_name})
        for rid in fact_trig_ids:
            if rid not in seen_rule_ids:
                seen_rule_ids.add(rid)
                r_obj = next((r for r in rules if r.id == rid), None)
                if r_obj:
                    triggered_rules.append(r_obj)

    has_admin_only = any(d.access_level == "admin_only" for d in docs)
    if not history_texts:
        set_cached_retrieval(
            policy_version=policy_ver,
            doc_version=doc_ver,
            owner_scope=owner_scope,
            broad_summary=full_doc_mode,
            doc_ids=doc_id_key,
            query=cache_query_key,
            result={
                "chunks": sanitized_chunks,
                "sanitized_facts": sanitized_facts,
                "triggered_rule_ids": [r.id for r in triggered_rules],
                "extracted_protected_values": extracted_protected_values,
                "has_admin_only": has_admin_only,
            },
        )

    return {
        "documents": docs,
        "chunks": sanitized_chunks,
        "sanitized_facts": sanitized_facts,
        "triggered_rules": triggered_rules,
        "extracted_protected_values": extracted_protected_values,
        "has_admin_only": has_admin_only,
        "cache_hit": False,
    }
