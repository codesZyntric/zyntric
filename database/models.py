import uuid
from datetime import datetime, timezone
from database.connection import db


def new_uuid() -> str:
    return str(uuid.uuid4())


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.String(36), primary_key=True, default=new_uuid)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(160), unique=True, nullable=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(24), default="user", nullable=False)
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)


class Conversation(db.Model):
    __tablename__ = "conversations"

    id = db.Column(db.String(36), primary_key=True, default=new_uuid)
    user_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    client_session_key = db.Column(db.String(64), nullable=True, index=True)
    title = db.Column(db.String(200), default="New conversation", nullable=False)
    routing_mode = db.Column(db.String(32), default="auto", nullable=False)
    web_search_enabled = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = db.Column(db.DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    messages = db.relationship(
        "Message",
        backref="conversation",
        order_by="Message.created_at",
        cascade="all, delete-orphan",
    )


class Message(db.Model):
    __tablename__ = "messages"

    id = db.Column(db.String(36), primary_key=True, default=new_uuid)
    conversation_id = db.Column(
        db.String(36),
        db.ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role = db.Column(db.String(20), nullable=False)
    content = db.Column(db.Text, nullable=False)
    provider_used = db.Column(db.String(40), nullable=True)
    model_used = db.Column(db.String(120), nullable=True)
    latency_ms = db.Column(db.Integer, default=0, nullable=False)
    prompt_tokens = db.Column(db.Integer, default=0, nullable=False)
    completion_tokens = db.Column(db.Integer, default=0, nullable=False)
    citations = db.Column(db.JSON, default=list, nullable=False)
    policy_action = db.Column(db.String(40), default="none", nullable=False)
    triggered_rule_ids = db.Column(db.JSON, default=list, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)


class Document(db.Model):
    __tablename__ = "documents"

    id = db.Column(db.String(36), primary_key=True, default=new_uuid)
    owner_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    owner_session_key = db.Column(db.String(64), nullable=True, index=True)
    stored_filename = db.Column(db.String(255), nullable=False)
    original_name = db.Column(db.String(255), nullable=False)
    file_hash = db.Column(db.String(64), nullable=False, index=True)
    page_count = db.Column(db.Integer, default=0, nullable=False)
    access_level = db.Column(db.String(32), default="session", nullable=False)
    index_status = db.Column(db.String(32), default="indexed", nullable=False)
    structured_facts = db.Column(db.JSON, default=list, nullable=False)
    policy_tags = db.Column(db.JSON, default=list, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = db.Column(db.DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    chunks = db.relationship(
        "DocumentChunk",
        backref="document",
        order_by="DocumentChunk.chunk_index",
        cascade="all, delete-orphan",
    )


class DocumentChunk(db.Model):
    __tablename__ = "document_chunks"

    id = db.Column(db.String(36), primary_key=True, default=new_uuid)
    document_id = db.Column(
        db.String(36),
        db.ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    page_number = db.Column(db.Integer, default=1, nullable=False)
    chunk_index = db.Column(db.Integer, default=0, nullable=False)
    raw_text = db.Column(db.Text, nullable=False)
    sanitized_text = db.Column(db.Text, nullable=False)
    embedding_vector = db.Column(db.JSON, default=list, nullable=False)
    has_restricted_content = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)


class RestrictionRule(db.Model):
    __tablename__ = "restriction_rules"

    id = db.Column(db.String(36), primary_key=True, default=new_uuid)
    name = db.Column(db.String(160), nullable=False)
    description = db.Column(db.Text, default="", nullable=False)
    entity = db.Column(db.String(160), default="", nullable=False, index=True)
    topic = db.Column(db.String(160), default="", nullable=False)
    restricted_phrases = db.Column(db.JSON, default=list, nullable=False)
    synonyms = db.Column(db.JSON, default=list, nullable=False)
    example_questions = db.Column(db.JSON, default=list, nullable=False)
    protected_values = db.Column(db.JSON, default=list, nullable=False)
    protected_fields = db.Column(db.JSON, default=list, nullable=False)
    regex_patterns = db.Column(db.JSON, default=list, nullable=False)
    document_ids = db.Column(db.JSON, default=list, nullable=False)
    source_restrictions = db.Column(db.JSON, default=list, nullable=False)
    contextual_conditions = db.Column(db.JSON, default=dict, nullable=False)
    alternative_response = db.Column(db.Text, nullable=False)
    action_type = db.Column(db.String(32), default="replace", nullable=False)
    matching_mode = db.Column(db.String(32), default="hybrid", nullable=False)
    semantic_threshold = db.Column(db.Float, default=0.52, nullable=False)
    priority = db.Column(db.Integer, default=100, nullable=False)
    enabled = db.Column(db.Boolean, default=True, nullable=False, index=True)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = db.Column(db.DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class ProviderConfig(db.Model):
    __tablename__ = "provider_configs"

    id = db.Column(db.String(36), primary_key=True, default=new_uuid)
    name = db.Column(db.String(32), unique=True, nullable=False)
    display_name = db.Column(db.String(64), nullable=False)
    enabled = db.Column(db.Boolean, default=True, nullable=False)
    priority = db.Column(db.Integer, default=10, nullable=False)
    model_name = db.Column(db.String(120), nullable=False)
    free_only_enforced = db.Column(db.Boolean, default=True, nullable=False)
    connection_status = db.Column(db.String(32), default="unconfigured", nullable=False)
    last_checked_at = db.Column(db.DateTime(timezone=True), nullable=True)
    cooldown_until = db.Column(db.DateTime(timezone=True), nullable=True)
    request_count = db.Column(db.Integer, default=0, nullable=False)
    total_tokens = db.Column(db.Integer, default=0, nullable=False)
    total_latency_ms = db.Column(db.Integer, default=0, nullable=False)
    last_error_sanitized = db.Column(db.String(300), nullable=True)
    updated_at = db.Column(db.DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class AuditLog(db.Model):
    __tablename__ = "audit_logs"

    id = db.Column(db.String(36), primary_key=True, default=new_uuid)
    request_id = db.Column(db.String(64), nullable=False, index=True)
    user_id = db.Column(db.String(36), nullable=True)
    triggered_rule_id = db.Column(db.String(36), nullable=True)
    matching_method = db.Column(db.String(48), default="none", nullable=False)
    selected_provider = db.Column(db.String(40), default="none", nullable=False)
    action_taken = db.Column(db.String(48), default="allow", nullable=False)
    success = db.Column(db.Boolean, default=True, nullable=False)
    latency_ms = db.Column(db.Integer, default=0, nullable=False)
    details_sanitized = db.Column(db.JSON, default=dict, nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), default=utcnow, nullable=False, index=True)


class AppSetting(db.Model):
    __tablename__ = "app_settings"

    key = db.Column(db.String(80), primary_key=True)
    value = db.Column(db.Text, nullable=False)
    updated_at = db.Column(db.DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
