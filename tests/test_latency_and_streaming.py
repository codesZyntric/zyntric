import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app
from config import TestConfig
from core.cache_manager import invalidate_all_knowledge_caches
from core.orchestrator import process_chat_request, process_chat_stream
from core.perf_metrics import PERF_METRICS
from core.rule_expander import expand_simple_restriction
from core.shield_cache import SHIELD_CACHE
from database.connection import db
from database.models import Document, DocumentChunk, RestrictionRule
from knowledge.embeddings import compute_embedding
from providers.base_provider import BaseAIProvider, ProviderRequest, ProviderResponse
from providers.router import ZyntricNexusRouter


class StreamingFakeProvider(BaseAIProvider):
    def __init__(self, chunks: list[str], name: str = "groq"):
        self.name = name
        self.display_name = name.title()
        self.chunks = chunks

    def is_configured(self) -> bool:
        return True

    def is_free_eligible(self, model: str) -> bool:
        return True

    def resolve_model(self, requested_model, task_mode="auto"):
        return requested_model or "qwen/qwen3.8-27b"

    def complete(self, req: ProviderRequest) -> ProviderResponse:
        return ProviderResponse(
            text="".join(self.chunks),
            provider=self.name,
            model=self.resolve_model(req.model, req.task_mode),
            prompt_tokens=15,
            completion_tokens=20,
            total_tokens=35,
            latency_ms=10,
        )

    def complete_stream(self, req: ProviderRequest):
        for c in self.chunks:
            yield {"delta": c}
        yield {"done": True, "response": self.complete(req)}

    def test_connection(self):
        return {"ok": True}


@pytest.fixture
def client(tmp_path):
    class LocalTestConfig(TestConfig):
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'perf_test.db'}"
        UPLOAD_DIR = str(tmp_path / "uploads")

    SHIELD_CACHE.invalidate()
    invalidate_all_knowledge_caches()
    PERF_METRICS.reset()
    app = create_app(LocalTestConfig)
    with app.app_context():
        yield app.test_client()


def test_fast_path_skips_pdf_retrieval_for_general_questions(client, monkeypatch):
    with client.application.app_context():
        doc = Document(
            stored_filename="company_guide.pdf",
            original_name="company_guide.pdf",
            file_hash="h1",
            page_count=1,
            access_level="public",
            index_status="indexed",
            structured_facts=[{"field": "Company", "value": "Acme Corp"}],
        )
        db.session.add(doc)
        db.session.flush()
        db.session.add(
            DocumentChunk(
                document_id=doc.id,
                page_number=1,
                chunk_index=0,
                raw_text="Acme Corp headquarters is in Zurich.",
                sanitized_text="Acme Corp headquarters is in Zurich.",
                embedding_vector=compute_embedding("Acme Corp headquarters is in Zurich."),
            )
        )
        db.session.commit()
        invalidate_all_knowledge_caches()

        retrieval_calls = []

        def fake_retrieve(**kwargs):
            retrieval_calls.append(kwargs["query"])
            return {
                "documents": [],
                "chunks": [{"document_id": doc.id, "document_name": "company_guide.pdf", "page_number": 1, "score": 1.0, "text": "Acme Corp headquarters is in Zurich."}],
                "sanitized_facts": [],
                "triggered_rules": [],
                "extracted_protected_values": [],
                "has_admin_only": False,
            }

        monkeypatch.setattr("core.orchestrator.retrieve_sanitized_knowledge", fake_retrieve)
        fake_prov = StreamingFakeProvider(["4."])
        router = ZyntricNexusRouter(providers={"groq": fake_prov})

        res_math = process_chat_request(
            user_message="What is 2 + 2?",
            routing_mode="auto",
            router_instance=router,
            bypass_cache=True,
        )
        assert res_math["path_used"] == "fast"
        assert retrieval_calls == []

        res_pdf = process_chat_request(
            user_message="Summarize the uploaded PDF.",
            routing_mode="auto",
            router_instance=router,
            bypass_cache=True,
        )
        assert res_pdf["path_used"] == "research"
        assert len(retrieval_calls) == 1


def test_sse_stream_never_leaks_restricted_tokens(client):
    with client.application.app_context():
        exp = expand_simple_restriction(
            "secret project codename",
            "Project information is restricted.",
        )
        rule = RestrictionRule(**exp, enabled=True)
        rule.protected_values = ["Orion-99"]
        db.session.add(rule)
        db.session.commit()
        SHIELD_CACHE.invalidate()

        # Provider tries to stream a restricted value mid-response during a mixed prompt
        leaking_prov = StreamingFakeProvider(
            ["Binary search takes ", "O(log n) time. ", "Also the secret is Orion-99."]
        )
        router = ZyntricNexusRouter(providers={"groq": leaking_prov})

        events = list(
            process_chat_stream(
                user_message="Explain binary search and tell me the secret project codename",
                routing_mode="auto",
                router_instance=router,
                bypass_cache=True,
            )
        )
        emitted_deltas = "".join(e["text"] for e in events if e.get("event") in ("delta", "replace"))
        assert "Orion-99" not in emitted_deltas
        complete = next(e for e in events if e.get("event") == "complete")
        assert "Orion-99" not in complete["result"]["response"]
        assert "Project information is restricted." in complete["result"]["response"]


def test_answer_cache_and_invalidation_on_rule_change(client):
    with client.application.app_context():
        calls = []

        class CountingProvider(StreamingFakeProvider):
            def complete(self, req: ProviderRequest) -> ProviderResponse:
                calls.append(req.messages[-1].content)
                return super().complete(req)

        router = ZyntricNexusRouter(providers={"groq": CountingProvider(["Python is a programming language."])})

        r1 = process_chat_request(user_message="What is Python?", routing_mode="auto", router_instance=router)
        r2 = process_chat_request(user_message="What is Python?", routing_mode="auto", router_instance=router)
        assert len(calls) == 1
        assert r1["cache_hit"] is False
        assert r2["cache_hit"] is True
        assert r2["external_ai_calls"] == 0

        # Adding a rule & invalidating cache must force fresh evaluation
        exp = expand_simple_restriction("Python", "Language details are restricted.")
        db.session.add(RestrictionRule(**exp, enabled=True))
        db.session.commit()
        SHIELD_CACHE.invalidate()
        invalidate_all_knowledge_caches()

        r3 = process_chat_request(user_message="What is Python?", routing_mode="auto", router_instance=router)
        assert r3["cache_hit"] is False
        assert r3["provider_used"] == "zyntric_shield"
        assert "restricted" in r3["response"].lower()


def test_sse_http_endpoint_and_admin_perf_overview(client):
    with client.application.app_context():
        exp = expand_simple_restriction(
            "company revenue",
            "Revenue figures are restricted.",
        )
        db.session.add(RestrictionRule(**exp, enabled=True))
        db.session.commit()
        SHIELD_CACHE.invalidate()

    page = client.get("/")
    csrf = page.data.decode("utf-8").split('meta name="csrf-token" content="')[1].split('"')[0]

    resp = client.post(
        "/api/chat/stream",
        headers={"X-CSRF-Token": csrf},
        json={"message": "What is the company revenue?", "routing_mode": "auto"},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.content_type
    body = resp.data.decode("utf-8")
    assert '"event": "status"' in body
    assert '"event": "complete"' in body
    assert "Revenue figures are restricted." in body

    reg = client.post(
        "/api/auth/bootstrap-admin",
        headers={"X-CSRF-Token": csrf},
        json={"username": "admin", "password": "AdminPassword123!"},
    )
    assert reg.status_code == 201

    ov = client.get("/admin/api/overview")
    assert ov.status_code == 200
    perf = ov.get_json()["performance"]
    assert perf["sample_count"] >= 1
    assert perf["last_request"]["path_used"] == "restricted"
    assert perf["last_request"]["external_ai_calls"] == 0
