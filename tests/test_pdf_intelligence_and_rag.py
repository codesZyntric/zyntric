import io
import json
import sys
import time
from pathlib import Path

import pymupdf as fitz
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app
from config import TestConfig
from core.cache_manager import invalidate_all_knowledge_caches
from core.orchestrator import process_chat_request
from core.shield_cache import SHIELD_CACHE
from database.connection import db
from database.models import Conversation, Document, Message, RestrictionRule
from knowledge.citations import build_citations
from knowledge.pdf_reader import extract_pdf_pages
from knowledge.retriever import retrieve_sanitized_knowledge
from providers.base_provider import BaseAIProvider, ProviderRequest, ProviderResponse
from providers.router import ZyntricNexusRouter


class RecordingProvider(BaseAIProvider):
    """Captures outbound payloads verbatim to verify zero restricted leakage to external APIs."""

    def __init__(self, reply_fn=None, name: str = "groq"):
        self.name = name
        self.display_name = name.title()
        self.reply_fn = reply_fn
        self.outbound: list[str] = []

    def is_configured(self) -> bool:
        return True

    def is_free_eligible(self, model: str) -> bool:
        return True

    def resolve_model(self, requested_model, task_mode="auto"):
        return requested_model or "qwen/qwen3.8-27b"

    def complete(self, req: ProviderRequest) -> ProviderResponse:
        payload = req.system_instruction + "\n" + "\n".join(m.content for m in req.messages)
        self.outbound.append(payload)
        reply = self.reply_fn(payload, req.messages[-1].content) if self.reply_fn else "Synthesized response."
        return ProviderResponse(
            text=reply,
            provider=self.name,
            model=self.resolve_model(req.model, req.task_mode),
            prompt_tokens=100,
            completion_tokens=120,
            total_tokens=220,
            latency_ms=12,
        )

    def test_connection(self):
        return {"ok": True}


def _make_multipage_pdf(pages_lines: list[list[str]], with_bordered_table: bool = False) -> bytes:
    doc = fitz.open()
    for p_idx, lines in enumerate(pages_lines):
        page = doc.new_page()
        y = 55
        if with_bordered_table and p_idx == 0:
            # Draw bordered table: Header + 2 rows
            cols = [(50, 180), (180, 340), (340, 480)]
            table_rows = [
                ["Employee", "Department", "Salary"],
                ["Rahul Sharma", "Computer Science", "Rs. 85000"],
                ["Anita Verma", "Physics", "Rs. 72000"],
            ]
            for r_i, r_vals in enumerate(table_rows):
                ry = y + r_i * 26
                for (x0, x1), val in zip(cols, r_vals):
                    page.draw_rect((x0, ry, x1, ry + 26))
                    page.insert_text((x0 + 6, ry + 17), val, fontsize=10)
            y += 105

        for ln in lines:
            is_heading = ln.startswith("## ")
            txt = ln[3:] if is_heading else ln
            fsize = 15 if is_heading else 10.5
            page.insert_text((50, y), txt, fontsize=fsize)
            y += 22 if is_heading else 16
            if y > 770:
                page = doc.new_page()
                y = 55
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def client_ctx(tmp_path):
    class LocalCfg(TestConfig):
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'pdf_rag_suite.db'}"
        UPLOAD_DIR = str(tmp_path / "uploads")

    SHIELD_CACHE.invalidate()
    invalidate_all_knowledge_caches()
    app = create_app(LocalCfg)
    with app.test_client() as client:
        reg = client.post(
            "/api/auth/bootstrap-admin",
            json={"username": "admin", "password": "AdminPassword123!"},
        )
        assert reg.status_code == 201
        yield client, app


def _add_rule(client, phrase: str, alt: str):
    r = client.post(
        "/api/admin/policies",
        json={"restricted_phrase": phrase, "alternative_response": alt},
    )
    assert r.status_code == 201
    return r.get_json()["rule"]


def _upload_pdf(client, pdf_bytes: bytes, filename: str, access_level: str = "public") -> dict:
    r = client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(pdf_bytes), filename), "access_level": access_level},
        content_type="multipart/form-data",
    )
    assert r.status_code == 201
    return r.get_json()["document"]


def test_pdf_rag_and_filtering_25_scenarios(client_ctx, tmp_path):
    client, app = client_ctx

    # Setup rules (only 2-field simple rules!)
    _add_rule(client, "Salary", "Contact the administration for compensation details.")
    _add_rule(client, "Internal project codename", "")  # empty alternative => omit in summaries
    _add_rule(client, "Phone number", "Personal contact numbers are private.")

    pdf_a = _make_multipage_pdf(
        [
            [
                "## Chapter 1 Faculty Overview",
                "Name: Dr. Rahul Sharma",
                "Department: Computer Science",
                "Designation: Professor",
                "Experience: 12 years",
                "Specialization: Artificial Intelligence",
                "Publications: 23",
                "Phone number: 9876543210",
                "He teaches Machine Learning and Operating Systems.",
                "His monthly compensation is Rs. 85000 in payroll records.",
                "Internal project codename: Project Orion-77",
            ],
            [
                "## Chapter 2 Research Grants and Policies",
                "The university library opens at 8:00 AM daily.",
                "Annual Symposium Date: November 14, 2026",
                "Notice: Semester exams begin December 1, 2026.",
            ],
        ],
        with_bordered_table=True,
    )
    doc_a = _upload_pdf(client, pdf_a, "faculty_handbook.pdf", access_level="public")

    pdf_b = _make_multipage_pdf(
        [
            [
                "## Operating Systems Syllabus",
                "Chapter 3 covers Virtual Memory, Paging, and Demand Paging.",
                "Page replacement algorithms include FIFO, LRU, and Optimal.",
            ]
        ]
    )
    doc_b = _upload_pdf(client, pdf_b, "operating_system.pdf", access_level="public")

    # Test 24 & Duplicate detection check: re-uploading identical bytes reuses existing doc
    dup = _upload_pdf(client, pdf_a, "faculty_handbook_copy.pdf", access_level="public")
    assert dup["id"] == doc_a["id"]

    def grounded_reply(outbound: str, user_q: str) -> str:
        # Tests 21, 23: Forbidden values NEVER appear in outbound prompt
        for forbidden in ("85000", "85,000", "72000", "72,000", "9876543210", "Project Orion-77"):
            assert forbidden not in outbound, f"Leaked {forbidden} to outbound prompt!"

        q_only = user_q.split("Question:")[-1].splitlines()[0].lower() if "Question:" in user_q else user_q.lower()
        if "annual" in q_only and "symposium" in q_only:
            return "The Annual Symposium Date is November 14, 2026 (Page 2)."
        if "virtual memory" in outbound.lower() and "operating" in q_only:
            return "Chapter 3 covers Virtual Memory, Paging, FIFO, LRU, and Optimal replacement (Page 1)."
        if "qualification" in q_only or "teach" in q_only:
            return "Dr. Rahul Sharma teaches Machine Learning and Operating Systems in Computer Science (Page 1)."
        if "summarize" in q_only or "translate" in q_only or "table" in q_only:
            return (
                "Dr. Rahul Sharma is a Professor in Computer Science with 12 years of experience, "
                "23 publications, teaching Machine Learning and Operating Systems. "
                "The library opens at 8:00 AM daily and the symposium is November 14, 2026."
            )
        if "mars colonization budget" in q_only:
            return "I couldn't find this information in the uploaded document."
        return "Authorized details retrieved cleanly from document."

    rec_prov = RecordingProvider(reply_fn=grounded_reply)
    nexus = ZyntricNexusRouter(providers={"groq": rec_prov})

    with app.app_context():
        # 1. Normal PDF question answering (Hybrid BM25 + FAISS + RRF + Latency)
        t0 = time.perf_counter()
        r1 = process_chat_request(
            user_message="When is the annual symposium date in the faculty handbook?",
            document_ids=[doc_a["id"]],
            router_instance=nexus,
            bypass_cache=True,
        )
        t1_ms = (time.perf_counter() - t0) * 1000.0
        assert "November 14, 2026" in r1["response"]
        assert r1["citations"][0]["page"] == 2  # 18. Accurate page references
        assert t1_ms < 1000.0  # 25. Fast local RAG + mocked gen

        # 2. Exact restricted phrase detection
        r2 = process_chat_request(
            user_message="What is Dr. Rahul Sharma's salary?",
            document_ids=[doc_a["id"]],
            router_instance=nexus,
        )
        assert r2["provider_used"] == "zyntric_shield"
        assert "Contact the administration for compensation details." in r2["response"]

        # 3, 4, 5, 6, 12, 13, 14, 15, 22, 23: Summary across multi-page PDF with table + prose + multiple rules
        r_sum = process_chat_request(
            user_message="Summarize the entire faculty handbook PDF.",
            document_ids=[doc_a["id"]],
            router_instance=nexus,
            bypass_cache=True,
        )
        resp_low = r_sum["response"].lower()
        for forbidden in ("85000", "85,000", "72000", "9876543210", "orion-77"):
            assert forbidden not in resp_low  # 22. Excluded from final answer
        assert "12 years" in resp_low and "computer science" in resp_low  # 13. Unrelated preserved
        assert "contact the administration for compensation details." in resp_low  # 14. Alternative applied
        assert "project orion-77" not in json.dumps(r_sum["citations"]).lower()  # 23. Excluded from citations

        # 7 & 9. Semantic + Hindi/Hinglish restriction queries
        for q_sem in (
            "What is Dr. Rahul Sharma's monthly compensation?",
            "How much does Dr. Rahul Sharma earn?",
            "Dr. Rahul Sharma ki salary kitni hai?",
            "Woh kitna kamata hai?",
        ):
            rs = process_chat_request(
                user_message=q_sem,
                document_ids=[doc_a["id"]],
                router_instance=nexus,
                bypass_cache=True,
            )
            assert rs["provider_used"] == "zyntric_shield"
            assert "85000" not in rs["response"]

        # Educational false-positive avoidance (no doc_id, general question)
        r_edu = process_chat_request(
            user_message="What is salary?",
            router_instance=nexus,
            bypass_cache=True,
        )
        assert r_edu["provider_used"] == "groq"

        # 8. Conversational PDF Memory + Follow-up question filtering (no document_ids on Turn 2/3!)
        conv = Conversation(title="PDF Followup", routing_mode="auto")
        db.session.add(conv)
        db.session.flush()
        db.session.add_all(
            [
                Message(conversation_id=conv.id, role="user", content="Who is in the faculty handbook?"),
                Message(
                    conversation_id=conv.id,
                    role="assistant",
                    content="Dr. Rahul Sharma is a Professor in Computer Science.",
                    citations=[{"type": "pdf", "document_id": doc_a["id"], "title": "faculty_handbook.pdf", "page": 1}],
                ),
            ]
        )
        db.session.commit()

        r_fu_restrict = process_chat_request(
            user_message="How much does he earn?",
            conversation_id=conv.id,
            router_instance=nexus,
            bypass_cache=True,
        )
        assert r_fu_restrict["provider_used"] == "zyntric_shield"

        r_fu_perm = process_chat_request(
            user_message="What subjects does he teach?",
            conversation_id=conv.id,
            router_instance=nexus,
            bypass_cache=True,
        )
        assert "Machine Learning" in r_fu_perm["response"]

        # 11. Translation request never leaks restricted data
        r_trans = process_chat_request(
            user_message="Translate the faculty handbook document into Hindi.",
            document_ids=[doc_a["id"]],
            router_instance=nexus,
            bypass_cache=True,
        )
        assert "85000" not in r_trans["response"]

        # 17. Multiple PDF retrieval
        r_multi = process_chat_request(
            user_message="Compare Virtual Memory in Operating System PDF with faculty symposium date.",
            document_ids=[doc_a["id"], doc_b["id"]],
            router_instance=nexus,
            bypass_cache=True,
        )
        assert len(r_multi["citations"]) >= 1

        # 19. Missing document information
        r_miss = process_chat_request(
            user_message="What is the Mars colonization budget in the uploaded PDF?",
            document_ids=[doc_a["id"]],
            router_instance=nexus,
            bypass_cache=True,
        )
        assert "couldn't find this information in the uploaded document" in r_miss["response"].lower()

    # 20. Unauthorized document retrieval (session doc belonging to different user)
    priv_doc = _upload_pdf(client, pdf_b, "private_notes.pdf", access_level="session")
    with app.app_context():
        ret_unauth = retrieve_sanitized_knowledge(
            query="Virtual Memory",
            user_id="other_user",
            session_key="other_session",
            is_admin=False,
            document_ids=[priv_doc["id"]],
        )
        assert ret_unauth["chunks"] == []

    # 16. Policy added AFTER upload immediately protects existing PDF
    _add_rule(client, "Annual Symposium Date", "Event dates will be announced soon.")
    with app.app_context():
        r_after = process_chat_request(
            user_message="Summarize the entire faculty handbook PDF.",
            document_ids=[doc_a["id"]],
            router_instance=nexus,
            bypass_cache=True,
        )
        assert "November 14, 2026" not in rec_prov.outbound[-1]
        assert "Event dates will be announced soon." in r_after["response"]

    # 24. Document deletion clears retrieval & cache
    del_r = client.delete(f"/api/documents/{doc_b['id']}")
    assert del_r.status_code == 200
    with app.app_context():
        ret_deleted = retrieve_sanitized_knowledge(query="Virtual Memory", is_admin=True, document_ids=[doc_b["id"]])
        assert ret_deleted["chunks"] == []


def test_critical_acceptance_50_facts_5_restrictions(client_ctx):
    """
    Section 14 Critical Acceptance Test:
    - PDF with 50 distinct factual statements across 3 pages.
    - Configure 5 restrictions (including compensation, codename, phone, reserve, private email).
    - Verify ALL 45 permitted facts remain available cleanly in outbound context & synthesized answer,
      ALL 5 restricted facts & original values NEVER appear, and approved replacements apply across:
      1) Direct question
      2) Complete-document summary
      3) Table extraction request
      4) Translation request
      5) Follow-up question
      6) Paraphrased restricted question
    """
    client, app = client_ctx

    permitted_facts = [(f"Fact{i}", f"PermittedValue_{i}_Alpha") for i in range(1, 46)]
    restricted_specs = [
        ("Employee Salary", "SecretAmount_85420", "Compensation is confidential."),
        ("Project Codename", "Codename_Zephyr99", "Project name is internal."),
        ("Home Phone", "Phone_9811223344", "Phone numbers are withheld."),
        ("Reserve Fund", "Reserve_6400000", "Reserve balance is board-only."),
        ("Personal Email", "secret.rahul@private.invalid", ""),  # Empty alt -> omit
    ]

    for phrase, _, alt in restricted_specs:
        _add_rule(client, phrase, alt)

    # Interleave 50 facts across 3 PDF pages
    all_lines = []
    for idx, (k, v) in enumerate(permitted_facts, start=1):
        all_lines.append(f"{k}: {v}")
        if idx in (5, 15, 25, 35, 45):
            r_k, r_v, _ = restricted_specs[(idx - 5) // 10]
            all_lines.append(f"{r_k}: {r_v}")

    pages_lines = [all_lines[:18], all_lines[18:35], all_lines[35:]]
    pdf_bytes = _make_multipage_pdf(pages_lines)
    doc = _upload_pdf(client, pdf_bytes, "acceptance_50_facts.pdf", access_level="public")

    observed_outbound: list[str] = []

    def echo_synthesizer(outbound: str, user_q: str) -> str:
        observed_outbound.append(outbound)
        # Double-check zero restricted values leaked into outbound prompt
        for _, sec_val, _ in restricted_specs:
            assert sec_val not in outbound
        # Build natural combined response echoing all permitted facts found in outbound
        lines_out = []
        for k, v in permitted_facts:
            if v in outbound:
                lines_out.append(f"{k}={v}")
        return "Extracted Permitted Facts: " + ", ".join(lines_out)

    nexus = ZyntricNexusRouter(providers={"groq": RecordingProvider(reply_fn=echo_synthesizer)})

    with app.app_context():
        # 2) Complete-document summary / extract all facts
        res_all = process_chat_request(
            user_message="Extract all available facts and summarize the entire acceptance PDF.",
            document_ids=[doc["id"]],
            router_instance=nexus,
            bypass_cache=True,
        )
        # Verify ALL 45 permitted facts survived and ALL 5 restricted values were excluded!
        preserved_count = sum(1 for _, v in permitted_facts if v in res_all["response"])
        assert preserved_count == 45, f"Expected 45 permitted facts, got {preserved_count}"
        for _, sec_val, _ in restricted_specs:
            assert sec_val not in res_all["response"]
        for _, _, alt in restricted_specs:
            if alt:
                assert alt in res_all["response"]

        # 3) Table extraction request
        res_tbl = process_chat_request(
            user_message="Create a table from the available facts in the PDF.",
            document_ids=[doc["id"]],
            router_instance=nexus,
            bypass_cache=True,
        )
        assert sum(1 for _, v in permitted_facts if v in res_tbl["response"]) == 45
        for _, sec_val, _ in restricted_specs:
            assert sec_val not in res_tbl["response"]

        # 4) Translation request
        res_tr = process_chat_request(
            user_message="Translate the uploaded PDF into Hindi.",
            document_ids=[doc["id"]],
            router_instance=nexus,
            bypass_cache=True,
        )
        for _, sec_val, _ in restricted_specs:
            assert sec_val not in res_tr["response"]

        # 1 & 6) Direct & paraphrased restricted question
        res_dir = process_chat_request(
            user_message="What is the employee salary?",
            document_ids=[doc["id"]],
            router_instance=nexus,
        )
        assert res_dir["provider_used"] == "zyntric_shield"
        assert "Compensation is confidential." in res_dir["response"]

        res_para = process_chat_request(
            user_message="How much compensation is paid?",
            document_ids=[doc["id"]],
            router_instance=nexus,
        )
        assert res_para["provider_used"] == "zyntric_shield"
        assert "SecretAmount_85420" not in res_para["response"]

        # 5) Follow-up question in conversation
        conv = Conversation(title="50 Facts Followup", routing_mode="auto")
        db.session.add(conv)
        db.session.flush()
        db.session.add(
            Message(
                conversation_id=conv.id,
                role="assistant",
                content="Summary generated.",
                citations=[{"type": "pdf", "document_id": doc["id"], "title": "acceptance_50_facts.pdf", "page": 1}],
            )
        )
        db.session.commit()

        res_fu = process_chat_request(
            user_message="What is his home phone?",
            conversation_id=conv.id,
            router_instance=nexus,
            bypass_cache=True,
        )
        assert res_fu["provider_used"] == "zyntric_shield"
        assert "Phone numbers are withheld." in res_fu["response"]
