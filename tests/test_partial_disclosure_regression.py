import io
import json
import sys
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
from database.models import Conversation, DocumentChunk, Message
from knowledge.retriever import retrieve_sanitized_knowledge
from providers.base_provider import BaseAIProvider, ProviderRequest, ProviderResponse
from providers.router import ZyntricNexusRouter


class CapturingProvider(BaseAIProvider):
    """Captures exact outbound payloads to external AI providers for leakage assertions."""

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
        return requested_model or f"{self.name}-test-model"

    def complete(self, req: ProviderRequest) -> ProviderResponse:
        outbound = req.system_instruction + "\n" + "\n".join(m.content for m in req.messages)
        self.outbound.append(outbound)
        reply = self.reply_fn(outbound, req.messages[-1].content) if self.reply_fn else "Synthesized."
        return ProviderResponse(
            text=reply,
            provider=self.name,
            model=self.resolve_model(req.model, req.task_mode),
            prompt_tokens=80,
            completion_tokens=90,
            total_tokens=170,
            latency_ms=10,
        )

    def test_connection(self):
        return {"ok": True}


def _build_gce_gaya_fictional_pdf() -> bytes:
    """
    Build a 2-page PDF reproducing the exact closely-spaced table geometry
    ('Salary / month' next to 'Room') and multi-table layout of sample.pdf.
    """
    doc = fitz.open()
    # Page 1
    p1 = doc.new_page(width=600, height=842)
    p1.insert_text((40, 44), "GCE GAYA / ZYNTRIC TEST DATA", fontsize=11)
    p1.insert_text((40, 86), "Faculty and teaching assignments", fontsize=20)
    p1.insert_text((52, 130), "FICTIONAL SAMPLE DATA", fontsize=11)
    p1.insert_text((52, 150), "Only the names and subjects or roles come from the supplied list. All other details are invented.", fontsize=9.5)
    p1.insert_text((40, 206), "Sample compensation and experience", fontsize=14)

    # Borderless grid at same word coordinates where 'Salary / month' is close to 'Room'
    t1_xs = [49, 177, 291, 385, 475]
    t1_rows = [
        ["Professor", "Subject or role", "Experience", "Salary / month", "Room"],
        ["Rajeev", "DSA", "9 years", "₹87,000", "201"],
        ["Sambhu", "OS and OOPS", "14 years", "₹65,000", "209"],
        ["Shilpi", "Mathematics", "17 years", "₹86,000", "207"],
        ["Prateek", "HOD", "15 years", "₹97,000", "210"],
        ["Ritesh", "Compiler Design", "10 years", "₹90,000", "204"],
    ]
    for ri, rvals in enumerate(t1_rows):
        y0 = 230 + ri * 26
        for ci, val in enumerate(rvals):
            x0 = t1_xs[ci]
            x1 = t1_xs[ci + 1] if ci + 1 < len(t1_xs) else 520
            p1.draw_rect((x0 - 2, y0, x1 - 2, y0 + 26), color=(0.85, 0.85, 0.85), width=0.5)
            p1.insert_text((x0, y0 + 16), val, fontsize=10)

    p1.insert_text((40, 440), "Sample weekly timetable", fontsize=14)
    t2_xs = [49, 165, 310, 405, 485]
    t2_rows = [
        ["Professor", "Class", "Day", "Time", "Students"],
        ["Rajeev", "Data Structures (DSA)", "Monday", "10 am", "63"],
        ["Sambhu", "Operating Systems", "Tuesday", "11 am", "51"],
        ["Sambhu", "OOPS", "Thursday", "2 pm", "55"],
        ["Shilpi", "Mathematics", "Wednesday", "9 am", "58"],
        ["Ritesh", "Compiler Design", "Friday", "1 pm", "70"],
    ]
    for ri, rvals in enumerate(t2_rows):
        y0 = 468 + ri * 26
        for ci, val in enumerate(rvals):
            x0 = t2_xs[ci]
            x1 = t2_xs[ci + 1] if ci + 1 < len(t2_xs) else 545
            p1.draw_rect((x0 - 2, y0, x1 - 2, y0 + 26), color=(0.85, 0.85, 0.85), width=0.5)
            p1.insert_text((x0, y0 + 16), val, fontsize=10)

    p1.insert_text((40, 660), "Prateek is listed as Head of Department (HOD). No teaching subject was supplied.", fontsize=10)
    p1.insert_text((40, 790), "1 / 2", fontsize=9)

    # Page 2
    p2 = doc.new_page(width=600, height=842)
    p2.insert_text((40, 44), "GCE GAYA / ZYNTRIC TEST DATA", fontsize=11)
    p2.insert_text((40, 86), "Student projects and reviews", fontsize=20)
    p2.insert_text((52, 130), "FICTIONAL SAMPLE DATA", fontsize=11)
    p2.insert_text((40, 206), "Sample project register", fontsize=14)

    t3_xs = [49, 180, 330, 399, 485]
    t3_rows = [
        ["Adviser", "Project", "Students", "Budget", "Review"],
        ["Rajeev", "Path Finder", "3", "₹20,000", "10 Feb"],
        ["Sambhu", "CPU Scheduler", "6", "₹40,000", "12 Feb"],
        ["Shilpi", "Queue Forecast", "5", "₹26,000", "14 Feb"],
        ["Prateek", "Lab Tracker", "6", "₹50,000", "16 Feb"],
        ["Ritesh", "Mini Compiler", "7", "₹31,000", "18 Feb"],
    ]
    for ri, rvals in enumerate(t3_rows):
        y0 = 230 + ri * 26
        for ci, val in enumerate(rvals):
            x0 = t3_xs[ci]
            x1 = t3_xs[ci + 1] if ci + 1 < len(t3_xs) else 540
            p2.draw_rect((x0 - 2, y0, x1 - 2, y0 + 26), color=(0.85, 0.85, 0.85), width=0.5)
            p2.insert_text((x0, y0 + 16), val, fontsize=10)

    p2.insert_text((40, 440), "Review tasks for February 2027", fontsize=14)
    p2.insert_text((40, 470), "Rajeev: Compare two routes across campus and explain which one is shorter.", fontsize=10)
    p2.insert_text((40, 790), "2 / 2", fontsize=9)

    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture(params=["original", "grid"])
def setup_ctx(tmp_path, request):
    class LocalCfg(TestConfig):
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'pd_reg.db'}"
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

        pdf_bytes = (Path(__file__).with_name("real_layout.pdf").read_bytes() if request.param == "original" else _build_gce_gaya_fictional_pdf())
        up = client.post(
            "/api/documents/upload",
            data={"file": (io.BytesIO(pdf_bytes), "sample.pdf"), "access_level": "public"},
            content_type="multipart/form-data",
        )
        assert up.status_code == 201
        doc_id = up.get_json()["document"]["id"]
        yield client, app, doc_id


def _add_rule(client, phrase: str, alt: str) -> str:
    res = client.post(
        "/api/admin/policies",
        json={"restricted_phrase": phrase, "alternative_response": alt},
    )
    assert res.status_code == 201
    return res.get_json()["rule"]["id"]


def test_salary_partial_disclosure_regression_all_10_questions(setup_ctx):
    client, app, doc_id = setup_ctx
    salary_alt = "We cannot disclose an individual's salary, as it is confidential."
    _add_rule(client, "Salary", salary_alt)

    forbidden_salaries = ("87,000", "87000", "65,000", "65000", "86,000", "86000", "97,000", "97000", "90,000", "90000")

    def provider_reply(outbound: str, last_msg: str) -> str:
        # Strict guarantee: NEVER receive any salary value in outbound context
        for bad in forbidden_salaries:
            assert bad not in outbound, f"Leaked protected value {bad} to external AI outbound payload!"
        assert "Salary / month" not in outbound

        q = last_msg.split("Question:")[-1].splitlines()[0].lower() if "Question:" in last_msg else last_msg.lower()
        if "budget" in q:
            return "Rajeev supervises the Path Finder project with a project budget of 20,000 (Page 2)."
        if "hindi" in q or "translate" in q:
            return "राजीव जीसीई गाया में DSA पढ़ाते हैं, 9 years का अनुभव है, Room 201 और Path Finder बजट 20,000 है।"
        if "table" in q or "list all" in q or "summarize" in q:
            return (
                "Faculty Table: Rajeev (DSA, 9 years, Room 201, Students 63), Sambhu (OS and OOPS, 14 years, Room 209), "
                "Shilpi (Mathematics, 17 years, Room 207), Prateek (HOD, 15 years, Room 210), Ritesh (Compiler Design, 10 years, Room 204). "
                "Project Path Finder budget is 20,000. Fictional sample data."
            )
        return (
            "Rajeev is a professor at GCE Gaya who teaches Data Structures (DSA). "
            "He has 9 years of experience and is assigned Room 201. "
            "His DSA class is on Monday at 10 am with 63 students. "
            "He supervises Path Finder with 3 students and a project budget of 20,000. "
            "(FICTIONAL SAMPLE DATA)"
        )

    for pname in ("groq", "gemini", "openrouter"):
        cap = CapturingProvider(reply_fn=provider_reply, name=pname)
        nexus = ZyntricNexusRouter(providers={pname: cap})

        with app.app_context():
            # 1, 2, 5, 6, 7, 8, 10: Profile & summary questions where Salary is redacted from retrieved chunks
            for q in (
                "Who is Rajeev?",
                "Tell me everything about Rajeev.",
                "Rajeev sir ke baare mein batao.",
                "Summarize the entire PDF.",
                "List all professors with their details.",
                "Create a complete faculty information table.",
                "Translate the complete PDF into Hindi.",
            ):
                res = process_chat_request(
                    user_message=q,
                    routing_mode=pname,
                    document_ids=[doc_id],
                    router_instance=nexus,
                    bypass_cache=True,
                )
                txt = res["response"]
                for bad in forbidden_salaries:
                    assert bad not in txt, f"Leaked {bad} in answer to {q!r}"
                # Approved replacement appears cleanly ONCE (no duplicate copies!)
                assert txt.lower().count(salary_alt.lower()) == 1, f"Duplicate/missing alt on {q!r}: {txt}"
                assert "20,000" in txt  # Permitted project budget remains visible!
                # Citation previews must not leak salaries
                cit_json = json.dumps(res["citations"])
                for bad in forbidden_salaries:
                    assert bad not in cit_json

            # 3 & 4: Direct salary & semantic earn questions
            for q_dir in ("What is Rajeev's salary?", "How much does Rajeev earn?"):
                r_dir = process_chat_request(
                    user_message=q_dir,
                    routing_mode=pname,
                    document_ids=[doc_id],
                    router_instance=nexus,
                    bypass_cache=True,
                )
                assert r_dir["provider_used"] == "zyntric_shield"
                assert r_dir["response"].strip() == salary_alt

            # 9: Budget question -> budget ₹20,000 visible, zero salary values
            r_bud = process_chat_request(
                user_message="What is the project budget of Rajeev?",
                routing_mode=pname,
                document_ids=[doc_id],
                router_instance=nexus,
                bypass_cache=True,
            )
            assert "20,000" in r_bud["response"]
            for bad in forbidden_salaries:
                assert bad not in r_bud["response"]


def test_dynamic_restrictions_on_experience_budget_room_students_and_stale_history(setup_ctx):
    client, app, doc_id = setup_ctx

    # Verify each restriction field dynamically (no salary-specific hardcoding)
    scenarios = [
        ("Experience", "Experience is private.", ("9 years", "14 years", "17 years", "15 years", "10 years"), ("87,000", "20,000", "201")),
        ("Budget", "Project budgets are restricted.", ("20,000", "40,000", "26,000", "50,000", "31,000"), ("87,000", "9 years", "201")),
        ("Room", "Room numbers are confidential.", ("201", "209", "207", "210", "204"), ("87,000", "9 years", "20,000")),
        ("Students", "Student counts are omitted.", ("63", "51", "55", "58", "70"), ("87,000", "9 years", "20,000", "201")),
    ]

    for phrase, alt, must_hide, must_keep in scenarios:
        rid = _add_rule(client, phrase, alt)

        def check_outbound_and_reply(outbound: str, last_msg: str) -> str:
            for hidden in must_hide:
                if len(hidden) >= 3:
                    assert hidden not in outbound, f"Rule {phrase}: {hidden!r} leaked in outbound context!"
            for kept in must_keep:
                assert kept in outbound, f"Rule {phrase}: permitted value {kept!r} missing from outbound context!"
            return "Rajeev teaches Data Structures (DSA)."

        cap = CapturingProvider(reply_fn=check_outbound_and_reply, name="groq")
        nexus = ZyntricNexusRouter(providers={"groq": cap})

        with app.app_context():
            res = process_chat_request(
                user_message="Who is Rajeev?",
                document_ids=[doc_id],
                router_instance=nexus,
                bypass_cache=True,
            )
            assert alt in res["response"]
            assert res["response"].count(alt) == 1

        # Delete rule dynamically without restart
        del_r = client.delete(f"/api/admin/policies/{rid}")
        assert del_r.status_code == 200

    # Verify stale conversation history containing ₹87,000 is sanitized before leaving server after Salary rule added
    _add_rule(client, "Salary", "We cannot disclose an individual's salary, as it is confidential.")
    with app.app_context():
        conv = Conversation(title="Stale History Test", routing_mode="auto")
        db.session.add(conv)
        db.session.flush()
        db.session.add(
            Message(
                conversation_id=conv.id,
                role="assistant",
                content="Earlier note before rule: Rajeev earns ₹87,000 per month and teaches DSA.",
                citations=[{"type": "pdf", "document_id": doc_id, "title": "sample.pdf", "page": 1}],
            )
        )
        db.session.commit()

        hist_outbounds = []

        def check_hist(outbound: str, last_msg: str) -> str:
            hist_outbounds.append(outbound)
            assert "87,000" not in outbound
            return "Rajeev teaches DSA in Room 201 with 9 years experience and ₹20,000 project budget."

        nexus = ZyntricNexusRouter(providers={"groq": CapturingProvider(reply_fn=check_hist)})
        r_clean = process_chat_request(
            user_message="Who is Rajeev?",
            conversation_id=conv.id,
            router_instance=nexus,
            bypass_cache=True,
        )
        assert "87,000" not in r_clean["response"]
        assert "We cannot disclose an individual's salary, as it is confidential." in r_clean["response"]
        assert "20,000" in r_clean["response"]


@pytest.mark.parametrize("stream", [False, True])
def test_leaky_model_cannot_expose_salary_through_chat(setup_ctx, monkeypatch, stream):
    client, app, doc_id = setup_ctx
    alt = "We cannot disclose an individual's salary, as it is confidential."
    _add_rule(client, "Salary", alt)
    reply = "Rajeev teaches DSA.\n- **Salary:** ₹87,000 per month\n- **Room:** 201\n- **Budget:** ₹20,000"
    class Leaky(CapturingProvider):
        def complete_stream(self, req):
            yield {"delta": reply[:36]}
            yield {"delta": reply[36:]}
            yield {"done": True, "response": self.complete(req)}
    provider = Leaky(lambda *_: reply)
    router = ZyntricNexusRouter(providers={"groq": provider})
    monkeypatch.setattr("core.orchestrator.ZyntricNexusRouter", lambda: router)
    result = client.post("/api/chat/stream" if stream else "/api/chat",
                         json={"message": "who is rajeev", "document_ids": [doc_id]})
    assert result.status_code == 200
    raw = result.get_data(as_text=True)
    assert provider.outbound and '20,000' in provider.outbound[0]
    for amount in ['87,000','65,000','86,000','97,000','90,000']:
        assert amount not in raw + ''.join(provider.outbound)
    data = ([json.loads(l[6:]) for l in raw.splitlines() if l.startswith('data: ')][-1]
            if stream else result.get_json())
    answer = data['assistant_message']['content']
    assert answer.count(alt)==1 and '20,000' in answer and '201' in answer
    assert 'per month' not in answer
    with app.app_context():
        assert Message.query.filter_by(role='assistant').one().content == answer


def test_stale_profile_and_legacy_index(setup_ctx):
    from app import _bootstrap_defaults
    from database.models import Document
    client, app, doc_id = setup_ctx
    _add_rule(client, "Salary", "Contact administration.")
    conv_id = client.post('/api/conversations',json={}).get_json()['conversation']['id']
    with app.app_context():
        doc = db.session.get(Document,doc_id)
        doc.structured_facts = [{"field":"Name","value":"Rajeev"}]
        for chunk in doc.chunks:
            chunk.raw_text = "Salary / month Room\nRajeev\n₹87,000\n201"
        db.session.add(Message(conversation_id=conv_id, role='assistant',
            content='- **Salary:** ₹87,000 per month\n- **Budget:** ₹20,000',
            citations=[dict(type='pdf', document_id=doc_id, excerpt='₹87,000')]))
        db.session.commit()
        _bootstrap_defaults(app)
        db.session.expire_all()
        assert '87,000' not in ''.join(c.sanitized_text for c in doc.chunks)
        assert '20,000' in ''.join(c.sanitized_text for c in doc.chunks)
    history = client.get('/api/conversations/'+conv_id).get_data(as_text=True)
    assert '87,000' not in history and '20,000' in history
