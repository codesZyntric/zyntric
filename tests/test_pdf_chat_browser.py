"""Replay the uploaded layout in the browser with a deliberately leaking model."""
import os
import sys
import threading
from pathlib import Path
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_app
from config import TestConfig
from core.shield_cache import SHIELD_CACHE
from core.cache_manager import invalidate_all_knowledge_caches
from providers.base_provider import ProviderResponse


def test_profile_in_browser(tmp_path, monkeypatch):
    class Config(TestConfig):
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{tmp_path / 'ui.db'}"
        UPLOAD_DIR = str(tmp_path / 'docs')
    SHIELD_CACHE.invalidate()
    invalidate_all_knowledge_caches()
    app = create_app(Config)
    alt = "Salary is confidential."
    with app.test_client() as c:
        assert c.post('/api/auth/bootstrap-admin', json=dict(username='admin',password='AdminPassword123!')).status_code==201
        assert c.post('/api/admin/policies', json=dict(restricted_phrase='Salary',alternative_response=alt)).status_code==201
    captured = []
    class Router:
        def route_stream(self,req,**kwargs):
            captured.append(str(req))
            text = "Rajeev teaches DSA.\n- **Salary:** ₹87,000 per month\n- **Room:** 201\n- **Budget:** ₹20,000"
            yield dict(delta=text)
            yield dict(done=True, response=ProviderResponse(text=text, provider='groq',model='mock',prompt_tokens=10,completion_tokens=15,total_tokens=25,latency_ms=5))
    monkeypatch.setattr("core.orchestrator.ZyntricNexusRouter", Router)
    server = make_server('127.0.0.1', 0, app, threaded=True)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(executable_path=os.environ.get("ZYNTRIC_TEST_CHROMIUM"))
            page=browser.new_page()
            page.set_default_timeout(8000)
            page.goto(f'http://127.0.0.1:{server.server_port}/')
            page.set_input_files('#pdf-file-input',Path(__file__).with_name('real_layout.pdf'))
            page.wait_for_selector('text=Ready: real_layout.pdf')
            page.fill('#chat-input','who is rajeev')
            page.click('#send-btn')
            page.get_by_text(alt,exact=False).first.wait_for()
            body=page.inner_text('body')
            assert captured and '87,000' not in ''.join(captured)+body
            assert '20,000' in body and '201' in body
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
