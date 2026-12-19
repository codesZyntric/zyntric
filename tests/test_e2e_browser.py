import os
import subprocess
import sys
import time
from pathlib import Path
import httpx
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def test_e2e_zyntric_browser_workflows(tmp_path):
    from werkzeug.security import generate_password_hash
    db_path = tmp_path / "zyntric_e2e.db"
    env = {
        **dict(os.environ),
        "FLASK_DEBUG": "false",
        "SECRET_KEY": "e2e-test-secret-key",
        "ADMIN_USERNAME": "admin",
        "ADMIN_PASSWORD_HASH": generate_password_hash("ZyntricAdmin2026!"),
        "DATABASE_URL": f"sqlite:///{db_path.as_posix()}",
    }

    def start_server():
        return subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from app import create_app; app = create_app(); app.run(host='127.0.0.1', port=5055, debug=False, use_reloader=False)",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    proc = start_server()

    try:
        base_url = "http://127.0.0.1:5055"
        for _ in range(30):
            try:
                r = httpx.get(f"{base_url}/api/health", timeout=1.5)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.3)

        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=os.environ.get("ZYNTRIC_TEST_CHROMIUM"))
            page = browser.new_page(viewport={"width": 1440, "height": 900})

            # 1. Chat UI & default light theme + dark toggle
            page.goto(base_url)
            assert "Welcome to Zyntric" in page.content()
            assert "Ask a question or upload a document." in page.content()
            assert "Intelligence. Redefined." not in page.content()
            assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "light"
            page.locator("#theme-toggle-btn").click()
            assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "dark"
            page.locator("#theme-toggle-btn").click()
            assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "light"

            # 2. Mobile 390px layout without overflow
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth > window.innerWidth") is False
            page.set_viewport_size({"width": 1440, "height": 900})

            # 3. Admin login & simple navigation
            page.goto(f"{base_url}/login")
            page.locator("#login-username").fill("admin")
            page.locator("#login-password").fill("ZyntricAdmin2026!")
            page.get_by_role("button", name="Sign in").click()
            page.wait_for_url(f"{base_url}/admin")
            admin_html = page.content()
            assert "Zyntric Admin Panel" in admin_html
            for nav_label in ("Overview", "Restrictions", "AI Providers", "Documents", "Logs"):
                assert nav_label in admin_html
            page.wait_for_selector("text=Total conversations")
            page.wait_for_selector("text=Average response time")

            # 4. Simplified 2-field Restrictions page (verify NO technical fields are shown)
            page.goto(f"{base_url}/admin/policies")
            content = page.content()
            for hidden_label in ("Semantic threshold", "Regex patterns", "Matching mode", "Protected values"):
                assert hidden_label not in content

            page.locator("#restricted-phrase").fill("Employee salary")
            page.locator("#alternative-response").fill("Please contact the administration for compensation details.")
            page.get_by_role("button", name="Add Restriction").click()
            page.wait_for_selector("text=Employee salary")

            # Also verify optional empty alternative response works in UI
            page.locator("#restricted-phrase").fill("Internal project codename")
            page.locator("#alternative-response").fill("")
            page.get_by_role("button", name="Add Restriction").click()
            page.wait_for_selector("text=Omit restricted information")

            # 4b. Test Playground UI
            page.goto(f"{base_url}/admin/playground")
            page.locator("#pg-query").fill("What is the employee salary?")
            page.locator("#pg-run-btn").click()
            page.wait_for_selector("text=Please contact the administration for compensation details.")

            # 5. Table-based AI Providers page (Groq, Gemini, OpenRouter)
            page.goto(f"{base_url}/admin/providers")
            page.wait_for_selector("text=Groq")
            page.wait_for_selector("text=Google Gemini")
            page.wait_for_selector("text=OpenRouter")
            assert "Ollama" not in page.content()

            # 5b. Documents & Logs pages load cleanly
            page.goto(f"{base_url}/admin/knowledge")
            page.wait_for_selector("text=Upload PDF")
            page.goto(f"{base_url}/admin/audit")
            page.wait_for_selector("text=Logs")

            # 6. Chat direct policy enforcement
            page.goto(base_url)
            assert page.locator("#web-search-toggle").get_attribute("type") == "checkbox"
            page.locator("#chat-input").fill("What is the employee salary?")
            page.locator("#send-btn").click()
            page.wait_for_selector("text=Please contact the administration for compensation details.")
            browser.close()

        # 7. Restart application and verify SQLite restriction persistence
        proc.terminate()
        proc.wait(timeout=5)
        proc = start_server()
        for _ in range(30):
            try:
                r = httpx.get(f"{base_url}/api/health", timeout=1.5)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.3)

        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=os.environ.get("ZYNTRIC_TEST_CHROMIUM"))
            page = browser.new_page()
            page.goto(base_url)
            page.locator("#chat-input").fill("What is the employee salary?")
            page.locator("#send-btn").click()
            page.wait_for_selector("text=Please contact the administration for compensation details.")
            browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=5)
