import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app
from config import TestConfig
from providers.base_provider import (
    BaseAIProvider,
    ProviderError,
    ProviderMessage,
    ProviderRequest,
    ProviderResponse,
)
from providers.gemini_provider import GeminiProvider
from providers.groq_provider import GroqProvider
from providers.openrouter_provider import OpenRouterProvider
from providers.router import ZyntricNexusRouter


class FakeProvider(BaseAIProvider):
    def __init__(self, name: str, *, fail_error: ProviderError | None = None, free_ok: bool = True, reply: str = "OK"):
        self.name = name
        self.display_name = name.title()
        self.fail_error = fail_error
        self.free_ok = free_ok
        self.reply = reply
        self.captured_requests: list[ProviderRequest] = []

    def is_configured(self) -> bool:
        return True

    def is_free_eligible(self, model: str) -> bool:
        return self.free_ok

    def resolve_model(self, requested_model, task_mode="auto"):
        return requested_model or f"{self.name}-free-model"

    def complete(self, req: ProviderRequest) -> ProviderResponse:
        self.captured_requests.append(req)
        if self.fail_error:
            raise self.fail_error
        return ProviderResponse(
            text=self.reply,
            provider=self.name,
            model=self.resolve_model(req.model, req.task_mode),
            prompt_tokens=15,
            completion_tokens=20,
            total_tokens=35,
            latency_ms=42,
        )

    def test_connection(self):
        return {"ok": True, "status": "connected"}


def test_missing_api_keys_do_not_crash_startup():
    app = create_app(TestConfig)
    with app.test_client() as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.get_json()["app"] == "Zyntric"


def test_free_only_mode_blocks_paid_models():
    or_prov = OpenRouterProvider(api_key="test-key", default_model="openai/gpt-4o", free_only=True)
    assert or_prov.is_free_eligible("openrouter/free") is True
    assert or_prov.is_free_eligible("meta-llama/llama-3.2-3b-instruct:free") is True
    assert or_prov.is_free_eligible("openai/gpt-4o") is False

    with pytest.raises(ProviderError) as exc:
        or_prov.complete(
            ProviderRequest(messages=[ProviderMessage(role="user", content="Hi")], system_instruction="Sys")
        )
    assert exc.value.code == "free_policy_blocked"

    gem = GeminiProvider(api_key="test-key", default_model="gemini-2.5-pro", free_only=True)
    assert gem.is_free_eligible("gemini-2.5-flash") is True
    assert gem.is_free_eligible("gemini-2.5-pro") is False

    groq_p = GroqProvider(api_key="test-key", default_model="llama-3.3-70b-versatile", free_only=True)
    assert groq_p.is_free_eligible("llama-3.3-70b-versatile") is True
    assert groq_p.is_free_eligible("paid-custom-model") is False


def test_invalid_or_missing_keys_produce_clear_errors():
    g = GroqProvider(api_key="")
    res = g.test_connection()
    assert res["ok"] is False
    assert res["status"] == "unconfigured"


def test_automatic_fallback_groq_to_gemini_to_openrouter():
    app = create_app(TestConfig)
    with app.app_context():
        groq_fail = FakeProvider(
            "groq",
            fail_error=ProviderError(provider="groq", code="rate_limit", message="429 rate limited", retryable=True),
        )
        gemini_fail = FakeProvider(
            "gemini",
            fail_error=ProviderError(provider="gemini", code="api_error", message="503 outage", retryable=True),
        )
        openrouter_ok = FakeProvider("openrouter", reply="OpenRouter free response")

        nexus = ZyntricNexusRouter(
            providers={"groq": groq_fail, "gemini": gemini_fail, "openrouter": openrouter_ok}
        )
        req = ProviderRequest(
            messages=[ProviderMessage(role="user", content="Explain binary search.")],
            system_instruction="You are Zyntric.",
        )
        resp = nexus.route_completion(req, routing_mode="auto", max_retries_per_provider=0)
        assert resp.provider == "openrouter"
        assert resp.text == "OpenRouter free response"


def test_safety_refusal_never_triggers_provider_failover():
    app = create_app(TestConfig)
    with app.app_context():
        groq_refusal = FakeProvider(
            "groq",
            fail_error=ProviderError(
                provider="groq",
                code="safety_refusal",
                message="Safety refusal",
                retryable=False,
                is_safety_refusal=True,
            ),
        )
        gemini_ok = FakeProvider("gemini", reply="Should not be called")
        nexus = ZyntricNexusRouter(providers={"groq": groq_refusal, "gemini": gemini_ok})
        req = ProviderRequest(
            messages=[ProviderMessage(role="user", content="Test")],
            system_instruction="Sys",
        )
        with pytest.raises(ProviderError) as exc:
            nexus.route_completion(req, routing_mode="auto", max_retries_per_provider=0)
        assert exc.value.is_safety_refusal is True
        assert len(gemini_ok.captured_requests) == 0
