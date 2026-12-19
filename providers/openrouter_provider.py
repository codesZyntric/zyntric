import time
from typing import Any, Dict, Iterator, Optional, Set
import httpx
from providers.base_provider import (
    BaseAIProvider,
    ProviderError,
    ProviderMessage,
    ProviderRequest,
    ProviderResponse,
    sanitize_error_text,
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterProvider(BaseAIProvider):
    name = "openrouter"
    display_name = "OpenRouter"

    def __init__(
        self,
        *,
        api_key: str,
        default_model: str = "openrouter/free",
        free_only: bool = True,
    ):
        self.api_key = (api_key or "").strip()
        self.default_model = default_model or "openrouter/free"
        self.free_only = free_only
        self._verified_free_models: Set[str] = {"openrouter/free"}
        self._client = None
        self._http_client: Optional[httpx.Client] = None

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def is_free_eligible(self, model: str) -> bool:
        if not model:
            return False
        if model == "openrouter/free" or model.endswith(":free"):
            return True
        return model in self._verified_free_models

    def resolve_model(self, requested_model: Optional[str], task_mode: str = "auto") -> str:
        return requested_model or self.default_model

    def _get_client(self, timeout: float = 20.0):
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderError(
                provider=self.name,
                code="sdk_missing",
                message="openai SDK is not installed for OpenRouter.",
                retryable=False,
            ) from exc
        self._http_client = httpx.Client(
            timeout=httpx.Timeout(connect=5.0, read=timeout, write=10.0, pool=5.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=OPENROUTER_BASE_URL,
            timeout=timeout,
            http_client=self._http_client,
            default_headers={
                "HTTP-Referer": "https://zyntric.local",
                "X-Title": "Zyntric",
            },
        )
        return self._client

    def complete(self, req: ProviderRequest) -> ProviderResponse:
        if not self.is_configured():
            raise ProviderError(
                provider=self.name,
                code="unconfigured",
                message="OPENROUTER_API_KEY is not configured.",
                retryable=False,
            )

        model = self.resolve_model(req.model, req.task_mode)
        if self.free_only and not self.is_free_eligible(model):
            raise ProviderError(
                provider=self.name,
                code="free_policy_blocked",
                message=f"Model '{model}' is blocked under FREE_ONLY_MODE (must be 'openrouter/free' or ':free').",
                retryable=False,
            )

        messages = [{"role": "system", "content": req.system_instruction}]
        for m in req.messages:
            messages.append({"role": m.role, "content": m.content})

        started = time.perf_counter()
        try:
            client = self._get_client(req.timeout_seconds)
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            )
            latency_ms = int((time.perf_counter() - started) * 1000)
            text = (resp.choices[0].message.content or "").strip()
            actual_model = getattr(resp, "model", None) or model
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
            return ProviderResponse(
                text=text,
                provider=self.name,
                model=actual_model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                latency_ms=latency_ms,
                ttft_ms=latency_ms,
            )
        except ProviderError:
            raise
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            retryable = status_code in (408, 429, 500, 502, 503, 504, None)
            code = "auth_error" if status_code in (401, 403) else ("rate_limit" if status_code == 429 else "api_error")
            raise ProviderError(
                provider=self.name,
                code=code,
                message=sanitize_error_text(str(exc)),
                retryable=retryable if status_code not in (401, 403) else False,
                status_code=status_code,
            ) from exc

    def complete_stream(self, req: ProviderRequest) -> Iterator[Dict[str, Any]]:
        if not self.is_configured():
            raise ProviderError(
                provider=self.name,
                code="unconfigured",
                message="OPENROUTER_API_KEY is not configured.",
                retryable=False,
            )

        model = self.resolve_model(req.model, req.task_mode)
        if self.free_only and not self.is_free_eligible(model):
            raise ProviderError(
                provider=self.name,
                code="free_policy_blocked",
                message=f"Model '{model}' is blocked under FREE_ONLY_MODE.",
                retryable=False,
            )

        messages = [{"role": "system", "content": req.system_instruction}]
        for m in req.messages:
            messages.append({"role": m.role, "content": m.content})

        started = time.perf_counter()
        ttft_ms = 0
        parts = []
        actual_model = model
        try:
            client = self._get_client(req.timeout_seconds)
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                stream=True,
            )
            for chunk in stream:
                if getattr(chunk, "model", None):
                    actual_model = chunk.model
                choices = getattr(chunk, "choices", None) or []
                delta = ""
                if choices:
                    delta = getattr(choices[0].delta, "content", None) or ""
                if delta:
                    if not ttft_ms:
                        ttft_ms = int((time.perf_counter() - started) * 1000)
                    parts.append(delta)
                    yield {"delta": delta}
            latency_ms = int((time.perf_counter() - started) * 1000)
            yield {
                "done": True,
                "response": ProviderResponse(
                    text="".join(parts).strip(),
                    provider=self.name,
                    model=actual_model,
                    latency_ms=latency_ms,
                    ttft_ms=ttft_ms or latency_ms,
                ),
            }
        except ProviderError:
            raise
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            raise ProviderError(
                provider=self.name,
                code="api_error",
                message=sanitize_error_text(str(exc)),
                retryable=status_code not in (401, 403),
                status_code=status_code,
            ) from exc

    def test_connection(self) -> Dict[str, Any]:
        if not self.is_configured():
            return {"ok": False, "status": "unconfigured", "error": "OPENROUTER_API_KEY is not set."}
        try:
            resp = self.complete(
                ProviderRequest(
                    messages=[ProviderMessage(role="user", content="Reply with OK.")],
                    system_instruction="Be concise.",
                    model=self.default_model,
                    max_tokens=16,
                    temperature=0.0,
                    timeout_seconds=12.0,
                )
            )
            return {
                "ok": True,
                "status": "connected",
                "active_model": resp.model,
                "latency_ms": resp.latency_ms,
            }
        except ProviderError as exc:
            return {"ok": False, "status": exc.code, "error": exc.message}
        except Exception as exc:
            return {"ok": False, "status": "error", "error": sanitize_error_text(str(exc))}
