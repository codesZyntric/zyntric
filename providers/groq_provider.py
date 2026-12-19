import time
from typing import Any, Dict, Iterator, Optional
import httpx
from providers.base_provider import (
    BaseAIProvider,
    ProviderError,
    ProviderMessage,
    ProviderRequest,
    ProviderResponse,
    sanitize_error_text,
)

GROQ_FREE_ELIGIBLE_MODELS = {
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "allam-2-7b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
}

GROQ_FALLBACK_ORDER = ["qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]


class GroqProvider(BaseAIProvider):
    name = "groq"
    display_name = "Groq"

    def __init__(
        self,
        *,
        api_key: str,
        default_model: str = "qwen/qwen3.8-27b",
        fast_model: str = "qwen/qwen3.8-27b",
        reasoning_model: str = "openai/gpt-oss-120b",
        free_only: bool = True,
    ):
        self.api_key = (api_key or "").strip()
        self.default_model = default_model or "qwen/qwen3.8-27b"
        self.fast_model = fast_model or "qwen/qwen3.8-27b"
        self.reasoning_model = reasoning_model or "openai/gpt-oss-120b"
        self.free_only = free_only
        self._client = None
        self._http_client: Optional[httpx.Client] = None
        self._resolved_working_model: Optional[str] = None

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def is_free_eligible(self, model: str) -> bool:
        return model in GROQ_FREE_ELIGIBLE_MODELS

    def resolve_model(self, requested_model: Optional[str], task_mode: str = "auto") -> str:
        if requested_model:
            return requested_model
        if task_mode == "reasoning" and self.reasoning_model:
            return self.reasoning_model
        if self._resolved_working_model:
            return self._resolved_working_model
        if task_mode == "fast":
            return self.fast_model
        return self.default_model

    def _get_client(self, timeout: float = 20.0):
        if self._client is not None:
            return self._client
        try:
            from groq import Groq
        except ImportError as exc:
            raise ProviderError(
                provider=self.name,
                code="sdk_missing",
                message="Groq SDK is not installed.",
                retryable=False,
            ) from exc
        self._http_client = httpx.Client(
            timeout=httpx.Timeout(connect=5.0, read=timeout, write=10.0, pool=5.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        self._client = Groq(api_key=self.api_key, timeout=timeout, http_client=self._http_client)
        return self._client

    def _resolve_live_fallback_model(self) -> Optional[str]:
        """Query available models once if configured model returns 404 model_not_found."""
        try:
            client = self._get_client(10.0)
            available = {m.id for m in getattr(client.models.list(), "data", [])}
            for cand in GROQ_FALLBACK_ORDER:
                if cand in available:
                    self._resolved_working_model = cand
                    self.default_model = cand
                    self.fast_model = cand
                    return cand
        except Exception:
            pass
        return None

    def _translate_exc(self, exc: Exception) -> ProviderError:
        status_code = getattr(exc, "status_code", None)
        retry_after = None
        resp_obj = getattr(exc, "response", None)
        if resp_obj is not None and hasattr(resp_obj, "headers"):
            ra = resp_obj.headers.get("Retry-After")
            if ra:
                try:
                    retry_after = float(ra)
                except ValueError:
                    retry_after = None
        retryable = status_code in (408, 429, 500, 502, 503, 504, None)
        code = (
            "auth_error"
            if status_code in (401, 403)
            else ("rate_limit" if status_code == 429 else ("model_not_found" if status_code == 404 else "api_error"))
        )
        return ProviderError(
            provider=self.name,
            code=code,
            message=sanitize_error_text(str(exc)),
            retryable=retryable if status_code not in (401, 403, 404) else False,
            retry_after_seconds=retry_after,
            status_code=status_code,
        )

    def complete(self, req: ProviderRequest) -> ProviderResponse:
        if not self.is_configured():
            raise ProviderError(
                provider=self.name,
                code="unconfigured",
                message="GROQ_API_KEY is not configured.",
                retryable=False,
            )

        model = self.resolve_model(req.model, req.task_mode)
        if self.free_only and not self.is_free_eligible(model):
            raise ProviderError(
                provider=self.name,
                code="free_policy_blocked",
                message=f"Model '{model}' is not verified for free-tier execution.",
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
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
            return ProviderResponse(
                text=text,
                provider=self.name,
                model=model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
                latency_ms=latency_ms,
                ttft_ms=latency_ms,
            )
        except ProviderError:
            raise
        except Exception as exc:
            err = self._translate_exc(exc)
            if err.code == "model_not_found" and not req.model:
                live_model = self._resolve_live_fallback_model()
                if live_model and live_model != model:
                    t_retry = time.perf_counter()
                    client = self._get_client(req.timeout_seconds)
                    resp = client.chat.completions.create(
                        model=live_model,
                        messages=messages,
                        temperature=req.temperature,
                        max_tokens=req.max_tokens,
                    )
                    latency_ms = int((time.perf_counter() - t_retry) * 1000)
                    text = (resp.choices[0].message.content or "").strip()
                    usage = getattr(resp, "usage", None)
                    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                    t_tok = int(getattr(usage, "total_tokens", p_tok + c_tok) or (p_tok + c_tok))
                    return ProviderResponse(
                        text=text,
                        provider=self.name,
                        model=live_model,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                        latency_ms=latency_ms,
                        ttft_ms=latency_ms,
                    )
            raise err from exc

    def complete_stream(self, req: ProviderRequest) -> Iterator[Dict[str, Any]]:
        if not self.is_configured():
            raise ProviderError(
                provider=self.name,
                code="unconfigured",
                message="GROQ_API_KEY is not configured.",
                retryable=False,
            )

        model = self.resolve_model(req.model, req.task_mode)
        if self.free_only and not self.is_free_eligible(model):
            raise ProviderError(
                provider=self.name,
                code="free_policy_blocked",
                message=f"Model '{model}' is not verified for free-tier execution.",
                retryable=False,
            )

        messages = [{"role": "system", "content": req.system_instruction}]
        for m in req.messages:
            messages.append({"role": m.role, "content": m.content})

        started = time.perf_counter()
        ttft_ms = 0
        parts = []
        p_tok = 0
        c_tok = 0

        try:
            client = self._get_client(req.timeout_seconds)
            try:
                stream = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=req.temperature,
                    max_tokens=req.max_tokens,
                    stream=True,
                )
            except Exception as exc:
                err = self._translate_exc(exc)
                if err.code == "model_not_found" and not req.model:
                    live_model = self._resolve_live_fallback_model()
                    if live_model:
                        model = live_model
                        stream = client.chat.completions.create(
                            model=model,
                            messages=messages,
                            temperature=req.temperature,
                            max_tokens=req.max_tokens,
                            stream=True,
                        )
                    else:
                        raise err from exc
                else:
                    raise err from exc

            for chunk in stream:
                delta = ""
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    delta = getattr(choices[0].delta, "content", None) or ""
                if delta:
                    if not ttft_ms:
                        ttft_ms = int((time.perf_counter() - started) * 1000)
                    parts.append(delta)
                    yield {"delta": delta}
                x_groq = getattr(chunk, "x_groq", None)
                usage = getattr(x_groq, "usage", None) if x_groq else getattr(chunk, "usage", None)
                if usage:
                    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)

            latency_ms = int((time.perf_counter() - started) * 1000)
            yield {
                "done": True,
                "response": ProviderResponse(
                    text="".join(parts).strip(),
                    provider=self.name,
                    model=model,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=p_tok + c_tok,
                    latency_ms=latency_ms,
                    ttft_ms=ttft_ms or latency_ms,
                ),
            }
        except ProviderError:
            raise
        except Exception as exc:
            raise self._translate_exc(exc) from exc

    def test_connection(self) -> Dict[str, Any]:
        if not self.is_configured():
            return {"ok": False, "status": "unconfigured", "error": "GROQ_API_KEY is not set."}
        try:
            resp = self.complete(
                ProviderRequest(
                    messages=[ProviderMessage(role="user", content="Reply with OK.")],
                    system_instruction="Be concise.",
                    model=self.default_model,
                    max_tokens=8,
                    temperature=0.0,
                    timeout_seconds=10.0,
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
