import time
from typing import Any, Dict, Iterator, Optional
from providers.base_provider import (
    BaseAIProvider,
    ProviderError,
    ProviderMessage,
    ProviderRequest,
    ProviderResponse,
    sanitize_error_text,
)

GEMINI_FREE_ELIGIBLE_MODELS = {
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
}

GEMINI_FALLBACK_ORDER = ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]


class GeminiProvider(BaseAIProvider):
    name = "gemini"
    display_name = "Google Gemini"

    def __init__(
        self,
        *,
        api_key: str,
        default_model: str = "gemini-3.5-flash",
        free_only: bool = True,
    ):
        self.api_key = (api_key or "").strip()
        self.default_model = default_model or "gemini-3.5-flash"
        self.free_only = free_only
        self._client = None
        self._resolved_working_model: Optional[str] = None

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def is_free_eligible(self, model: str) -> bool:
        clean = model.replace("models/", "")
        return clean in GEMINI_FREE_ELIGIBLE_MODELS or "flash" in clean.lower()

    def resolve_model(self, requested_model: Optional[str], task_mode: str = "auto") -> str:
        if requested_model:
            return requested_model
        if self._resolved_working_model:
            return self._resolved_working_model
        return self.default_model

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            from google import genai
        except ImportError as exc:
            raise ProviderError(
                provider=self.name,
                code="sdk_missing",
                message="google-genai SDK is not installed.",
                retryable=False,
            ) from exc
        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _build_config(self, req: ProviderRequest, model: str):
        from google.genai import types

        kwargs: Dict[str, Any] = {
            "system_instruction": req.system_instruction,
            "temperature": req.temperature,
            "max_output_tokens": req.max_tokens,
        }
        # Disable hidden thinking tokens for fast/ordinary questions on Gemini 3.5+ Flash
        if req.task_mode in ("auto", "fast") and "lite" not in model.lower():
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kwargs)

    def _build_contents(self, req: ProviderRequest):
        from google.genai import types

        contents = []
        for m in req.messages:
            role = "model" if m.role == "assistant" else "user"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m.content)]))
        return contents

    def _resolve_live_fallback_model(self) -> Optional[str]:
        try:
            client = self._get_client()
            avail = {(getattr(m, "name", "") or "").replace("models/", "") for m in client.models.list()}
            for cand in GEMINI_FALLBACK_ORDER:
                if cand in avail:
                    self._resolved_working_model = cand
                    self.default_model = cand
                    return cand
        except Exception:
            pass
        return None

    def complete(self, req: ProviderRequest) -> ProviderResponse:
        if not self.is_configured():
            raise ProviderError(
                provider=self.name,
                code="unconfigured",
                message="GEMINI_API_KEY is not configured.",
                retryable=False,
            )

        model = self.resolve_model(req.model, req.task_mode)
        if self.free_only and not self.is_free_eligible(model):
            raise ProviderError(
                provider=self.name,
                code="free_policy_blocked",
                message=f"Model '{model}' is not permitted under free-only policy.",
                retryable=False,
            )

        started = time.perf_counter()
        try:
            client = self._get_client()
            contents = self._build_contents(req)
            config = self._build_config(req, model)
            try:
                resp = client.models.generate_content(model=model, contents=contents, config=config)
            except Exception as exc:
                msg = str(exc).lower()
                if ("404" in msg or "not_found" in msg or "no longer available" in msg) and not req.model:
                    live_m = self._resolve_live_fallback_model()
                    if live_m and live_m != model:
                        model = live_m
                        config = self._build_config(req, model)
                        started = time.perf_counter()
                        resp = client.models.generate_content(model=model, contents=contents, config=config)
                    else:
                        raise
                else:
                    raise

            latency_ms = int((time.perf_counter() - started) * 1000)
            text = (getattr(resp, "text", None) or "").strip()
            if not text:
                candidates = getattr(resp, "candidates", None) or []
                if candidates and getattr(candidates[0], "finish_reason", None) == "SAFETY":
                    raise ProviderError(
                        provider=self.name,
                        code="safety_refusal",
                        message="Provider declined the request due to safety policy.",
                        retryable=False,
                        is_safety_refusal=True,
                    )

            usage = getattr(resp, "usage_metadata", None)
            p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            t_tok = int(getattr(usage, "total_token_count", p_tok + c_tok) or (p_tok + c_tok))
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
            msg = str(exc)
            lower = msg.lower()
            is_auth = "api_key" in lower or "permission_denied" in lower or "401" in lower or "403" in lower
            is_rate = "429" in lower or "quota" in lower or "resource_exhausted" in lower
            raise ProviderError(
                provider=self.name,
                code="auth_error" if is_auth else ("rate_limit" if is_rate else "api_error"),
                message=sanitize_error_text(msg),
                retryable=not is_auth,
            ) from exc

    def complete_stream(self, req: ProviderRequest) -> Iterator[Dict[str, Any]]:
        if not self.is_configured():
            raise ProviderError(
                provider=self.name,
                code="unconfigured",
                message="GEMINI_API_KEY is not configured.",
                retryable=False,
            )

        model = self.resolve_model(req.model, req.task_mode)
        if self.free_only and not self.is_free_eligible(model):
            raise ProviderError(
                provider=self.name,
                code="free_policy_blocked",
                message=f"Model '{model}' is not permitted under free-only policy.",
                retryable=False,
            )

        started = time.perf_counter()
        ttft_ms = 0
        parts = []
        p_tok = 0
        c_tok = 0
        try:
            client = self._get_client()
            contents = self._build_contents(req)
            config = self._build_config(req, model)
            try:
                stream = client.models.generate_content_stream(model=model, contents=contents, config=config)
            except Exception as exc:
                msg = str(exc).lower()
                if ("404" in msg or "not_found" in msg or "no longer available" in msg) and not req.model:
                    live_m = self._resolve_live_fallback_model()
                    if live_m:
                        model = live_m
                        config = self._build_config(req, model)
                        stream = client.models.generate_content_stream(model=model, contents=contents, config=config)
                    else:
                        raise
                else:
                    raise

            for chunk in stream:
                txt = getattr(chunk, "text", None) or ""
                if txt:
                    if not ttft_ms:
                        ttft_ms = int((time.perf_counter() - started) * 1000)
                    parts.append(txt)
                    yield {"delta": txt}
                usage = getattr(chunk, "usage_metadata", None)
                if usage:
                    p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                    c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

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
            msg = str(exc)
            lower = msg.lower()
            is_auth = "api_key" in lower or "permission_denied" in lower or "401" in lower or "403" in lower
            raise ProviderError(
                provider=self.name,
                code="auth_error" if is_auth else "api_error",
                message=sanitize_error_text(msg),
                retryable=not is_auth,
            ) from exc

    def test_connection(self) -> Dict[str, Any]:
        if not self.is_configured():
            return {"ok": False, "status": "unconfigured", "error": "GEMINI_API_KEY is not set."}
        try:
            resp = self.complete(
                ProviderRequest(
                    messages=[ProviderMessage(role="user", content="Reply with OK.")],
                    system_instruction="Be concise.",
                    model=self.default_model,
                    max_tokens=16,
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
