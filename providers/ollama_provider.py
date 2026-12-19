import time
from typing import Any, Dict, Optional
import httpx
from providers.base_provider import (
    BaseAIProvider,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
    sanitize_error_text,
)


class OllamaProvider(BaseAIProvider):
    name = "ollama"
    display_name = "Ollama (Local)"

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        enabled: bool = False,
        default_model: str = "llama3.2",
    ):
        self.base_url = (base_url or "http://localhost:11434").rstrip("/")
        self.enabled = enabled
        self.default_model = default_model or "llama3.2"

    def is_configured(self) -> bool:
        return bool(self.enabled and self.base_url)

    def is_free_eligible(self, model: str) -> bool:
        return True  # Local inference incurs no API charge

    def resolve_model(self, requested_model: Optional[str], task_mode: str = "auto") -> str:
        return requested_model or self.default_model

    def complete(self, req: ProviderRequest) -> ProviderResponse:
        if not self.is_configured():
            raise ProviderError(
                provider=self.name,
                code="unconfigured",
                message="Ollama local inference is disabled.",
                retryable=False,
            )

        model = self.resolve_model(req.model, req.task_mode)
        messages = [{"role": "system", "content": req.system_instruction}]
        for m in req.messages:
            messages.append({"role": m.role, "content": m.content})

        started = time.perf_counter()
        try:
            r = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": req.temperature,
                        "num_predict": req.max_tokens,
                    },
                },
                timeout=req.timeout_seconds,
            )
            r.raise_for_status()
            data = r.json()
            latency_ms = int((time.perf_counter() - started) * 1000)
            text = ((data.get("message") or {}).get("content") or "").strip()
            p_tok = int(data.get("prompt_eval_count", 0) or 0)
            c_tok = int(data.get("eval_count", 0) or 0)
            return ProviderResponse(
                text=text,
                provider=self.name,
                model=model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=p_tok + c_tok,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            raise ProviderError(
                provider=self.name,
                code="local_error",
                message=sanitize_error_text(str(exc)),
                retryable=True,
            ) from exc

    def test_connection(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"ok": False, "status": "disabled", "error": "OLLAMA_ENABLED is false."}
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=3.0)
            r.raise_for_status()
            models = [m.get("name") for m in r.json().get("models", [])]
            return {"ok": True, "status": "connected", "models": models}
        except Exception as exc:
            return {"ok": False, "status": "error", "error": sanitize_error_text(str(exc))}
