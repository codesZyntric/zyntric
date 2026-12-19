import hashlib
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple
from flask import current_app
from database.models import ProviderConfig
from providers.base_provider import (
    BaseAIProvider,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
)
from providers.gemini_provider import GeminiProvider
from providers.groq_provider import GroqProvider
from providers.health_manager import ProviderHealthManager
from providers.ollama_provider import OllamaProvider
from providers.openrouter_provider import OpenRouterProvider


# Persistent worker-level provider instances (preserves HTTP keep-alive connection pools)
_PROVIDER_POOL_LOCK = threading.RLock()
_PROVIDER_POOL: Dict[Tuple[str, str, str, bool], BaseAIProvider] = {}
_PROVIDER_CFG_CACHE: Dict[str, Any] = {"ts": 0.0, "configs": {}}

DEPRECATED_MODEL_UPGRADES = {
    "llama-3.3-70b-versatile": "qwen/qwen3.8-27b",
    "llama-3.1-8b-instant": "qwen/qwen3.8-27b",
    "gemini-2.5-flash": "gemini-3.5-flash",
}


def invalidate_provider_cache() -> None:
    with _PROVIDER_POOL_LOCK:
        _PROVIDER_CFG_CACHE["ts"] = 0.0
        _PROVIDER_CFG_CACHE["configs"] = {}
        _PROVIDER_POOL.clear()


def _key_digest(val: str) -> str:
    return hashlib.sha256((val or "").encode("utf-8")).hexdigest()[:12]


class ZyntricNexusRouter:
    """
    Zyntric Nexus — High-speed multi-provider AI router with persistent HTTP clients,
    cached provider state, and automatic failover (Groq -> Gemini -> OpenRouter).
    """

    def __init__(self, providers: Optional[Dict[str, BaseAIProvider]] = None):
        self.health = ProviderHealthManager()
        self._custom_providers = providers

    def _get_cached_db_configs(self) -> Dict[str, Dict[str, Any]]:
        now = time.monotonic()
        with _PROVIDER_POOL_LOCK:
            if _PROVIDER_CFG_CACHE["configs"] and (now - _PROVIDER_CFG_CACHE["ts"]) < 30.0:
                return _PROVIDER_CFG_CACHE["configs"]

        rows = ProviderConfig.query.order_by(ProviderConfig.priority.asc()).all()
        snapshot = {
            r.name: {
                "enabled": r.enabled,
                "priority": r.priority,
                "model_name": r.model_name,
            }
            for r in rows
        }
        with _PROVIDER_POOL_LOCK:
            _PROVIDER_CFG_CACHE["ts"] = now
            _PROVIDER_CFG_CACHE["configs"] = snapshot
        return snapshot

    def build_providers(self) -> Dict[str, BaseAIProvider]:
        if self._custom_providers is not None:
            return self._custom_providers

        cfg = current_app.config
        free_only = bool(cfg.get("FREE_ONLY_MODE", True))
        db_configs = self._get_cached_db_configs()

        def pick_model(name: str, fallback: str) -> str:
            raw = (db_configs.get(name, {}).get("model_name") or fallback).strip()
            return DEPRECATED_MODEL_UPGRADES.get(raw, raw)

        groq_key = cfg.get("GROQ_API_KEY", "")
        gemini_key = cfg.get("GEMINI_API_KEY", "")
        or_key = cfg.get("OPENROUTER_API_KEY", "")

        groq_model = pick_model("groq", cfg.get("GROQ_MODEL", "qwen/qwen3.8-27b"))
        gemini_model = pick_model("gemini", cfg.get("GEMINI_MODEL", "gemini-3.5-flash"))
        or_model = pick_model("openrouter", cfg.get("OPENROUTER_MODEL", "openrouter/free"))
        ollama_model = cfg.get("OLLAMA_MODEL", "llama3.2")
        ollama_enabled = bool(cfg.get("OLLAMA_ENABLED", False))

        with _PROVIDER_POOL_LOCK:
            gk = ("groq", _key_digest(groq_key), groq_model, free_only)
            if gk not in _PROVIDER_POOL:
                _PROVIDER_POOL[gk] = GroqProvider(
                    api_key=groq_key,
                    default_model=groq_model,
                    fast_model=DEPRECATED_MODEL_UPGRADES.get(cfg.get("GROQ_FAST_MODEL", "qwen/qwen3.8-27b"), cfg.get("GROQ_FAST_MODEL", "qwen/qwen3.8-27b")),
                    reasoning_model=cfg.get("GROQ_REASONING_MODEL", "openai/gpt-oss-120b"),
                    free_only=free_only,
                )

            gmk = ("gemini", _key_digest(gemini_key), gemini_model, free_only)
            if gmk not in _PROVIDER_POOL:
                _PROVIDER_POOL[gmk] = GeminiProvider(
                    api_key=gemini_key,
                    default_model=gemini_model,
                    free_only=free_only,
                )

            ork = ("openrouter", _key_digest(or_key), or_model, free_only)
            if ork not in _PROVIDER_POOL:
                _PROVIDER_POOL[ork] = OpenRouterProvider(
                    api_key=or_key,
                    default_model=or_model,
                    free_only=free_only,
                )

            olk = ("ollama", cfg.get("OLLAMA_BASE_URL", ""), ollama_model, ollama_enabled)
            if olk not in _PROVIDER_POOL:
                _PROVIDER_POOL[olk] = OllamaProvider(
                    base_url=cfg.get("OLLAMA_BASE_URL", "http://localhost:11434"),
                    enabled=ollama_enabled,
                    default_model=ollama_model,
                )

            return {
                "groq": _PROVIDER_POOL[gk],
                "gemini": _PROVIDER_POOL[gmk],
                "openrouter": _PROVIDER_POOL[ork],
                "ollama": _PROVIDER_POOL[olk],
            }

    def select_candidate_order(self, routing_mode: str = "auto") -> List[str]:
        mode = (routing_mode or "auto").strip().lower()
        if mode in ("groq", "gemini", "openrouter"):
            return [mode]
        if mode == "local":
            return ["ollama"]

        db_configs = self._get_cached_db_configs()
        if db_configs:
            return [
                name
                for name, meta in sorted(db_configs.items(), key=lambda x: x[1]["priority"])
                if meta.get("enabled", True) and name != "ollama"
            ]
        return list(current_app.config.get("PROVIDER_PRIORITY", ["groq", "gemini", "openrouter"]))

    def route_completion(
        self,
        req: ProviderRequest,
        *,
        routing_mode: str = "auto",
        max_retries_per_provider: int = 1,
        task_mode: Optional[str] = None,
    ) -> ProviderResponse:
        """Returns ProviderResponse (legacy signature preserved for all callers/tests)."""
        resp, _ = self.route_completion_with_stats(
            req,
            routing_mode=routing_mode,
            max_retries_per_provider=max_retries_per_provider,
            task_mode=task_mode,
        )
        return resp

    def route_completion_with_stats(
        self,
        req: ProviderRequest,
        *,
        routing_mode: str = "auto",
        max_retries_per_provider: int = 1,
        task_mode: Optional[str] = None,
    ) -> Tuple[ProviderResponse, int]:
        providers = self.build_providers()
        candidates = self.select_candidate_order(routing_mode)
        db_configs = {} if self._custom_providers is not None else self._get_cached_db_configs()

        if task_mode:
            req.task_mode = task_mode
        if routing_mode == "fast":
            req.task_mode = "fast"
        elif routing_mode == "reasoning":
            req.task_mode = "reasoning"

        errors: List[str] = []
        free_only = bool(current_app.config.get("FREE_ONLY_MODE", True))
        external_calls = 0

        for name in candidates:
            provider = providers.get(name)
            if not provider or not provider.is_configured():
                continue

            if name in db_configs and not db_configs[name].get("enabled", True):
                continue

            if self.health.is_in_cooldown(name) and len(candidates) > 1:
                errors.append(f"{name}: cooling down")
                continue

            model = provider.resolve_model(req.model, req.task_mode)
            if free_only and not provider.is_free_eligible(model):
                errors.append(f"{name}: blocked by free-only policy")
                continue

            for attempt in range(max_retries_per_provider + 1):
                external_calls += 1
                try:
                    resp = provider.complete(req)
                    self.health.record_success(
                        name,
                        latency_ms=resp.latency_ms,
                        tokens=resp.total_tokens,
                        resolved_model=resp.model,
                    )
                    return resp, external_calls
                except ProviderError as err:
                    if err.is_safety_refusal:
                        raise err

                    errors.append(f"{name}: {err.message}")
                    if err.retryable and attempt < max_retries_per_provider:
                        wait_s = min(1.5, err.retry_after_seconds or (0.3 * (2**attempt)))
                        time.sleep(wait_s)
                        continue

                    cooldown = err.retry_after_seconds or (30.0 if err.code == "rate_limit" else 15.0)
                    self.health.record_failure(
                        name,
                        error_message=err.message,
                        cooldown_seconds=cooldown if err.retryable else 60.0,
                        status="auth_error" if err.code == "auth_error" else "degraded",
                    )
                    break

        if not errors:
            raise ProviderError(
                provider="nexus",
                code="no_providers_configured",
                message=(
                    "No AI provider is currently configured. Add GROQ_API_KEY, GEMINI_API_KEY, "
                    "or OPENROUTER_API_KEY in .env to generate live AI responses."
                ),
                retryable=False,
            )

        raise ProviderError(
            provider="nexus",
            code="all_providers_failed",
            message=f"All eligible AI providers failed or are cooling down ({'; '.join(errors)}).",
            retryable=True,
        )

    def route_stream(
        self,
        req: ProviderRequest,
        *,
        routing_mode: str = "auto",
        task_mode: Optional[str] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream from the primary eligible provider, automatically failing over before first token."""
        if task_mode:
            req.task_mode = task_mode
        if routing_mode == "fast":
            req.task_mode = "fast"
        elif routing_mode == "reasoning":
            req.task_mode = "reasoning"

        providers = self.build_providers()
        candidates = self.select_candidate_order(routing_mode)
        db_configs = {} if self._custom_providers is not None else self._get_cached_db_configs()
        free_only = bool(current_app.config.get("FREE_ONLY_MODE", True))

        errors: List[str] = []
        external_calls = 0

        for name in candidates:
            provider = providers.get(name)
            if not provider or not provider.is_configured():
                continue
            if name in db_configs and not db_configs[name].get("enabled", True):
                continue
            if self.health.is_in_cooldown(name) and len(candidates) > 1:
                errors.append(f"{name}: cooling down")
                continue

            model = provider.resolve_model(req.model, req.task_mode)
            if free_only and not provider.is_free_eligible(model):
                continue

            stream_fn = getattr(provider, "complete_stream", None)
            external_calls += 1
            try:
                if stream_fn:
                    for ev in stream_fn(req):
                        if ev.get("done"):
                            resp: ProviderResponse = ev["response"]
                            self.health.record_success(
                                name,
                                latency_ms=resp.latency_ms,
                                tokens=resp.total_tokens,
                                resolved_model=resp.model,
                            )
                            ev["external_calls"] = external_calls
                        yield ev
                    return
                else:
                    resp = provider.complete(req)
                    self.health.record_success(
                        name,
                        latency_ms=resp.latency_ms,
                        tokens=resp.total_tokens,
                        resolved_model=resp.model,
                    )
                    yield {"delta": resp.text}
                    yield {"done": True, "response": resp, "external_calls": external_calls}
                    return
            except ProviderError as err:
                if err.is_safety_refusal:
                    raise err
                errors.append(f"{name}: {err.message}")
                self.health.record_failure(
                    name,
                    error_message=err.message,
                    cooldown_seconds=err.retry_after_seconds or 15.0,
                    status="auth_error" if err.code == "auth_error" else "degraded",
                )
                continue

        if not errors:
            raise ProviderError(
                provider="nexus",
                code="no_providers_configured",
                message="No AI provider is configured.",
                retryable=False,
            )
        raise ProviderError(
            provider="nexus",
            code="all_providers_failed",
            message=f"All eligible AI providers failed ({'; '.join(errors)}).",
            retryable=True,
        )
