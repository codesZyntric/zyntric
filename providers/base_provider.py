import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def sanitize_error_text(text: str) -> str:
    """Strip any potential secret/token strings from provider errors before logging or displaying."""
    if not text:
        return ""
    cleaned = re.sub(r"(gsk_|AIza|sk-or-|Bearer\s+)[A-Za-z0-9_\-\.]{8,}", "[REDACTED_KEY]", text)
    return cleaned[:280]


@dataclass
class ProviderMessage:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class ProviderRequest:
    messages: List[ProviderMessage]
    system_instruction: str
    model: Optional[str] = None
    max_tokens: int = 768
    temperature: float = 0.3
    timeout_seconds: float = 20.0
    task_mode: str = "auto"  # auto | fast | reasoning


@dataclass
class ProviderResponse:
    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0
    ttft_ms: int = 0
    raw_metadata: Dict[str, Any] = field(default_factory=dict)


class ProviderError(Exception):
    def __init__(
        self,
        *,
        provider: str,
        code: str,
        message: str,
        retryable: bool = True,
        retry_after_seconds: Optional[float] = None,
        status_code: Optional[int] = None,
        is_safety_refusal: bool = False,
    ):
        self.provider = provider
        self.code = code
        self.message = sanitize_error_text(message)
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds
        self.status_code = status_code
        self.is_safety_refusal = is_safety_refusal
        super().__init__(f"[{provider}:{code}] {self.message}")


class BaseAIProvider(ABC):
    name: str = "base"
    display_name: str = "Base"

    @abstractmethod
    def is_configured(self) -> bool:
        ...

    @abstractmethod
    def is_free_eligible(self, model: str) -> bool:
        ...

    @abstractmethod
    def resolve_model(self, requested_model: Optional[str], task_mode: str = "auto") -> str:
        ...

    @abstractmethod
    def complete(self, req: ProviderRequest) -> ProviderResponse:
        ...

    @abstractmethod
    def test_connection(self) -> Dict[str, Any]:
        ...
