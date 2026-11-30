from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from llm_server.progress import CancelToken, ProgressCallback


@dataclass
class EngineResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = "stop"
    extra: dict = field(default_factory=dict)


def _default_build_prompt(
    messages: list[dict[str, str]], enable_thinking: bool
) -> str:
    parts: list[str] = []
    for msg in messages:
        content = msg.get("content", "").replace("\r\n", "\n")
        parts.append(f"{msg['role']}\n{content}\n")
    parts.append("assistant\n")
    return "".join(parts)


class BaseEngine(ABC):
    @abstractmethod
    def load_model(
        self,
        report: ProgressCallback | None = None,
        cancel: CancelToken | None = None,
    ) -> None:
        """加载权重。实现方应在可控环节调用 ``report`` 与 ``cancel``。"""
        ...

    def build_prompt(
        self, messages: list[dict[str, str]], enable_thinking: bool
    ) -> str:
        return _default_build_prompt(messages, enable_thinking)

    def count_prompt_tokens(self, messages: list[dict[str, str]], enable_thinking: bool) -> int:
        tokenizer = getattr(self, '_tokenizer', None)
        if tokenizer is None:
            raise RuntimeError('Tokenizer unavailable')
        prompt = self.build_prompt(messages, enable_thinking)
        return len(tokenizer.encode(prompt, add_special_tokens=False))

    @property
    def is_ready(self) -> bool:
        return bool(self.model_name)

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> EngineResult:
        ...

    @abstractmethod
    def unload(self) -> None:
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    @property
    @abstractmethod
    def provider(self) -> str:
        ...

    @property
    def info(self) -> dict:
        return {
            "provider": self.provider,
            "model_name": self.model_name,
            "model_path": getattr(self, "_model_path", self.model_name),
        }


class NoopEngine(BaseEngine):
    def load_model(
        self,
        report: ProgressCallback | None = None,
        cancel: CancelToken | None = None,
    ) -> None:
        pass

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> EngineResult:
        raise RuntimeError("No model loaded. Use /model/reload to load a model.")

    def unload(self) -> None:
        pass

    @property
    def model_name(self) -> str:
        return ""

    @property
    def provider(self) -> str:
        return "none"

    @property
    def info(self) -> dict:
        return {
            **super().info,
            "engine": "none",
            "device": "N/A",
        }
