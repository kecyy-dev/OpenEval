"""调用 llm_server 的 HTTP 客户端。

只依赖 httpx，**不 import 任何 llm_server 代码** —— ``apps/*`` 之间禁止互相
import（见 docs/conventions.md），服务边界就是 HTTP。

关键约束：llm_server 的 ``/v1/chat/completions`` 会硬校验请求里的 ``model``
等于当前已加载的模型名，否则返回 400。所以这里把状态码翻译成语义化异常，
让 runner 能在**任务开始前**就因模型不匹配而失败，而不是逐样本试错。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from common.registry import SERVICES

logger = logging.getLogger("evaluator.inference")

DEFAULT_BASE_URL = SERVICES["llm"].base_url


class InferenceError(RuntimeError):
    """推理调用失败。"""


class LlmServerUnreachableError(InferenceError):
    def __init__(self, base_url: str, detail: str) -> None:
        super().__init__(f"连不上 llm_server（{base_url}）：{detail}")
        self.base_url = base_url


class NoModelLoadedError(InferenceError):
    def __init__(self) -> None:
        super().__init__("llm_server 未加载模型。请先在模型页加载模型，再运行评测任务。")


class ModelMismatchError(InferenceError):
    def __init__(self, requested: str, loaded: str) -> None:
        super().__init__(
            f"任务指定的模型是 {requested!r}，但 llm_server 当前加载的是 {loaded!r}。"
            "请重新加载对应模型，或用该模型新建任务。"
        )
        self.requested = requested
        self.loaded = loaded


class InferenceQueueFullError(InferenceError):
    def __init__(self) -> None:
        super().__init__("llm_server 推理队列已满，请稍后重试。")


class InferenceTimeoutError(InferenceError):
    def __init__(self, seconds: float) -> None:
        super().__init__(
            f"推理超时（>{seconds:.0f} 秒）。可调大 inference_timeout 或换更小的模型。"
        )
        self.seconds = seconds


@dataclass(frozen=True)
class Completion:
    """一次补全的结果。"""

    text: str
    model: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    reasoning: str = ""


def _detail_of(response: httpx.Response) -> str:
    """从错误响应里取出可读的 detail。

    FastAPI 的错误体是 ``{"detail": ...}``，但网关/反代可能返回纯文本，
    故两种都试。
    """
    try:
        payload: Any = response.json()
    except ValueError:
        return (response.text or "").strip()[:500]
    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
        return detail if isinstance(detail, str) else str(detail)
    return str(payload)[:500]


class LlmClient:
    """llm_server 的轻量客户端。

    构造时可注入 ``client``，测试用``httpx.MockTransport`` 替身，避免依赖真模型。
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 600.0,
        *,
        client: httpx.AsyncClient | None = None,
        api_mode: str = "openeval",
        api_key: str = "",
        model_id: str = "",
    ) -> None:
        if api_mode not in {"openeval", "openai", "openai_chat"}:
            raise ValueError("api_mode 必须为 openeval、openai 或 openai_chat")
        if api_mode == "openai_chat" and not model_id.strip():
            raise ValueError("openai_chat 必须显式配置 llm_model_id")
        url = httpx.URL(base_url)
        if (
            url.scheme not in {"http", "https"} or not url.host
            or url.username or url.password or url.query or url.fragment
        ):
            raise ValueError("模型服务地址必须为 HTTP(S) URL")
        self.base_url = base_url.rstrip("/")
        self.api_mode = api_mode
        self.model_id = model_id.strip()
        self._api_key = api_key
        self.timeout = timeout
        self._client = client
        self._owns_client = client is None

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None

    async def __aenter__(self) -> LlmClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def _get(self, path: str) -> httpx.Response:
        client = self._ensure_client()
        try:
            return await client.get(f"{self.base_url}{path}", headers=self._headers())
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(self.timeout) from exc
        except httpx.HTTPError as exc:
            raise LlmServerUnreachableError(self.base_url, str(exc)) from exc

    async def loaded_model(self) -> str | None:
        """当前已加载的模型名；服务不可达或未加载时返回 ``None``。

        ``/health`` 在未加载模型时仍返回 200，故不能靠状态码判断。
        """
        response = await self._get("/health")
        if response.status_code >= 400:
            logger.warning("/health 返回 %s", response.status_code)
            return None
        try:
            payload = response.json()
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        name = payload.get("model_name") or payload.get("model")
        return str(name) if name else None

    async def ensure_model(self, model_id: str) -> str:
        """确认 ``model_id`` 正是llm_server 当前加载的模型，否则抛异常。

        在任务开始前调用一次：不匹配就整体失败，好过让几百个样本各自报一次错。
        """
        if self.api_mode == "openai_chat":
            if model_id != self.model_id:
                raise ModelMismatchError(model_id, self.model_id)
            return model_id  # 仅配置声明；后端无模型列表，不能证明实际加载的权重。
        if self.api_mode == "openai":
            path = "/models" if self.base_url.endswith("/v1") else "/v1/models"
            response = await self._get(path)
            if response.is_error:
                raise _translate_error(response, self.base_url)
            try:
                ids = [row["id"] for row in response.json()["data"]]
            except (ValueError, TypeError, KeyError) as exc:
                raise InferenceError("远程服务 /models 响应无效") from exc
            if model_id not in ids:
                raise InferenceError(f"远程服务未提供模型 {model_id!r}")
            return model_id
        loaded = await self.loaded_model()
        if loaded is None:
            raise NoModelLoadedError()
        if loaded != model_id:
            raise ModelMismatchError(model_id, loaded)
        return loaded

    async def complete(
        self,
        *,
        model: str,
        messages: Sequence[dict[str, str]],
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool = True,
        generation_config: dict[str, Any] | None = None,
    ) -> Completion:
        """发起一次非流式补全。"""
        if not messages:
            raise ValueError("messages 不能为空")
        if self.api_mode == "openai_chat":
            await self.ensure_model(model)

        body: dict[str, Any] = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "stream": False,
        }
        if self.api_mode == "openeval":
            body["enable_thinking"] = enable_thinking
        # None 表示"用llm_server 的默认值"，不下发该字段
        if temperature is not None:
            body["temperature"] = temperature
        if top_p is not None:
            body["top_p"] = top_p
        if max_tokens is not None:
            body["max_tokens"] = max_tokens

        if generation_config:
            from .execution_config import generation_config as validate_generation
            options = validate_generation(generation_config, self.api_mode)
            if options.get("top_k") is not None:
                body["top_k"] = options["top_k"]
            if options.get("reasoning_effort") is not None:
                body["reasoning_effort"] = options["reasoning_effort"]
            if "thinking" in options:
                if self.api_mode == "openeval":
                    body["enable_thinking"] = options["thinking"]
                else:
                    body["chat_template_kwargs"] = {"enable_thinking": options["thinking"]}
        response = await self._post(body)
        completion = _parse_completion(response, model, self.base_url)
        if self.api_mode == "openai_chat" and completion.model != self.model_id:
            raise ModelMismatchError(self.model_id, completion.model)
        return completion

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        client = self._ensure_client()
        try:
            prefix = self.base_url if self.base_url.endswith("/v1") else f"{self.base_url}/v1"
            return await client.post(
                f"{prefix}/chat/completions", json=body, headers=self._headers()
            )
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(self.timeout) from exc
        except httpx.HTTPError as exc:
            raise LlmServerUnreachableError(self.base_url, str(exc)) from exc

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    async def wait_ready(self) -> bool:
        """探测服务是否可达且已加载模型。失败返回 ``False``，不抛异常。"""
        try:
            if self.api_mode == "openai":
                path = "/models" if self.base_url.endswith("/v1") else "/v1/models"
                response = await self._get(path)
                return response.is_success
            return await self.loaded_model() is not None
        except InferenceError:
            return False


def _parse_completion(response: httpx.Response, model: str, base_url: str) -> Completion:
    if response.status_code >= 400:
        raise _translate_error(response, base_url)

    try:
        payload = response.json()
    except ValueError as exc:
        raise InferenceError(f"llm_server 返回的不是 JSON：{response.text[:200]}") from exc

    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise InferenceError("llm_server 响应里没有 choices")
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        raise InferenceError("llm_server 响应 message 格式无效")
    text = message.get("content")
    if not isinstance(text, str):
        raise InferenceError("llm_server 响应里choices[0].message.content 不是字符串")

    usage = payload.get("usage") or {}
    if not isinstance(usage, dict):
        raise InferenceError("llm_server 响应 usage 格式无效")
    try:
        tokens = [int(usage.get(key) or 0) for key in (
            "prompt_tokens", "completion_tokens", "total_tokens"
        )]
    except (ValueError, TypeError, OverflowError) as exc:
        raise InferenceError("llm_server 响应 token 用量无效") from exc
    return Completion(
        text=text,
        model=str(payload.get("model") or model),
        finish_reason=str(choices[0].get("finish_reason") or ""),
        prompt_tokens=tokens[0],
        completion_tokens=tokens[1],
        total_tokens=tokens[2],
        reasoning=str(message.get("reasoning_content") or message.get("reasoning") or ""),
    )


#: llm_server 的模型不匹配报错形如
#: ``Requested model 'a' does not match loaded model 'b'.``，反解出两个名字，
#: 报告里就能说清"该加载哪个"。
_MISMATCH_RE = re.compile(
    r"Requested model '([^']*)' does not match loaded model '([^']*)'"
)


def _translate_error(response: httpx.Response, base_url: str) -> InferenceError:
    """把 HTTP 错误翻译成语义化异常。"""
    detail = _detail_of(response)
    status = response.status_code

    if status == 400 and "no model loaded" in detail.lower():
        return NoModelLoadedError()
    if status == 400 and "does not match loaded model" in detail.lower():
        matched = _MISMATCH_RE.search(detail)
        if matched:
            return ModelMismatchError(matched.group(1), matched.group(2))
        return ModelMismatchError("", "")
    if status == 429:
        return InferenceQueueFullError()
    if status == 504:
        return InferenceTimeoutError(0.0)
    if status in (502, 503):
        return LlmServerUnreachableError(base_url, detail)
    return InferenceError(f"llm_server 返回 {status}：{detail}")


__all__ = [
    "DEFAULT_BASE_URL",
    "Completion",
    "InferenceError",
    "InferenceQueueFullError",
    "InferenceTimeoutError",
    "LlmClient",
    "LlmServerUnreachableError",
    "ModelMismatchError",
    "NoModelLoadedError",
]
