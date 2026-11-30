"""inference.py 测试。用 httpx.MockTransport，不依赖真模型。"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from evaluator.inference import (
    Completion,
    InferenceError,
    InferenceQueueFullError,
    InferenceTimeoutError,
    LlmClient,
    LlmServerUnreachableError,
    ModelMismatchError,
    NoModelLoadedError,
)

BASE_URL = "http://llm.test"


def client_with(handler: Callable[[httpx.Request], httpx.Response], **kwargs) -> LlmClient:
    transport = httpx.MockTransport(handler)
    http = httpx.AsyncClient(transport=transport)
    return LlmClient(BASE_URL, client=http, **kwargs)


def health_ok(model: str = "Qwen3-4B") -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(200, json={"status": "ok", "model_name": model, "loaded": True})

    return handler


def completion_ok(text: str = "答案：2") -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-abc",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            },
        )

    return handler


class TestLoadedModel:
    async def test_reads_model_name(self) -> None:
        async with client_with(health_ok()) as client:
            assert await client.loaded_model() == "Qwen3-4B"

    async def test_accepts_model_key(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"model": "m"})

        async with client_with(handler) as client:
            assert await client.loaded_model() == "m"

    async def test_none_when_not_loaded(self) -> None:
        """未加载模型时 /health 仍是 200，所以不能靠状态码判断。"""
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"status": "ok", "loaded": False})

        async with client_with(handler) as client:
            assert await client.loaded_model() is None

    async def test_none_on_error_status(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="down")

        async with client_with(handler) as client:
            assert await client.loaded_model() is None

    async def test_none_on_non_json(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="hello")

        async with client_with(handler) as client:
            assert await client.loaded_model() is None


class TestEnsureModel:
    async def test_returns_loaded_name_on_match(self) -> None:
        async with client_with(health_ok("m1")) as client:
            assert await client.ensure_model("m1") == "m1"

    async def test_raises_when_nothing_loaded(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"loaded": False})

        async with client_with(handler) as client:
            with pytest.raises(NoModelLoadedError, match="未加载模型"):
                await client.ensure_model("m1")

    async def test_raises_on_mismatch(self) -> None:
        async with client_with(health_ok("other")) as client:
            with pytest.raises(ModelMismatchError) as exc:
                await client.ensure_model("m1")
            assert exc.value.requested == "m1"
            assert exc.value.loaded == "other"


class TestComplete:
    async def test_parses_completion(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return completion_ok()(request)

        async with client_with(handler) as client:
            result = await client.complete(
                model="m1", messages=[{"role": "user", "content": "1+1=?"}]
            )
        assert captured["model"] == "m1"
        assert captured["stream"] is False
        assert result == Completion(
            text="答案：2",
            model="m1",
            finish_reason="stop",
            prompt_tokens=7,
            completion_tokens=3,
            total_tokens=10,
        )

    async def test_sends_all_frozen_params(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return completion_ok()(request)

        async with client_with(handler) as client:
            await client.complete(
                model="m1",
                messages=[{"role": "user", "content": "q"}],
                temperature=0.2,
                top_p=0.9,
                max_tokens=128,
                enable_thinking=False,
            )
        assert captured["temperature"] == 0.2
        assert captured["top_p"] == 0.9
        assert captured["max_tokens"] == 128
        assert captured["enable_thinking"] is False

    async def test_omits_none_params(self) -> None:
        """None 表示"用 llm_server 的默认值"，不该出现在请求体里。"""
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return completion_ok()(request)

        async with client_with(handler) as client:
            await client.complete(model="m1", messages=[{"role": "user", "content": "q"}])
        assert "temperature" not in captured
        assert "top_p" not in captured
        assert "max_tokens" not in captured

    async def test_rejects_empty_messages(self) -> None:
        async with client_with(completion_ok()) as client:
            with pytest.raises(ValueError, match="messages"):
                await client.complete(model="m1", messages=[])

    async def test_does_not_mutate_caller_messages(self) -> None:
        messages = [{"role": "user", "content": "q"}]
        async with client_with(completion_ok()) as client:
            await client.complete(model="m1", messages=messages)
        assert messages == [{"role": "user", "content": "q"}]


class TestErrorTranslation:
    async def test_no_model_loaded(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                400, json={"detail": "No model loaded. Use /model/reload to load a model first."}
            )

        async with client_with(handler) as client:
            with pytest.raises(NoModelLoadedError):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])

    async def test_model_mismatch_extracts_both_names(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                400,
                json={"detail": "Requested model 'a' does not match loaded model 'b'."},
            )

        async with client_with(handler) as client:
            with pytest.raises(ModelMismatchError) as exc:
                await client.complete(model="a", messages=[{"role": "user", "content": "q"}])
        assert (exc.value.requested, exc.value.loaded) == ("a", "b")

    async def test_queue_full(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, json={"detail": "Inference queue is full"})

        async with client_with(handler) as client:
            with pytest.raises(InferenceQueueFullError):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])

    async def test_server_side_timeout(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(504, json={"detail": "Inference timed out"})

        async with client_with(handler) as client:
            with pytest.raises(InferenceTimeoutError):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])

    async def test_bad_gateway_is_unreachable(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(502, text="upstream down")

        async with client_with(handler) as client:
            with pytest.raises(LlmServerUnreachableError):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])

    async def test_generic_500_keeps_detail(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"detail": "Model generation failed"})

        async with client_with(handler) as client:
            with pytest.raises(InferenceError, match="Model generation failed"):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])

    async def test_non_json_error_body(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="<html>oops</html>")

        async with client_with(handler) as client:
            with pytest.raises(InferenceError, match="oops"):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])

    async def test_non_json_success_body(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="not json")

        async with client_with(handler) as client:
            with pytest.raises(InferenceError, match="不是 JSON"):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])

    async def test_missing_choices(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"id": "x", "choices": []})

        async with client_with(handler) as client:
            with pytest.raises(InferenceError, match="没有 choices"):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])

    async def test_non_string_content(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": None}, "finish_reason": "stop"}]},
            )

        async with client_with(handler) as client:
            with pytest.raises(InferenceError, match="不是字符串"):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])

    async def test_transport_error_becomes_unreachable(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        async with client_with(handler) as client:
            with pytest.raises(LlmServerUnreachableError, match="连不上"):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])

    async def test_client_timeout_becomes_inference_timeout(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        async with client_with(handler, timeout=30.0) as client:
            with pytest.raises(InferenceTimeoutError, match="30"):
                await client.complete(model="m", messages=[{"role": "user", "content": "q"}])


class TestWaitReady:
    async def test_true_when_model_loaded(self) -> None:
        async with client_with(health_ok()) as client:
            assert await client.wait_ready() is True

    async def test_false_when_unreachable(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        async with client_with(handler) as client:
            assert await client.wait_ready() is False

    async def test_false_when_no_model(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"loaded": False})

        async with client_with(handler) as client:
            assert await client.wait_ready() is False


class TestClientLifecycle:
    async def test_injected_client_is_not_closed(self) -> None:
        http = httpx.AsyncClient(transport=httpx.MockTransport(health_ok()))
        client = LlmClient(BASE_URL, client=http)
        await client.aclose()
        assert http.is_closed is False, "外部注入的连接不该被我们关掉"
        await http.aclose()

    async def test_owned_client_is_closed(self) -> None:
        client = LlmClient(BASE_URL)
        inner = client._ensure_client()
        await client.aclose()
        assert inner.is_closed is True
