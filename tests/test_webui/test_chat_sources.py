"""对话按所选模型快照路由，外部接口不依赖本地运行状态。"""
from __future__ import annotations

import asyncio
import copy
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from webui.services import model_service as module
from webui.services.job_service import TERMINAL, JobService, JobStore
from webui.services.model_service import ModelService


@pytest.fixture
def transport(monkeypatch):
    original = httpx.AsyncClient
    calls = []
    responses = []

    def handle(request):
        calls.append(request)
        if responses:
            status, body = responses.pop(0)
            return httpx.Response(status, json=body)
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "external reply"}}]})

    def factory(*args, **kwargs):
        return original(*args, transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(module.httpx, "AsyncClient", factory)
    return calls, responses


@pytest.mark.parametrize("endpoint", ["http://external.test", "http://external.test/v1/",
                                     "http://external.test/api/v1"])
async def test_external_chat_uses_selected_endpoint_and_model_without_local_discovery(
    transport, endpoint
):
    calls, _ = transport
    service = ModelService()
    service._current_model = AsyncMock(side_effect=AssertionError("不应查询本地模型"))
    params = {"model": "remote-model", "enable_thinking": True, "temperature": 0.2,
              "runtime_config": {"model_base_url": endpoint, "api_mode": "openai_chat"}}
    original = copy.deepcopy(params)
    result = await service.chat_completion([{"role": "user", "content": "hello"}], params)
    assert result["choices"][0]["message"]["content"] == "external reply"
    assert params == original
    expected = endpoint.rstrip("/")
    if not expected.endswith("/v1"):
        expected += "/v1"
    assert str(calls[0].url) == expected + "/chat/completions"
    body = json.loads(calls[0].content)
    assert body["model"] == "remote-model" and body["stream"] is False
    assert body["temperature"] == 0.2 and "enable_thinking" not in body
    assert "runtime_config" not in body
    service._current_model.assert_not_awaited()


async def test_legacy_local_chat_retains_thinking_and_does_not_mutate_params(transport):
    calls, _ = transport
    service = ModelService()
    service._endpoint = "http://local.test:20001"
    params = {"model": "local-model", "enable_thinking": False}
    await service.chat_completion([{"role": "user", "content": "local"}], params)
    assert params == {"model": "local-model", "enable_thinking": False}
    assert str(calls[0].url) == "http://local.test:20001/v1/chat/completions"
    assert json.loads(calls[0].content)["enable_thinking"] is False


async def test_external_openeval_adapter_preserves_thinking(transport):
    calls, _ = transport
    params = {"model": "remote", "enable_thinking": True,
              "runtime_config": {"model_base_url": "http://remote.test", "api_mode": "openeval"}}
    await ModelService().chat_completion([{"role": "user", "content": "hi"}], params)
    assert json.loads(calls[0].content)["enable_thinking"] is True


async def test_missing_external_model_never_falls_back_to_local(transport):
    calls, _ = transport
    result = await ModelService().chat_completion([], {
        "runtime_config": {"model_base_url": "http://remote.test/v1", "api_mode": "openai"}})
    assert "请选择" in result["error"] and not calls


@pytest.mark.parametrize("runtime", [
    {"model_base_url": "http://user:secret@remote.test"},
    {"model_base_url": "http://remote.test?key=secret"},
    {"model_base_url": "ftp://remote.test"},
    {"model_base_url": "http://remote.test", "api_mode": "unknown"},
    {"model_base_url": "http://remote.test", "api_key": "secret"},
])
async def test_bad_chat_configuration_is_rejected_before_saving_or_calling(
    tmp_path, transport, runtime
):
    calls, _ = transport
    service = JobService(JobStore(str(tmp_path / "jobs.db")))
    with pytest.raises(ValueError):
        service.submit("chat", {"model": "m", "messages": [], "runtime_config": runtime})
    assert not service.store.all() and not calls
    # 旧对话入口也不能绕开地址和参数校验。
    assert "error" in await ModelService().chat_completion([], {
        "model": "m", "runtime_config": runtime})
    assert not calls
    await service.close()


async def test_job_preserves_external_snapshot_and_server_error(tmp_path, transport):
    calls, responses = transport
    service = JobService(JobStore(str(tmp_path / "jobs.db")))
    payload = {"model": "chosen-model", "messages": [{"role": "user", "content": "question"}],
               "runtime_config": {"model_base_url": "http://chosen.test/v1",
                                  "api_mode": "openai"}}

    async def settle(job_id):
        async with asyncio.timeout(5):
            while service.store.get(job_id)["status"] not in TERMINAL:
                await asyncio.sleep(0.01)
        return service.store.get(job_id)

    job = service.submit("chat", payload)
    result = await settle(job["id"])
    assert result["status"] == "completed" and result["payload"] == payload
    assert calls[0].url.host == "chosen.test"
    assert json.loads(calls[0].content)["model"] == "chosen-model"
    responses.append((401, {"detail": "接口需要鉴权"}))
    failed = await settle(service.submit("chat", payload)["id"])
    assert failed["status"] == "failed" and failed["error"] == "接口需要鉴权"
    assert failed["payload"] == payload
    responses.append((200, {"choices": []}))
    malformed = await settle(service.submit("chat", payload)["id"])
    assert malformed["status"] == "failed" and "不包含对话结果" in malformed["error"]
    await service.close()
