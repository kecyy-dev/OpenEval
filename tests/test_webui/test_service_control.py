from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from webui.services import service_control
from webui.services.service_control import ServiceControl


@pytest.fixture
def control(monkeypatch):
    original = httpx.AsyncClient

    def response(request):
        if request.url.port == 20001:
            return httpx.Response(200, json={"status": "ok", "ready": False})
        raise httpx.ConnectError("offline", request=request)

    monkeypatch.setattr(service_control.settings, "llm_server_endpoint", "http://127.0.0.1:20001")
    monkeypatch.setattr(service_control.settings, "evaluator_endpoint", "http://127.0.0.1:20002")
    monkeypatch.setattr(service_control.settings, "downloader_endpoint", "http://127.0.0.1:20003")
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(response)))
    monkeypatch.setattr(asyncio, "open_connection", AsyncMock(side_effect=ConnectionRefusedError))
    return ServiceControl()


async def test_health_checks_do_not_require_a_loaded_model(control):
    data = await control.status()
    rows = {row["key"]: row for row in data["services"]}
    assert data["all_running"] is False
    assert rows["llm"]["running"] and not rows["llm"]["can_start"]
    assert rows["webui"]["running"]
    assert rows["evaluator"]["can_start"]
    assert rows["evaluator"]["port"] == 20002


async def test_start_is_serialized_and_running_service_is_not_restarted(control, monkeypatch):
    launch = Mock(return_value=Mock(poll=Mock(return_value=None)))
    monkeypatch.setattr(control, "launch", launch)
    first, second = await asyncio.gather(control.start("evaluator"), control.start("evaluator"))
    assert first["status"] == second["status"] == "starting"
    launch.assert_called_once_with("evaluator")
    await control.start("llm")
    assert launch.call_count == 1


async def test_remote_and_unknown_service_cannot_launch(control, monkeypatch):
    monkeypatch.setattr(service_control.settings, "evaluator_endpoint", "http://remote.example:12345")
    assert (await control.probe("evaluator"))["port"] == 12345
    for key in ("evaluator", "webui", "../anything"):
        with pytest.raises(ValueError):
            await control.start(key)


async def test_occupied_port_cannot_launch_second_process(control, monkeypatch):
    writer = Mock(wait_closed=AsyncMock())
    monkeypatch.setattr(asyncio, "open_connection", AsyncMock(return_value=(Mock(), writer)))
    row = await control.probe("evaluator")
    assert row["status"] == "unhealthy" and not row["can_start"]
    with pytest.raises(ValueError, match="占用"):
        await control.start("evaluator")


async def test_failed_launch_allows_retry(control, monkeypatch):
    monkeypatch.setattr(control, "launch", Mock(side_effect=OSError))
    with pytest.raises(ValueError, match="启动失败"):
        await control.start("evaluator")
    assert (await control.probe("evaluator"))["can_start"]


def test_launch_uses_fixed_module_and_current_environment(control, monkeypatch, tmp_path):
    monkeypatch.setattr(service_control, "repo_root", lambda: tmp_path)
    popen = Mock()
    monkeypatch.setattr(service_control.subprocess, "Popen", popen)
    control.launch("evaluator")
    args, kwargs = popen.call_args
    assert args[0] == [sys.executable, "-m", "evaluator.main"]
    assert kwargs["cwd"] == tmp_path
    assert kwargs["env"]["OPE_EVALUATOR_PORT"] == "20002"
    assert kwargs["env"]["OPE_EVALUATOR_RELOAD"] == "false"
    assert kwargs.get("shell", False) is False


def test_service_routes(client, monkeypatch):
    controller = client.app.state.service_control
    monkeypatch.setattr(controller, "status", AsyncMock(return_value={
        "services": [], "all_running": False}))
    assert client.get("/api/services").json()["all_running"] is False
    monkeypatch.setattr(controller, "start", AsyncMock(return_value={"status": "starting"}))
    assert client.post("/api/services/evaluator/start", json={}).json()["status"] == "starting"
    controller.start.assert_awaited_once_with("evaluator")
    controller.start.side_effect = ValueError("不支持启动此服务")
    assert client.post("/api/services/invalid/start", json={}).status_code == 400
    assert client.post("/api/services/evaluator/start").status_code == 422
