"""WebUI 的下载服务代理层：路由契约 + 连接失败降级。"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

_service = AsyncMock()


@pytest.fixture(autouse=True)
def _patch_service():
    with patch("webui.routers.downloads.service", _service):
        _service.reset_mock()
        yield _service


@pytest.fixture
def client():
    from webui.server import create_app

    with TestClient(create_app()) as c:
        yield c


class TestProxyRoutes:
    def test_sources_forwards_repository_and_selected_files(self, client) -> None:
        payload = {"repo_id": "org/demo", "kind": "dataset", "selected_files": ["data.json"]}
        _service.sources.return_value = {"sources": [{"value": "official"}], "checks": []}
        response = client.post("/api/downloads/sources", json=payload)
        assert response.json()["sources"] == [{"value": "official"}]
        _service.sources.assert_awaited_once_with(payload)

    def test_health(self, client) -> None:
        _service.health.return_value = {"status": "ok", "active": 1}
        resp = client.get("/api/downloads/health")
        assert resp.status_code == 200
        assert resp.json()["active"] == 1

    def test_info(self, client) -> None:
        _service.info.return_value = {"server": {"name": "OpenEval Downloader"}}
        assert "server" in client.get("/api/downloads/info").json()

    def test_get_config(self, client) -> None:
        _service.config.return_value = {"model_dir": "D:/models"}
        assert client.get("/api/downloads/config").json()["model_dir"] == "D:/models"

    def test_update_config(self, client) -> None:
        _service.update_config.return_value = {"updated": {"model_dir": "D:/models"}}
        resp = client.post("/api/downloads/config", json={"model_dir": "D:/models"})
        assert resp.status_code == 200
        assert resp.json()["updated"]["model_dir"] == "D:/models"

    def test_dirs(self, client) -> None:
        _service.dirs.return_value = {"model_dir": "D:/models"}
        assert client.get("/api/downloads/dirs").json()["model_dir"] == "D:/models"

    def test_local(self, client) -> None:
        _service.local.return_value = {"kind": "model", "repos": []}
        resp = client.get("/api/downloads/local?kind=dataset")
        assert resp.status_code == 200
        _service.local.assert_called_once_with("dataset")

    @pytest.mark.parametrize("revision", ["", "v1.0"])
    def test_inspect(self, client, revision) -> None:
        _service.inspect.return_value = {"repo_id": "Qwen/Qwen3-4B"}
        resp = client.post("/api/downloads/inspect", json={
            "repo_id": "Qwen/Qwen3-4B", "revision": revision,
        })
        assert resp.status_code == 200
        _service.inspect.assert_called_once_with("Qwen/Qwen3-4B", "model", revision)

    def test_start_download(self, client) -> None:
        _service.start.return_value = {"id": "dl_1", "status": "pending"}
        resp = client.post("/api/downloads", json={"repo_id": "Qwen/Qwen3-4B"})
        assert resp.status_code == 200
        assert resp.json()["id"] == "dl_1"
        _service.start.assert_called_once_with({"repo_id": "Qwen/Qwen3-4B"})

    def test_list_tasks(self, client) -> None:
        _service.tasks.return_value = {"summary": {}, "tasks": []}
        data = client.get("/api/downloads/tasks").json()
        assert data["tasks"] == []

    def test_get_task(self, client) -> None:
        _service.task.return_value = {"id": "dl_1"}
        assert client.get("/api/downloads/tasks/dl_1").json()["id"] == "dl_1"

    def test_cancel_task(self, client) -> None:
        _service.cancel.return_value = {"id": "dl_1", "status": "cancelled"}
        resp = client.post("/api/downloads/tasks/dl_1/cancel")
        assert resp.status_code == 200
        assert resp.json()["status"] == "cancelled"

    def test_remove_task_uses_post(self, client) -> None:
        """删除历史走 POST 而非 DELETE——WebUI 的 CORS 白名单不含 DELETE。"""
        _service.remove.return_value = {"status": "removed"}
        resp = client.post("/api/downloads/tasks/dl_1/remove")
        assert resp.status_code == 200
        assert resp.json()["status"] == "removed"
        assert client.delete("/api/downloads/tasks/dl_1").status_code == 405

    def test_clear_tasks(self, client) -> None:
        _service.clear_finished.return_value = {"removed": 3}
        assert client.post("/api/downloads/tasks/clear").json()["removed"] == 3

    def test_logs(self, client) -> None:
        _service.log_tail.return_value = {"lines": ["a"], "total": 1}
        resp = client.get("/api/downloads/logs?tail=20&level=ERROR")
        assert resp.status_code == 200
        _service.log_tail.assert_called_once_with(20, "ERROR")

    def test_logs_rejects_out_of_range_tail(self, client) -> None:
        assert client.get("/api/downloads/logs?tail=0").status_code == 422
        _service.log_tail.assert_not_called()


class TestServiceDegradation:
    """下载服务没起时返回 ``{"error": ...}``，不抛异常、更不是 502。"""

    @pytest.fixture
    def broken_client(self, monkeypatch):
        import webui.services.download_service as module

        class _BoomCtx:
            async def __aenter__(self):
                raise OSError("连接被拒绝")

            async def __aexit__(self, *_exc):
                return False

        monkeypatch.setattr(module.httpx, "AsyncClient", lambda **_kw: _BoomCtx())
        return module

    def test_config_degrades(self, broken_client) -> None:
        from webui.services.download_service import DownloadService

        result = asyncio.run(DownloadService().config())
        assert "连接被拒绝" in result["error"]
        assert "20003" in result["error"]

    def test_start_degrades(self, broken_client) -> None:
        from webui.services.download_service import DownloadService

        result = asyncio.run(DownloadService().start({"repo_id": "Qwen/Qwen3-4B"}))
        assert "无法连接下载服务" in result["error"]

    def test_cancel_degrades(self, broken_client) -> None:
        from webui.services.download_service import DownloadService

        assert "error" in asyncio.run(DownloadService().cancel("dl_1"))


class TestServiceErrorMapping:
    def _http_error(self, status: int, payload: object) -> dict:
        import httpx
        from webui.services.download_service import _http_error

        request = httpx.Request("GET", "http://127.0.0.1:20003/config")
        response = httpx.Response(status, json=payload, request=request)
        exc = httpx.HTTPStatusError("boom", request=request, response=response)
        return _http_error(exc)

    def test_detail_is_forwarded(self) -> None:
        assert self._http_error(400, {"detail": "目录不存在"})["error"] == "目录不存在"

    def test_non_json_body_falls_back_to_text(self) -> None:
        assert "error" in self._http_error(502, None)
