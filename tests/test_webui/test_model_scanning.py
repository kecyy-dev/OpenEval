"""模型目录的发现结果由模型服务统一产出，WebUI 只做代理。

这里锁死三件事：请求确实打到模型服务、失败时降级为项目默认目录、
错误信息透传给前端。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from webui.services.model_service import ModelService


class _Response:
    """最小 httpx.Response 替身：可 json()，出错时抛 HTTPStatusError。"""

    def __init__(self, payload: object, status_code: int = 200) -> None:
        import httpx

        self._payload = payload
        self.status_code = status_code
        request = httpx.Request("GET", "http://testserver")
        self._real = httpx.Response(status_code, json=payload, request=request)

    def json(self) -> object:
        return self._payload

    def raise_for_status(self) -> None:
        import httpx

        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "boom", request=self._real.request, response=self._real
            )


class _Client:
    """记录调用的假 AsyncClient，按 URL 前缀返回预置响应。"""

    def __init__(self, handler) -> None:  # type: ignore[no-untyped-def]
        self._handler = handler
        self.calls: list[tuple[str, str, object]] = []

    async def __aenter__(self) -> _Client:
        return self

    async def __aexit__(self, *_exc: object) -> bool:
        return False

    async def _request(self, method: str, url: str, **kwargs: object) -> _Response:
        self.calls.append((method, url, kwargs.get("json")))
        return self._handler(method, url, kwargs)

    async def get(self, url: str, **kwargs: object) -> _Response:
        return await self._request("GET", url, **kwargs)

    async def post(self, url: str, **kwargs: object) -> _Response:
        return await self._request("POST", url, **kwargs)


def _patch_client(monkeypatch, handler) -> _Client:
    import webui.services.model_service as module

    client = _Client(handler)
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **_kw: client)
    return client


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    """构造一个与本机无关的模型目录。"""
    for name in ("Qwen3-4B", "LongCat-AudioDiT-3.5B-bf16"):
        weights = tmp_path / name / "nested"
        weights.mkdir(parents=True)
        (weights / "model-00001-of-00002.safetensors").write_bytes(b"")
    (tmp_path / "not-a-model").mkdir()
    return tmp_path


class TestScanDirectoryProxy:
    @pytest.mark.asyncio
    async def test_scan_is_delegated_to_model_server(self, monkeypatch, model_dir) -> None:
        payload = {"directory": str(model_dir), "count": 2, "models": []}
        client = _patch_client(monkeypatch, lambda *_a, **_k: _Response(payload))

        result = await ModelService().scan_directory(str(model_dir))

        assert result == payload
        method, url, body = client.calls[0]
        assert method == "POST"
        assert url.endswith("/model/scan")
        assert body == {"directory": str(model_dir)}

    @pytest.mark.asyncio
    async def test_scan_failure_surfaces_error_field(self, monkeypatch) -> None:
        _patch_client(
            monkeypatch,
            lambda *_a, **_k: _Response({"detail": "目录不存在"}, status_code=400),
        )
        result = await ModelService().scan_directory("/nope")
        assert result["error"] == "目录不存在"


class TestModelDirFallback:
    @pytest.mark.asyncio
    async def test_falls_back_to_project_model_dir(self, monkeypatch) -> None:
        def boom(*_a, **_k) -> _Response:
            raise OSError("连接被拒绝")

        _patch_client(monkeypatch, boom)
        result = await ModelService().get_model_dir()

        expected = str(Path(ModelService.default_model_dir()))
        assert result["directory"] == expected
        assert result["is_default"] is True
        assert result["unreachable"] is True
        assert result["models"] == []
        assert "连接被拒绝" in result["error"]

    @pytest.mark.asyncio
    async def test_default_model_dir_points_into_repo(self) -> None:
        assert ModelService.default_model_dir().endswith("models")


class TestModelDirPayloads:
    @pytest.mark.asyncio
    async def test_get_model_dir_passes_through_server_state(self, monkeypatch) -> None:
        payload = {
            "directory": "/srv/models",
            "default": "/repo/models",
            "is_default": False,
            "pinned": False,
            "persisted": "/srv/models",
            "count": 1,
            "models": [{"name": "Qwen3-4B"}],
        }
        client = _patch_client(monkeypatch, lambda *_a, **_k: _Response(payload))

        result = await ModelService().get_scan_directory()

        assert result == payload
        assert client.calls[0][1].endswith("/model-dir")

    @pytest.mark.asyncio
    async def test_set_model_dir_posts_directory(self, monkeypatch) -> None:
        payload = {"directory": "/srv/models", "count": 1, "models": []}
        client = _patch_client(monkeypatch, lambda *_a, **_k: _Response(payload))

        result = await ModelService().set_scan_directory("/srv/models")

        assert result["directory"] == "/srv/models"
        assert client.calls[0] == ("POST", client.calls[0][1], {"directory": "/srv/models"})
        assert client.calls[0][1].endswith("/model-dir")

    @pytest.mark.asyncio
    async def test_enriched_model_fields_survive(self, monkeypatch, model_dir) -> None:
        """富化字段（formats / has_tokenizer）由模型服务提供，前端直接渲染。"""
        (model_dir / "Qwen3-4B" / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}),
            encoding="utf-8",
        )
        payload = {
            "directory": str(model_dir),
            "count": 1,
            "models": [
                {
                    "name": "Qwen3-4B",
                    "path": str(model_dir / "Qwen3-4B"),
                    "valid": True,
                    "model_type": "qwen3",
                    "architectures": ["Qwen3ForCausalLM"],
                    "has_tokenizer": False,
                    "formats": ["HuggingFace", "Safetensors"],
                }
            ],
        }
        _patch_client(monkeypatch, lambda *_a, **_k: _Response(payload))

        result = await ModelService().scan_directory(str(model_dir))

        model = result["models"][0]
        assert model["formats"] == ["HuggingFace", "Safetensors"]
        assert model["model_type"] == "qwen3"
        assert model["has_tokenizer"] is False


class TestRuntimeState:
    @pytest.mark.asyncio
    async def test_runtime_state_proxies_progress(self, monkeypatch) -> None:
        payload = {
            "status": "loading",
            "busy": True,
            "ready": False,
            "model": "Qwen3-4B",
            "progress": {"stage": "weights", "percent": 61.5, "message": "加载权重"},
        }
        client = _patch_client(monkeypatch, lambda *_a, **_k: _Response(payload))

        result = await ModelService().get_runtime()

        assert result["busy"] is True
        assert result["progress"]["percent"] == 61.5
        assert client.calls[0][1].endswith("/model/status")

    @pytest.mark.asyncio
    async def test_runtime_state_degrades_when_unreachable(self, monkeypatch) -> None:
        def boom(*_a, **_k) -> _Response:
            raise OSError("模型服务未启动")

        _patch_client(monkeypatch, boom)
        result = await ModelService().get_runtime()

        assert result["status"] == "unreachable"
        assert result["busy"] is False
        assert result["progress"] is None
        assert "模型服务未启动" in result["error"]
