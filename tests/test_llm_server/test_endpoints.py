from pathlib import Path


def _manager_of(app):
    """取出 create_app 挂在 app.state 上的 EngineManager。"""
    return app.state.engine_manager


class TestHealth:
    def test_health_ok(self, client, mock_engine):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["provider"] == "test-provider"
        assert data["model"] == "test-model"
        assert data["engine"] == "mock"
        assert data["device"] in ("cuda", "cpu")
        assert isinstance(data["cuda_devices"], int)

    def test_health_exposes_load_progress(self, client):
        data = client.get("/health").json()
        assert data["busy"] is False
        assert data["model_status"] == "ready"
        assert data["progress"]["percent"] == 0.0
        assert data["progress"]["stage"] == "queued"


class TestModelStatus:
    def test_reports_runtime_state(self, client):
        resp = client.get("/model/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"
        assert data["busy"] is False
        assert data["ready"] is True
        assert data["model"] == "test-model"
        assert set(data["progress"]) >= {"stage", "percent", "message", "terminal"}

    def test_unloaded_model_reports_idle(self, noop_client):
        data = noop_client.get("/model/status").json()
        assert data["status"] == "unavailable"
        assert data["ready"] is False
        assert data["model"] == ""


class TestModelDir:
    def test_get_returns_current_directory(self, client):
        resp = client.get("/model-dir")
        assert resp.status_code == 200
        data = resp.json()
        assert set(data) >= {
            "directory",
            "default",
            "is_default",
            "pinned",
            "persisted",
            "count",
            "models",
        }
        assert data["default"].endswith("models")

    def test_set_persists_and_rescans(self, client, tmp_path, app):
        from llm_server.config import settings

        target = tmp_path / "weights"
        (target / "Qwen3-4B").mkdir(parents=True)
        (target / "Qwen3-4B" / "model.safetensors").write_bytes(b"weights")
        previous_dir = settings.model_dir
        previous_state = settings.state_file
        settings.state_file = str(tmp_path / "state.json")
        try:
            resp = client.post("/model-dir", json={"directory": str(target)})
            assert resp.status_code == 200
            data = resp.json()
            assert data["directory"] == str(target)
            assert data["count"] == 1
            assert data["models"][0]["name"] == "Qwen3-4B"
            assert data["persisted"] == str(target)
        finally:
            settings.model_dir = previous_dir
            settings.state_file = previous_state

    def test_set_rejects_missing_directory(self, client, tmp_path):
        resp = client.post("/model-dir", json={"directory": str(tmp_path / "nope")})
        assert resp.status_code == 400
        assert "模型目录不存在" in resp.json()["detail"]

    def test_set_rejects_blank_directory(self, client):
        resp = client.post("/model-dir", json={"directory": "   "})
        assert resp.status_code == 400
        assert "不能为空" in resp.json()["detail"]

    def test_set_requires_directory_field(self, client):
        assert client.post("/model-dir", json={}).status_code == 422


class TestModelScan:
    def test_preview_does_not_change_active_directory(self, client, tmp_path):
        from llm_server.config import settings

        target = tmp_path / "elsewhere"
        target.mkdir()
        before = settings.model_dir

        resp = client.post("/model/scan", json={"directory": str(target)})

        assert resp.status_code == 200
        assert resp.json() == {"directory": str(target), "count": 0, "models": []}
        assert settings.model_dir == before

    def test_missing_directory_returns_400(self, client, tmp_path):
        resp = client.post("/model/scan", json={"directory": str(tmp_path / "nope")})
        assert resp.status_code == 400


class TestInfo:
    def test_info(self, client, mock_engine):
        resp = client.get("/info")
        assert resp.status_code == 200
        data = resp.json()
        assert data["server"]["name"] == "OpenEval LLM Server"
        assert data["engine"]["provider"] == "test-provider"
        assert "cuda" in data


class TestConfig:
    def test_get_config(self, client):
        resp = client.get("/config")
        assert resp.status_code == 200
        data = resp.json()
        assert "model_name" in data
        assert "max_tokens" in data
        assert "temperature" in data
        assert "top_p" in data
        assert "vllm_available" in data
        assert "supported_backends" in data
        assert "hf" in data["supported_backends"]

    def test_windows_vllm_reload_is_rejected(self, client, monkeypatch):
        import llm_server.server as server_module

        monkeypatch.setattr(server_module.sys, "platform", "win32")
        resp = client.post("/model/reload", json={"model_name": "test-model", "backend": "vllm"})
        assert resp.status_code == 400
        assert "不支持原生 Windows" in resp.json()["detail"]

    def test_update_config_full(self, client):
        resp = client.post("/config", json={"max_tokens": 4096, "temperature": 0.5, "top_p": 0.9})
        assert resp.status_code == 200
        data = resp.json()
        assert data["updated"]["max_tokens"] == 4096
        assert data["updated"]["temperature"] == 0.5
        assert data["updated"]["top_p"] == 0.9

    def test_update_config_partial(self, client):
        resp = client.post("/config", json={"max_tokens": 1024})
        assert resp.status_code == 200
        data = resp.json()
        assert "max_tokens" in data["updated"]
        assert "temperature" not in data["updated"]

    def test_update_config_empty(self, client):
        resp = client.post("/config", json={})
        assert resp.status_code == 200
        assert resp.json()["updated"] == {}


class TestModelLifecycle:
    """``/model/reload`` 变为异步任务；``/model/unload`` 兼任"停止加载"。"""

    def test_reload_returns_202_and_starts_background_load(self, client, monkeypatch):
        started: list[str] = []

        async def fake_start_load(**_kwargs):
            started.append("load")
            from llm_server.progress import new_progress

            return new_progress("准备加载模型")

        manager = _manager_of(client.app)
        monkeypatch.setattr(manager, "start_load", fake_start_load)

        resp = client.post("/model/reload", json={"model_name": "Qwen3-4B"})

        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "loading"
        assert data["model"] == "Qwen3-4B"
        assert data["progress"]["stage"] == "queued"
        assert started == ["load"]

    def test_reload_rejects_concurrent_load(self, client, monkeypatch):
        from llm_server.progress import new_progress
        from llm_server.runtime import LoadInProgressError

        async def fake_start_load(**_kwargs):
            raise LoadInProgressError("模型正在加载或切换中，请先停止当前任务")

        monkeypatch.setattr(_manager_of(client.app), "start_load", fake_start_load)

        resp = client.post("/model/reload", json={"model_name": "Qwen3-4B"})

        assert resp.status_code == 409
        assert "正在加载" in resp.json()["detail"]
        assert new_progress().stage == "queued"

    def test_reload_applies_engine_parameters(self, client, monkeypatch):
        from llm_server.config import settings

        captured: dict[str, object] = {}

        async def fake_start_load(**kwargs):
            captured.update(kwargs)
            from llm_server.progress import new_progress

            return new_progress()

        monkeypatch.setattr(_manager_of(client.app), "start_load", fake_start_load)

        resp = client.post(
            "/model/reload",
            json={"model_name": r"D:\models\Qwen3-4B", "backend": "hf", "hf_load_in_4bit": True},
        )

        assert resp.status_code == 202
        assert captured == {"backend": "hf"}
        assert settings.model_name == "Qwen3-4B"
        assert settings.hf_load_in_4bit is True

    def test_repository_code_trust_is_explicit_and_not_sticky(self, client, monkeypatch):
        from llm_server.config import settings
        from llm_server.progress import new_progress

        async def fake_start_load(**kwargs):
            return new_progress()

        monkeypatch.setattr(_manager_of(client.app), 'start_load', fake_start_load)
        assert client.post('/model/reload',json={
            'model_name':'trusted','lm_eval_trust_remote_code':True,
        }).status_code == 202
        assert settings.lm_eval_trust_remote_code is True
        assert client.post('/model/reload',json={'model_name':'other'}).status_code == 202
        assert settings.lm_eval_trust_remote_code is False

    def test_unload_reports_unloaded(self, client):
        resp = client.post("/model/unload")
        assert resp.status_code == 200
        assert resp.json() == {"status": "unloaded", "model": None}

    def test_unload_stops_in_flight_load(self, client, monkeypatch):
        async def fake_unload():
            return "cancelling"

        monkeypatch.setattr(_manager_of(client.app), "unload_model", fake_unload)

        resp = client.post("/model/unload")

        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "cancelling"
        assert "释放显存" in data["detail"]

    def test_unload_failure_returns_500(self, client, monkeypatch):
        async def boom():
            raise RuntimeError("boom")

        monkeypatch.setattr(_manager_of(client.app), "unload_model", boom)

        resp = client.post("/model/unload")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Model unload failed"


class TestLogs:
    def test_logs_with_content(self, client, app):
        from llm_server.config import settings

        log_file = Path(settings.log_file)
        assert log_file.exists()
        resp = client.get("/logs")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data["lines"], list)
        assert isinstance(data["total"], int)
        assert data["file"] == str(log_file)

    def test_logs_overwrite(self, client, app):
        from llm_server.config import settings

        log_file = Path(settings.log_file)
        log_file.write_text("custom line\n", encoding="utf-8")
        resp = client.get("/logs")
        assert resp.status_code == 200
        data = resp.json()
        assert data["lines"] == ["custom line"]
        assert data["total"] == 1

    def test_logs_tail_param(self, client, app):
        from llm_server.config import settings

        log_file = Path(settings.log_file)
        log_file.write_text("\n".join(f"line{i}" for i in range(100)), encoding="utf-8")
        resp = client.get("/logs?tail=5")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["lines"]) == 5
        assert data["total"] == 20

    def test_logs_level_filter(self, client, app):
        from llm_server.config import settings

        log_file = Path(settings.log_file)
        log_file.write_text(
            "2024-01-01 00:00:00 | INFO     | test | ok\n"
            "2024-01-01 00:00:01 | ERROR    | test | fail\n"
            "2024-01-01 00:00:02 | WARNING  | test | warn\n",
            encoding="utf-8",
        )
        resp = client.get("/logs?level=ERROR")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["lines"]) == 1
        assert "ERROR" in data["lines"][0]

    def test_logs_tail_too_large(self, client):
        resp = client.get("/logs?tail=99999")
        assert resp.status_code == 422

    def test_logs_tail_minimum(self, client):
        resp = client.get("/logs?tail=0")
        assert resp.status_code == 422
