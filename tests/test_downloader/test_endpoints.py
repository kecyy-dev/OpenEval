"""下载服务的 HTTP 契约。

``DownloadManager`` 被替换成可控替身，因此本文件**不触网也不落盘**；
目录相关的用例一律指向 ``tmp_path``。
"""

from __future__ import annotations

import json
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
from downloader.config import (
    KEY_DATASET_DIR,
    KEY_ENDPOINT,
    KEY_MODEL_DIR,
    KEY_SOURCE,
    KEY_TOKEN,
    SOURCE_OFFICIAL,
)
from downloader.tasks import STATUS_CANCELLED, STATUS_RUNNING, DownloadManager
from fastapi.testclient import TestClient


class StubManager:
    """记录调用并返回固定载荷的任务管理器替身。"""

    def __init__(self) -> None:
        self.submitted: list[dict] = []
        self.cancelled: list[str] = []
        self.removed: list[str] = []
        self.duplicate_error: Exception | None = None
        self.queue_error: Exception | None = None

    def submit(self, **kwargs):
        from downloader.tasks import DownloadTask

        if self.duplicate_error:
            raise self.duplicate_error
        if self.queue_error:
            raise self.queue_error
        self.submitted.append(kwargs)
        return DownloadTask(
            id="dl_test0001",
            repo_id=kwargs["repo_id"],
            kind=kwargs["kind"],
            target=str(kwargs["target"]),
            allow_patterns=list(kwargs.get("allow_patterns") or []),
            revision=kwargs.get("revision", ""),
            status=STATUS_RUNNING,
        )

    def list_tasks(self):
        return []

    def get(self, task_id):
        return None

    def summary(self):
        return {
            "total": 0, "active": 0, "running": 0, "pending": 0,
            "max_concurrent": 2, "max_pending": 20,
        }

    def cancel(self, task_id):
        if task_id != "dl_test0001":
            return None
        self.cancelled.append(task_id)
        from downloader.tasks import DownloadTask

        return DownloadTask(
            id=task_id, repo_id="Qwen/Qwen3-4B", kind="model", target="C:/m",
            status=STATUS_CANCELLED, stage="cancelled", message="已请求取消",
        )

    def remove(self, task_id):
        if task_id != "dl_test0001":
            return False
        self.removed.append(task_id)
        return True

    def clear_finished(self):
        return 2

    def shutdown(self) -> None:
        return None


@pytest.fixture
def stub() -> StubManager:
    return StubManager()


@pytest.fixture
def client(tmp_path: Path, monkeypatch, stub: StubManager):
    from downloader import config, server

    monkeypatch.setattr(config.settings, "log_file", str(tmp_path / "downloader.log"))
    monkeypatch.setattr(config.settings, "state_file", str(tmp_path / "downloader.json"))
    monkeypatch.setattr(config.settings, "model_dir", str(tmp_path / "models"))
    monkeypatch.setattr(config.settings, "dataset_dir", str(tmp_path / "datasets"))
    monkeypatch.setattr(config.settings, "token", "")
    monkeypatch.setattr(config.settings, "mirror_fallback_enabled", False)
    # settings 是模块级单例，必须逐项复位，否则用例会互相串味
    monkeypatch.setattr(config.settings, "source", SOURCE_OFFICIAL)
    monkeypatch.setattr(config.settings, "endpoint", "")
    monkeypatch.setattr(config, "_env_fields", frozenset())
    monkeypatch.setattr(config, "_persisted_applied", True)
    for key in ("HF_ENDPOINT", "OPE_DOWNLOADER_ENDPOINT"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / "models").mkdir()
    (tmp_path / "datasets").mkdir()

    app = server.create_app(manager=stub)
    with TestClient(app) as test_client:
        yield test_client


class TestHealth:
    def test_health(self, client) -> None:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["running"] == 0
        assert data["hub_version"]

    def test_ready(self, client) -> None:
        assert client.get("/ready").json()["ready"] is True

    def test_info_reports_dirs_and_hub(self, client) -> None:
        data = client.get("/info").json()
        assert data["server"]["name"] == "OpenEval Downloader"
        assert data["hub"]["source"] == "official"
        assert data["hub"]["source_display"] == "huggingface.co"
        assert data["dirs"]["model_dir"].endswith("models")
        assert data["limits"]["max_concurrent"] >= 1


class TestConfig:
    def test_get_exposes_defaults_and_flags(self, client) -> None:
        data = client.get("/config").json()
        assert data["model_dir_default"].endswith("models")
        assert data["dataset_dir_default"].endswith("datasets")
        assert data["model_dir_is_default"] is False  # 指向 tmp_path
        assert data["model_dir_pinned"] is False
        assert data["has_token"] is False

    def test_get_exposes_three_source_presets(self, client) -> None:
        data = client.get("/config").json()
        assert [opt["value"] for opt in data["source_options"]] == [
            "official",
            "mirror",
            "custom",
        ]
        assert data["source_options"][1]["url"] == "https://hf-mirror.com"

    def test_default_source_is_official(self, client) -> None:
        data = client.get("/config").json()
        assert data["source"] == "official"
        assert data["source_url"] == ""
        assert data["source_display"] == "huggingface.co"
        assert data["source_locked"] is False

    def test_token_is_never_returned_in_plaintext(self, client, monkeypatch) -> None:
        from downloader.config import settings

        monkeypatch.setattr(settings, "token", "hf_supersecret")
        data = client.get("/config").json()
        assert data["has_token"] is True
        assert data["token"] == "********"
        assert "hf_supersecret" not in json.dumps(data)

    def test_set_model_dir_persists(self, client, tmp_path: Path) -> None:
        target = tmp_path / "elsewhere"
        target.mkdir()
        resp = client.post("/config", json={"model_dir": str(target)})
        assert resp.status_code == 200
        assert resp.json()["config"]["model_dir"] == str(target)

        state = json.loads((tmp_path / "downloader.json").read_text(encoding="utf-8"))
        assert state[KEY_MODEL_DIR] == str(target)

    def test_set_dataset_dir_persists(self, client, tmp_path: Path) -> None:
        target = tmp_path / "ds"
        target.mkdir()
        resp = client.post("/config", json={"dataset_dir": str(target)})
        assert resp.json()["config"]["dataset_dir"] == str(target)
        state = json.loads((tmp_path / "downloader.json").read_text(encoding="utf-8"))
        assert state[KEY_DATASET_DIR] == str(target)

    def test_rejects_missing_directory(self, client, tmp_path: Path) -> None:
        resp = client.post("/config", json={"model_dir": str(tmp_path / "nope")})
        assert resp.status_code == 400
        assert "目录不存在" in resp.json()["detail"]

    def test_rejects_blank_directory(self, client) -> None:
        resp = client.post("/config", json={"model_dir": "   "})
        assert resp.status_code == 400
        assert "不能为空" in resp.json()["detail"]

    def test_env_var_locks_directory(self, client, tmp_path: Path, monkeypatch) -> None:
        from downloader import config

        monkeypatch.setattr(config, "_env_fields", frozenset({KEY_MODEL_DIR}))
        target = tmp_path / "locked"
        target.mkdir()
        resp = client.post("/config", json={"model_dir": str(target)})
        assert resp.status_code == 400
        assert "锁定" in resp.json()["detail"]

    def test_custom_url_must_be_https(self, client) -> None:
        resp = client.post("/config", json={"source": "custom", "endpoint": "hf-mirror.com"})
        assert resp.status_code == 400
        assert "http" in resp.json()["detail"]

    def test_custom_source_requires_url(self, client) -> None:
        resp = client.post("/config", json={"source": "custom", "endpoint": ""})
        assert resp.status_code == 400
        assert "必须填写地址" in resp.json()["detail"]

    def test_rejected_source_update_is_not_persisted(self, client, tmp_path: Path) -> None:
        """被拒绝的请求不得留下自相矛盾的持久化状态。"""
        resp = client.post("/config", json={"source": "custom", "endpoint": ""})
        assert resp.status_code == 400

        path = tmp_path / "downloader.json"
        state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        assert state.get(KEY_SOURCE, SOURCE_OFFICIAL) == SOURCE_OFFICIAL
        # 后续请求仍可正常设置
        ok = client.post(
            "/config", json={"source": "custom", "endpoint": "https://hub.internal"}
        )
        assert ok.status_code == 200
        assert ok.json()["config"]["source"] == "custom"

    def test_custom_reuses_stored_url(self, client) -> None:
        """已存过地址时再选"自定义"应直接成功，而不是要求重填。"""
        client.post("/config", json={"source": "custom", "endpoint": "https://hub.internal"})
        client.post("/config", json={"source": "official"})
        resp = client.post("/config", json={"source": "custom"})
        assert resp.status_code == 200
        assert resp.json()["config"]["source_url"] == "https://hub.internal"

    def test_unknown_source_is_rejected(self, client) -> None:
        resp = client.post("/config", json={"source": "gitee"})
        assert resp.status_code == 400
        assert "未知下载源" in resp.json()["detail"]

    def test_endpoint_only_implies_custom(self, client) -> None:
        resp = client.post("/config", json={"endpoint": "https://hub.internal"})
        assert resp.status_code == 200
        data = resp.json()["config"]
        assert data["source"] == "custom"
        assert data["source_url"] == "https://hub.internal"
        assert data["source_display"] == "https://hub.internal"

    def test_endpoint_is_persisted(self, client, tmp_path: Path) -> None:
        resp = client.post(
            "/config", json={"source": "custom", "endpoint": "https://hub.internal/"}
        )
        assert resp.json()["config"]["endpoint"] == "https://hub.internal"
        state = json.loads((tmp_path / "downloader.json").read_text(encoding="utf-8"))
        assert state[KEY_ENDPOINT] == "https://hub.internal"
        assert state[KEY_SOURCE] == "custom"

    def test_env_var_locks_endpoint(self, client, monkeypatch) -> None:
        from downloader import config

        monkeypatch.setattr(config, "_env_fields", frozenset({KEY_ENDPOINT}))
        resp = client.post("/config", json={"source": "custom", "endpoint": "https://other.invalid"})
        assert resp.status_code == 400
        assert "环境变量锁定" in resp.json()["detail"]

    def test_hub_env_var_locks_source(self, client, monkeypatch) -> None:
        """``HF_ENDPOINT`` 是 hub 原生变量，设了也要锁住 UI。"""

        monkeypatch.setenv("HF_ENDPOINT", "https://locked.invalid")
        resp = client.post("/config", json={"source": "mirror"})
        assert resp.status_code == 400
        assert "HF_ENDPOINT" in resp.json()["detail"]

    def test_token_is_masked_on_write(self, client, tmp_path: Path) -> None:
        resp = client.post("/config", json={"token": "hf_secret"})
        assert resp.json()["config"]["token"] == "********"
        state = json.loads((tmp_path / "downloader.json").read_text(encoding="utf-8"))
        from common.secrets import PREFIX, SecretBox
        assert state[KEY_TOKEN].startswith(PREFIX)
        assert 'hf_secret' not in state[KEY_TOKEN]
        box = SecretBox((tmp_path / 'downloader.json').with_suffix('.secrets.key'))
        assert box.decrypt(state[KEY_TOKEN]) == 'hf_secret'
        revealed = client.post('/credentials/hf')
        assert revealed.json() == {'token':'hf_secret'}
        assert revealed.headers['cache-control'] == 'no-store'

    def test_clear_token(self, client, tmp_path: Path) -> None:
        client.post("/config", json={"token": "hf_secret"})
        resp = client.post("/config", json={"clear_token": True})
        assert resp.json()["config"]["has_token"] is False
        state = json.loads((tmp_path / "downloader.json").read_text(encoding="utf-8"))
        assert state[KEY_TOKEN] == ""

    def test_no_op_update_returns_empty(self, client) -> None:
        resp = client.post("/config", json={})
        assert resp.status_code == 200
        assert resp.json()["updated"] == {}

    def test_dirs_endpoint(self, client) -> None:
        data = client.get("/dirs").json()
        assert data["model_dir_pinned"] is False


class TestLocal:
    def test_lists_models(self, client, tmp_path: Path) -> None:
        model = tmp_path / "models" / "Qwen3-4B"
        model.mkdir()
        (model / "config.json").write_text("{}", encoding="utf-8")
        (model / "model.safetensors").write_bytes(b"x" * 2048)

        data = client.get("/local?kind=model").json()

        assert data["kind"] == "model"
        assert data["count"] == 1
        assert data["repos"][0]["name"] == "Qwen3-4B"
        assert data["repos"][0]["weights"] == 1

    def test_datasets_are_listed_separately(self, client, tmp_path: Path) -> None:
        (tmp_path / "datasets" / "gsm8k").mkdir()
        data = client.get("/local?kind=dataset").json()
        assert [r["name"] for r in data["repos"]] == ["gsm8k"]

    def test_rejects_unknown_kind(self, client) -> None:
        resp = client.get("/local?kind=weights")
        assert resp.status_code == 400


class TestDownload:
    def test_selected_files_override_patterns_and_escape_glob_characters(self, client, stub):
        response = client.post("/download", json={
            "repo_id": "org/data", "kind": "dataset", "allow_patterns": "*",
            "selected_files": ["train/a[1].json", "README.md", "README.md"],
            "revision": "v2",
        })
        assert response.status_code == 202
        patterns = stub.submitted[0]["allow_patterns"]
        candidates = ["train/a[1].json", "train/a1.json", "README.md", "other.json"]
        assert [name for name in candidates if any(fnmatchcase(name, p) for p in patterns)] == [
            "train/a[1].json", "README.md"]
        assert stub.submitted[0]["revision"] == "v2"

    @pytest.mark.parametrize("path", ["../secret.json", "/file.json", "C:/file.json",
                                     "a\\file.json", "a/../file.json", ""])
    def test_selected_files_reject_non_repository_paths(self, client, stub, path):
        response = client.post("/download", json={
            "repo_id": "org/data", "selected_files": [path],
        })
        assert response.status_code == 400 and not stub.submitted

    def test_no_selected_files_does_not_fall_back_to_whole_repository(self, client, stub):
        response = client.post("/download", json={
            "repo_id": "org/data", "selected_files": [],
        })
        assert response.status_code == 422 and not stub.submitted

    def test_starts_task_and_returns_202(self, client, stub: StubManager) -> None:
        resp = client.post("/download", json={"repo_id": "Qwen/Qwen3-4B"})
        assert resp.status_code == 202
        data = resp.json()
        assert data["id"] == "dl_test0001"
        assert data["status"] == "running"
        assert stub.submitted[0]["repo_id"] == "Qwen/Qwen3-4B"
        assert stub.submitted[0]["kind"] == "model"

    def test_target_is_inside_the_model_root(
        self, client, stub: StubManager, tmp_path: Path
    ) -> None:
        client.post("/download", json={"repo_id": "Qwen/Qwen3-4B"})
        target = Path(stub.submitted[0]["target"])
        assert target == tmp_path / "models" / "Qwen3-4B"

    def test_dataset_uses_dataset_root(self, client, stub: StubManager, tmp_path: Path) -> None:
        client.post("/download", json={"repo_id": "lmsys/gsm8k", "kind": "dataset"})
        target = Path(stub.submitted[0]["target"])
        assert target == tmp_path / "datasets" / "gsm8k"

    def test_patterns_are_normalized(self, client, stub: StubManager) -> None:
        client.post(
            "/download",
            json={"repo_id": "org/d", "kind": "dataset", "allow_patterns": "*.parquet,*.jsonl"},
        )
        assert stub.submitted[0]["allow_patterns"] == ["*.parquet", "*.jsonl"]

    def test_rejects_bad_repo_id(self, client) -> None:
        resp = client.post("/download", json={"repo_id": "../evil"})
        assert resp.status_code == 400
        assert "非法字符" in resp.json()["detail"]

    def test_rejects_bad_kind(self, client) -> None:
        resp = client.post("/download", json={"repo_id": "a/b", "kind": "weights"})
        assert resp.status_code == 400
        assert "未知资源类型" in resp.json()["detail"]

    def test_requires_repo_id(self, client) -> None:
        assert client.post("/download", json={}).status_code == 422

    def test_duplicate_is_409(self, client, stub: StubManager) -> None:
        from downloader.tasks import DuplicateTaskError

        stub.duplicate_error = DuplicateTaskError("仓库 X 已有下载任务在进行")
        resp = client.post("/download", json={"repo_id": "Qwen/Qwen3-4B"})
        assert resp.status_code == 409

    def test_full_queue_is_429(self, client, stub: StubManager) -> None:
        from downloader.tasks import QueueFullError

        stub.queue_error = QueueFullError("排队中的下载已达 20 个")
        resp = client.post("/download", json={"repo_id": "Qwen/Qwen3-4B"})
        assert resp.status_code == 429

    def test_size_limit_is_forwarded(self, client, stub: StubManager, monkeypatch) -> None:
        from downloader.config import settings

        monkeypatch.setattr(settings, "max_repo_gb", 40)
        client.post("/download", json={"repo_id": "Qwen/Qwen3-4B"})
        assert stub.submitted[0]["max_bytes"] == 40 * 1024**3


class TestInspect:
    def test_is_rejected_without_network(self, client) -> None:
        """conftest 已掐断 socket，这里确认错误被翻译成 400 而非 500。"""
        resp = client.post("/inspect", json={"repo_id": "org/model"})
        assert resp.status_code == 400
        assert resp.json()["detail"]

    def test_rejects_bad_repo_id(self, client) -> None:
        resp = client.post("/inspect", json={"repo_id": "a/b/c"})
        assert resp.status_code == 400


class TestTaskRoutes:
    def test_list_tasks(self, client) -> None:
        data = client.get("/tasks").json()
        assert data["tasks"] == []
        assert data["summary"]["max_concurrent"] == 2

    def test_unknown_task_is_404(self, client) -> None:
        assert client.get("/tasks/dl_nope").status_code == 404
        assert client.post("/tasks/dl_nope/cancel").status_code == 404
        assert client.post("/tasks/dl_nope/remove").status_code == 404

    def test_cancel(self, client, stub: StubManager) -> None:
        data = client.post("/tasks/dl_test0001/cancel").json()
        assert data["status"] == STATUS_CANCELLED
        assert stub.cancelled == ["dl_test0001"]

    def test_remove(self, client, stub: StubManager) -> None:
        data = client.post("/tasks/dl_test0001/remove").json()
        assert data["status"] == "removed"
        assert stub.removed == ["dl_test0001"]

    def test_clear_finished(self, client) -> None:
        assert client.post("/tasks/clear").json()["removed"] == 2


class TestLogs:
    def test_returns_lines(self, client) -> None:
        resp = client.get("/logs")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data["lines"], list)
        assert data["file"].endswith("downloader.log")

    def test_rejects_out_of_range_tail(self, client) -> None:
        assert client.get("/logs?tail=0").status_code == 422
        assert client.get("/logs?tail=99999").status_code == 422


class TestPersistenceRestore:
    def test_saved_model_dir_is_restored_on_startup(
        self, tmp_path: Path, stub, monkeypatch
    ) -> None:
        from downloader import config, server

        saved = tmp_path / "saved-models"
        saved.mkdir()
        (tmp_path / "downloader.json").write_text(
            json.dumps({KEY_MODEL_DIR: str(saved)}), encoding="utf-8"
        )
        monkeypatch.setattr(config.settings, "state_file", str(tmp_path / "downloader.json"))
        monkeypatch.setattr(config.settings, "log_file", str(tmp_path / "dl.log"))
        monkeypatch.setattr(config.settings, "model_dir", config.default_model_dir())
        monkeypatch.setattr(config.settings, "dataset_dir", config.default_dataset_dir())
        monkeypatch.setattr(config, "_env_fields", frozenset())
        monkeypatch.setattr(config, "_persisted_applied", False)

        with TestClient(server.create_app(manager=stub)) as client:
            assert client.get("/config").json()["model_dir"] == str(saved)

    def test_missing_saved_dir_falls_back_to_default(
        self, tmp_path: Path, stub, monkeypatch
    ) -> None:
        from downloader import config, server

        (tmp_path / "downloader.json").write_text(
            json.dumps({KEY_MODEL_DIR: str(tmp_path / "gone")}), encoding="utf-8"
        )
        monkeypatch.setattr(config.settings, "state_file", str(tmp_path / "downloader.json"))
        monkeypatch.setattr(config.settings, "log_file", str(tmp_path / "dl.log"))
        monkeypatch.setattr(config.settings, "model_dir", config.default_model_dir())
        monkeypatch.setattr(config, "_env_fields", frozenset())
        monkeypatch.setattr(config, "_persisted_applied", False)

        with TestClient(server.create_app(manager=stub)) as client:
            assert client.get("/config").json()["model_dir"] == config.default_model_dir()


class TestRealManagerWiring:
    def test_default_manager_is_created_and_shutdown(self, tmp_path: Path, monkeypatch) -> None:
        from downloader import config, server

        monkeypatch.setattr(config.settings, "log_file", str(tmp_path / "dl.log"))
        monkeypatch.setattr(config.settings, "state_file", str(tmp_path / "dl.json"))
        monkeypatch.setattr(config, "_persisted_applied", True)

        app = server.create_app()
        assert isinstance(app.state.manager, DownloadManager)
        assert app.state.manager.summary()["total"] == 0


@pytest.mark.parametrize("kind", ["model", "dataset"])
def test_search_uses_configured_sources_for_each_resource_kind(client, monkeypatch, kind):
    from unittest.mock import AsyncMock

    from downloader.config import settings

    probe = AsyncMock(return_value={"results": [{"id": "org/demo"}], "warnings": []})
    monkeypatch.setattr("downloader.search.search_resources", probe)
    response = client.get("/search", params={"query": "demo", "kind": kind, "limit": 3})
    assert response.is_success, response.text
    assert response.json()["results"][0]["id"] == "org/demo"
    probe.assert_awaited_once_with("demo", 3, "https://hf-mirror.com", settings.token,
                                   settings.modelscope_token, kind=kind,
                                   mirror_fallback_enabled=settings.mirror_fallback_enabled)


def test_search_hub_failure_is_visible(client, monkeypatch):
    from unittest.mock import AsyncMock

    probe = AsyncMock(return_value={
        "results": [], "warnings": ["unavailable"]*2, "unavailable": True})
    monkeypatch.setattr("downloader.search.search_resources", probe)
    response = client.get("/search", params={"query": "demo"})
    assert response.status_code == 502
    assert "不可用" in response.json()["detail"]


def test_sources_hide_missing_mirror_and_validate_selection(client, monkeypatch):
    from unittest.mock import AsyncMock

    probe = AsyncMock(side_effect=[
        {"value": "official", "available": True, "sha": "abc"},
        {"value": "modelscope", "available": False, "status": "missing"},
    ])
    monkeypatch.setattr("downloader.server.check_source", probe)
    response = client.post("/sources", json={
        "repo_id": "org/demo", "kind": "dataset", "selected_files": ["train.jsonl"],
    })
    assert response.status_code == 200
    assert [s["value"] for s in response.json()["sources"]] == ["official"]
    assert len(response.json()["checks"]) == 2
    assert [call.args[0] for call in probe.await_args_list] == ["official", "modelscope"]
    assert all(c.kwargs["selected_files"] == ["train.jsonl"] for c in probe.await_args_list)


@pytest.mark.parametrize("source", ["official", "mirror"])
def test_download_source_is_per_task_and_pins_verified_revision(client, stub, monkeypatch, source):
    from unittest.mock import AsyncMock

    from downloader.config import settings

    endpoint = "https://huggingface.co" if source == "official" else "https://hf-mirror.com"
    probe = AsyncMock(return_value={"available": True, "url": endpoint, "sha": "verified-sha"})
    monkeypatch.setattr("downloader.server.check_source", probe)
    monkeypatch.setenv("HF_ENDPOINT", "https://old-global.invalid")
    response = client.post("/download", json={
        "repo_id": "org/demo", "source": source, "selected_files": ["README.md"],
    })
    assert response.status_code == 202, response.text
    assert stub.submitted[-1]["endpoint"] == endpoint
    assert stub.submitted[-1]["revision"] == "verified-sha"
    assert settings.source == SOURCE_OFFICIAL
    import os
    assert os.environ["HF_ENDPOINT"] == "https://old-global.invalid"
    assert probe.await_args.kwargs["selected_files"] == ["README.md"]


def test_unavailable_source_cannot_start_task(client, stub, monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr("downloader.server.check_source", AsyncMock(return_value={
        "available": False, "label": "镜像", "message": "不存在",
    }))
    response = client.post("/download", json={"repo_id": "org/demo", "source": "mirror"})
    assert response.status_code == 400
    assert not stub.submitted
    assert client.post("/download", json={
        "repo_id": "org/demo", "source": "https://untrusted.invalid",
    }).status_code == 422


def test_modelscope_download_pins_manifest_and_uses_independent_token(client, stub, monkeypatch):
    from unittest.mock import AsyncMock

    from downloader.config import settings

    monkeypatch.setattr(settings, "token", "hf-secret")
    monkeypatch.setattr(settings, "modelscope_token", "ms-secret")
    probe = AsyncMock(return_value={"available": True, "url": "https://modelscope.cn",
                                   "sha": "manifest-hash", "revision": "master"})
    monkeypatch.setattr("downloader.server.check_source", probe)
    response = client.post("/download", json={"repo_id": "org/demo", "source": "modelscope",
        "selected_files": ["data.jsonl"], "expected_sha": "manifest-hash", "kind": "dataset"})
    assert response.status_code == 202, response.text
    task = stub.submitted[-1]
    assert task["token"] == "ms-secret"
    assert task["source"] == "modelscope"
    assert task["manifest_hash"] == "manifest-hash"
    assert task["revision"] == "master"
    assert task["target"].name == "modelscope--org--demo"
    assert probe.await_args.kwargs["token"] == "ms-secret"
    changed = client.post("/download", json={"repo_id": "org/demo", "source": "modelscope",
                                           "expected_sha": "stale"})
    assert changed.status_code == 409


def test_conflicting_source_not_offered_for_preview(client, monkeypatch):
    from unittest.mock import AsyncMock

    def probe(source, *args, **kwargs):
        return {"value": source, "available": True, "sha": "a"*40,
                "files": [{"path": "model.bin", "size": 10,
                           "hashes": {"sha256": ("b" if source == "modelscope" else "a")*64}}]}

    monkeypatch.setattr("downloader.server.check_source", AsyncMock(side_effect=probe))
    data = client.post("/sources", json={"repo_id": "org/demo", "reference_source": "official",
                                        "reference_sha": "a"*40}).json()
    assert {s["value"] for s in data["sources"]} == {"official"}
    assert next(c for c in data["checks"] if c["value"] == "modelscope")["status"] == "unconfirmed"
    stale = client.post("/sources", json={"repo_id": "org/demo", "reference_source": "official",
                                         "reference_sha": "stale"}).json()
    assert not stale["sources"]


def test_modelscope_token_is_masked_and_not_logged(client, monkeypatch):
    from downloader.config import settings

    monkeypatch.setattr(settings, "modelscope_token", "")
    response = client.post("/config", json={"modelscope_token": "ms-secret-test"})
    assert response.status_code == 200
    assert "ms-secret-test" not in response.text
    assert response.json()["config"]["has_modelscope_token"] is True
    assert "ms-secret-test" not in client.get("/config").text
    assert settings.modelscope_token == "ms-secret-test"


def test_mirror_fallback_is_opt_in_and_persisted(client):
    from downloader import config
    assert client.get('/config').json()['mirror_fallback_enabled'] is False
    response = client.post('/config', json={'mirror_fallback_enabled': True})
    assert response.status_code == 200
    assert config.state_store().get('mirror_fallback_enabled') is True
    config.settings.mirror_fallback_enabled = False
    config.apply_persisted(force=True)
    assert config.settings.mirror_fallback_enabled is True
    assert client.post('/config', json={'mirror_fallback_enabled': False}).is_success


def test_mirror_source_only_checked_on_failure_when_enabled(client, monkeypatch):
    from unittest.mock import AsyncMock

    from downloader.config import settings
    monkeypatch.setattr(settings, 'mirror_fallback_enabled', True)
    probe = AsyncMock(side_effect=lambda source, *a, **k: {
        'value': source, 'available': source != 'official', 'sha': 'a'*40})
    monkeypatch.setattr('downloader.server.check_source', probe)
    response = client.post('/sources', json={'repo_id': 'org/demo'})
    assert response.is_success
    assert [c.args[0] for c in probe.await_args_list] == ['official', 'modelscope', 'mirror']
    probe.reset_mock()
    probe.side_effect = lambda source, *a, **k: {'value': source, 'available': True}
    assert client.post('/sources', json={'repo_id': 'org/demo'}).is_success
    assert [c.args[0] for c in probe.await_args_list] == ['official', 'modelscope']
