from __future__ import annotations

import json
import os

import pytest
from fastapi.testclient import TestClient
from llm_server.engines import (
    ModelDirError,
    discover_models,
    init_model_registry,
    model_dir_state,
    preview_model_dir,
    set_model_dir,
)


@pytest.fixture
def model_dir(tmp_path):
    """构造一个与本机无关的模型目录。"""
    for name in ("Qwen3-4B", "LongCat-AudioDiT-3.5B-bf16"):
        weights = tmp_path / name / "nested"
        weights.mkdir(parents=True)
        (weights / "model-00001-of-00002.safetensors").write_bytes(b"")
    (tmp_path / "not-a-model").mkdir()
    return tmp_path


@pytest.fixture
def real_world_model_dir(tmp_path):
    """复刻本地权重目录的排布：config/tokenizer/分片权重 + HF 下载缓存目录。"""
    model = tmp_path / "Qwen3-4B"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}),
        encoding="utf-8",
    )
    (model / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model / "model-00001-of-00003.safetensors").write_bytes(b"weights")
    (model / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (model / ".cache" / "huggingface" / "download").mkdir(parents=True)
    # HF 缓存结构里 blobs / manifests / tmp 都不是模型目录
    for name in ("blobs", "manifests", "tmp"):
        (tmp_path / name).mkdir()
    return tmp_path


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    """把 settings 与持久化文件都指向临时目录，避免污染真实环境。"""
    from llm_server import config

    monkeypatch.setattr(config.settings, "state_file", str(tmp_path / "state.json"))
    monkeypatch.setattr(config, "_persisted_applied", True)
    return config


class TestDiscoverModels:
    def test_discovers_dirs_with_safetensors(self, model_dir):
        models = discover_models(str(model_dir))
        assert sorted(m["name"] for m in models) == [
            "LongCat-AudioDiT-3.5B-bf16",
            "Qwen3-4B",
        ]
        assert all(m["valid"] for m in models)

    def test_nested_weights_are_found(self, model_dir):
        models = {m["name"]: m["path"] for m in discover_models(str(model_dir))}
        assert models["Qwen3-4B"].endswith("Qwen3-4B")

    def test_dirs_without_weights_are_skipped(self, model_dir):
        names = [m["name"] for m in discover_models(str(model_dir))]
        assert "not-a-model" not in names

    def test_missing_directory_returns_empty(self, tmp_path):
        assert discover_models(str(tmp_path / "nope")) == []

    def test_blank_directory_returns_empty(self):
        assert discover_models("") == []


class TestDiscoveryMetadata:
    def test_flat_huggingface_layout_is_discovered(self, real_world_model_dir):
        models = discover_models(str(real_world_model_dir))
        assert [m["name"] for m in models] == ["Qwen3-4B"]

    def test_metadata_is_enriched(self, real_world_model_dir):
        model = discover_models(str(real_world_model_dir))[0]
        assert model["model_type"] == "qwen3"
        assert model["architectures"] == ["Qwen3ForCausalLM"]
        assert model["has_tokenizer"] is True
        assert model["formats"] == ["HuggingFace", "Safetensors"]
        assert model["path"].endswith("Qwen3-4B")

    def test_hf_cache_siblings_are_not_models(self, real_world_model_dir):
        names = [m["name"] for m in discover_models(str(real_world_model_dir))]
        assert names == ["Qwen3-4B"]

    def test_broken_config_json_does_not_hide_the_model(self, real_world_model_dir):
        (real_world_model_dir / "Qwen3-4B" / "config.json").write_text(
            "not-json", encoding="utf-8"
        )
        model = discover_models(str(real_world_model_dir))[0]
        assert model["model_type"] == ""
        assert model["has_tokenizer"] is True

    def test_missing_tokenizer_is_reported(self, model_dir):
        model = next(m for m in discover_models(str(model_dir)) if m["name"] == "Qwen3-4B")
        assert model["has_tokenizer"] is False
        assert model["formats"] == ["Safetensors"]

    def test_hidden_directories_are_skipped(self, tmp_path):
        hidden = tmp_path / ".hidden-model"
        hidden.mkdir()
        (hidden / "model.safetensors").write_bytes(b"")
        assert discover_models(str(tmp_path)) == []


class TestModelDirState:
    def test_default_directory_is_the_project_models_dir(self):
        from llm_server.config import default_model_dir

        assert default_model_dir().endswith("models")
        assert os.path.isabs(default_model_dir())

    def test_set_model_dir_persists_for_next_start(self, isolated_config, real_world_model_dir):
        state = set_model_dir(str(real_world_model_dir))

        assert state["directory"] == str(real_world_model_dir)
        assert state["count"] == 1
        assert state["persisted"] == str(real_world_model_dir)
        assert isolated_config.state_store().get("model_dir") == str(real_world_model_dir)

    def test_persisted_dir_is_restored_on_next_start(
        self, isolated_config, real_world_model_dir
    ):
        set_model_dir(str(real_world_model_dir))
        isolated_config.settings.model_dir = isolated_config.default_model_dir()

        restored = isolated_config.apply_persisted_model_dir(force=True)

        assert restored == str(real_world_model_dir)
        assert isolated_config.settings.model_dir == str(real_world_model_dir)

    def test_missing_persisted_dir_is_ignored(self, isolated_config, tmp_path):
        gone = tmp_path / "gone"
        isolated_config.state_store().set("model_dir", str(gone))
        isolated_config.settings.model_dir = isolated_config.default_model_dir()

        assert isolated_config.apply_persisted_model_dir(force=True) is None
        assert isolated_config.settings.model_dir == isolated_config.default_model_dir()

    def test_env_var_pins_over_persisted_value(
        self, isolated_config, real_world_model_dir, monkeypatch
    ):
        set_model_dir(str(real_world_model_dir))
        isolated_config.settings.model_dir = isolated_config.default_model_dir()
        monkeypatch.setattr(isolated_config, "_env_fields", frozenset({"model_dir"}))

        assert isolated_config.apply_persisted_model_dir(force=True) is None

    def test_explicit_model_dir_is_not_overwritten(
        self, isolated_config, real_world_model_dir
    ):
        set_model_dir(str(real_world_model_dir))
        other = real_world_model_dir.parent / "elsewhere"
        other.mkdir()
        isolated_config.settings.model_dir = str(other)

        assert isolated_config.apply_persisted_model_dir(force=True) is None
        assert isolated_config.settings.model_dir == str(other)

    def test_state_reports_default_markers(self, isolated_config):
        isolated_config.settings.model_dir = isolated_config.default_model_dir()
        init_model_registry()

        state = model_dir_state()
        assert state["is_default"] is True
        assert state["directory"] == state["default"]
        assert state["models"] == []

    def test_non_default_directory_is_flagged(self, isolated_config, real_world_model_dir):
        set_model_dir(str(real_world_model_dir))
        state = model_dir_state()
        assert state["is_default"] is False


class TestPreviewModelDir:
    def test_preview_does_not_change_current_dir(
        self, isolated_config, real_world_model_dir
    ):
        before = isolated_config.settings.model_dir
        preview = preview_model_dir(str(real_world_model_dir))

        assert preview["count"] == 1
        assert isolated_config.settings.model_dir == before
        assert isolated_config.state_store().get("model_dir") is None

    def test_missing_directory_raises(self, tmp_path):
        with pytest.raises(ModelDirError, match="模型目录不存在"):
            preview_model_dir(str(tmp_path / "nope"))

    def test_file_path_is_rejected(self, tmp_path):
        target = tmp_path / "weights.bin"
        target.write_bytes(b"x")
        with pytest.raises(ModelDirError):
            preview_model_dir(str(target))

    def test_blank_directory_is_rejected(self):
        with pytest.raises(ModelDirError, match="不能为空"):
            preview_model_dir("   ")

    def test_blank_directory_is_rejected_on_set(self):
        with pytest.raises(ModelDirError, match="不能为空"):
            set_model_dir("")


class TestModelsAPIWithDiscovered:
    @pytest.fixture
    def mock_engine(self):
        from unittest.mock import MagicMock

        from llm_server.engines.base import EngineResult

        engine = MagicMock()
        engine.model_name = "Qwen3-4B"
        engine.provider = "huggingface"
        engine.info = {
            "provider": "huggingface",
            "model_name": "Qwen3-4B",
            "model_path": "/tmp/Qwen3-4B",
            "engine": "mock",
            "device": "cpu",
        }
        engine.generate.return_value = EngineResult(
            text="Hello",
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            finish_reason="stop",
        )
        return engine

    @pytest.fixture
    def client(self, mock_engine, tmp_path, model_dir):
        from llm_server.config import settings

        previous_dir = settings.model_dir
        previous_state = settings.state_file
        settings.log_file = str(tmp_path / "server.log")
        settings.model_dir = str(model_dir)
        settings.state_file = str(tmp_path / "state.json")
        try:
            from llm_server.server import create_app

            app = create_app(initial_engine=mock_engine)
            with TestClient(app) as c:
                yield c
        finally:
            settings.model_dir = previous_dir
            settings.state_file = previous_state

    def test_v1_models_returns_discovered(self, client):
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        ids = [m["id"] for m in data["data"]]
        assert "Qwen3-4B" in ids
        assert "LongCat-AudioDiT-3.5B-bf16" in ids
        loaded = [m for m in data["data"] if m.get("loaded")]
        assert [m["id"] for m in loaded] == ["Qwen3-4B"]


class TestVllmPlatformGuard:
    def test_windows_disables_vllm_even_when_importable(self, monkeypatch):
        import llm_server.engines as engines

        monkeypatch.setattr(engines.sys, "platform", "win32")
        capabilities = engines.backend_capabilities()
        assert capabilities["vllm_available"] is False
        assert "vllm" not in capabilities["supported_backends"]
