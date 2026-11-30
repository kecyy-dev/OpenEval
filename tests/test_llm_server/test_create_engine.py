"""``create_engine`` 的职责：解析后端 → 回报进度 → 响应取消 → 失败清理。"""

from __future__ import annotations

import threading

import pytest
from llm_server.engines import create_engine
from llm_server.engines.base import BaseEngine, EngineResult, NoopEngine
from llm_server.progress import (
    STAGE_DISCOVER,
    STAGE_ENGINE,
    STAGE_WEIGHTS,
    CancelToken,
    LoadCancelledError,
)


class StubEngine(BaseEngine):
    def __init__(self, *, cancel_during_load: bool = False, fail: bool = False) -> None:
        self.cancel_during_load = cancel_during_load
        self.fail = fail
        self.loaded = False
        self.unloaded = threading.Event()

    def load_model(self, report=None, cancel=None) -> None:
        if report is not None:
            report(STAGE_WEIGHTS, 60.0, "加载模型权重")
        if self.cancel_during_load and cancel is not None:
            cancel.cancel()
            cancel.raise_if_cancelled()
        if self.fail:
            raise RuntimeError("引擎初始化失败")
        self.loaded = True

    def build_prompt(self, messages, enable_thinking: bool = True) -> str:
        return "prompt"

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> EngineResult:
        return EngineResult(text="ok")

    def unload(self) -> None:
        self.unloaded.set()

    @property
    def model_name(self) -> str:
        return "Qwen3-4B" if self.loaded else ""

    @property
    def provider(self) -> str:
        return "stub"


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    """指向一个含权重分片的临时目录，并隔离持久化状态。"""
    from llm_server import config

    model = tmp_path / "Qwen3-4B"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(config.settings, "model_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "model_name", "Qwen3-4B")
    monkeypatch.setattr(config.settings, "model_path", None)
    monkeypatch.setattr(config.settings, "state_file", str(tmp_path / "state.json"))
    return tmp_path


def _patch_hf(monkeypatch, stub: StubEngine) -> None:
    monkeypatch.setattr("llm_server.engines.hf_engine.HFEngine", lambda: stub)


class TestCreateEngine:
    def test_reports_progress_in_order(self, monkeypatch, model_dir):
        stub = StubEngine()
        _patch_hf(monkeypatch, stub)
        events: list[tuple[str, float]] = []

        create_engine("hf", report=lambda s, p, _m: events.append((s, p)))

        assert [stage for stage, _ in events] == [STAGE_DISCOVER, STAGE_ENGINE, STAGE_WEIGHTS]
        assert [pct for _, pct in events] == sorted(pct for _, pct in events)

    def test_backs_engine_when_no_reporter(self, monkeypatch, model_dir):
        stub = StubEngine()
        _patch_hf(monkeypatch, stub)

        engine = create_engine("hf")

        assert engine.loaded is True
        assert engine.provider == "stub"

    def test_empty_model_dir_yields_noop_engine(self, monkeypatch, tmp_path):
        from llm_server import config

        monkeypatch.setattr(config.settings, "model_dir", str(tmp_path))
        stub = StubEngine()
        _patch_hf(monkeypatch, stub)

        assert isinstance(create_engine("hf"), NoopEngine)

    def test_unknown_backend_is_rejected(self, model_dir):
        with pytest.raises(ValueError, match="Unknown backend"):
            create_engine("mystery")

    def test_vllm_is_rejected_on_windows(self, monkeypatch, model_dir):
        import llm_server.engines as engines

        monkeypatch.setattr(engines.sys, "platform", "win32")
        with pytest.raises(RuntimeError, match="不支持原生 Windows"):
            create_engine("vllm")

    def test_model_path_is_backfilled_from_discovery(self, monkeypatch, model_dir):
        from llm_server import config

        stub = StubEngine()
        _patch_hf(monkeypatch, stub)

        create_engine("hf")

        assert config.settings.model_path == str(model_dir / "Qwen3-4B")


class TestCancellation:
    def test_pre_cancelled_token_aborts_before_discovery(self, monkeypatch, model_dir):
        stub = StubEngine()
        _patch_hf(monkeypatch, stub)
        token = CancelToken()
        token.cancel()

        with pytest.raises(LoadCancelledError):
            create_engine("hf", cancel=token)
        assert stub.loaded is False

    def test_cancelled_during_load_unloads_engine(self, monkeypatch, model_dir):
        """取消发生在引擎内部：必须先卸载（权重可能已进显存）再上抛。"""
        stub = StubEngine(cancel_during_load=True)
        _patch_hf(monkeypatch, stub)

        with pytest.raises(LoadCancelledError):
            create_engine("hf", cancel=CancelToken())

        assert stub.unloaded.is_set()
        assert stub.loaded is False

    def test_default_token_allows_load(self, monkeypatch, model_dir):
        stub = StubEngine()
        _patch_hf(monkeypatch, stub)

        assert create_engine("hf").loaded is True


class TestBackendResolution:
    def test_auto_falls_back_to_lm_eval(self, monkeypatch, model_dir):
        import llm_server.engines as engines

        monkeypatch.setattr(engines, "_current_backend", None)
        stub = StubEngine()
        monkeypatch.setattr("llm_server.engines.hf_engine.LMEvalHFEngine", lambda: stub)

        create_engine("auto")

        assert stub.loaded is True
        assert engines._current_backend == "lm_eval"

    def test_auto_reuses_previous_backend(self, monkeypatch, model_dir):
        import llm_server.engines as engines

        monkeypatch.setattr(engines, "_current_backend", "hf")
        stub = StubEngine()
        _patch_hf(monkeypatch, stub)

        create_engine("auto")

        assert stub.loaded is True
        assert engines._current_backend == "hf"

    def test_missing_model_falls_back_to_first_discovered(self, monkeypatch, model_dir):
        from llm_server import config

        config.settings.model_name = "not-installed"
        stub = StubEngine()
        _patch_hf(monkeypatch, stub)

        create_engine("hf")

        assert config.settings.model_name == "Qwen3-4B"
        assert stub.loaded is True
