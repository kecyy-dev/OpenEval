"""EngineManager 的加载状态机：进度推进、并发拒绝、停止加载。

加载走执行器线程，测试用"可控引擎"替身复现分钟级的权重读取：在
``load_model`` 里阻塞，直到测试显式 ``release()``。``create_engine`` 同样
在执行器线程里跑，因此替身必须是**同步**函数。
"""

from __future__ import annotations

import asyncio
import threading

import pytest
from llm_server.engines.base import BaseEngine, EngineResult
from llm_server.runtime import (
    STATUS_CANCELLING,
    STATUS_ERROR,
    STATUS_IDLE,
    STATUS_LOADING,
    STATUS_READY,
    STATUS_UNLOADING,
    EngineManager,
    LoadInProgressError,
    describe_load_error,
)

TIMEOUT = 5.0


@pytest.mark.asyncio
@pytest.mark.parametrize('cancel', [False, True])
async def test_generation_timeout_or_cancel_retains_actual_worker_slot(cancel):
    from llm_server.runtime import InferenceTimeoutError
    gate, entered = threading.Event(), threading.Event()

    class GatedEngine(ControllableEngine):
        def generate(self, *args, **kwargs):
            entered.set()
            if not gate.wait(5):
                raise RuntimeError('test gate timeout')
            return EngineResult(text='done')

    engine = GatedEngine()
    manager = EngineManager(engine, timeout_seconds=0.05)
    request = asyncio.create_task(manager.generate(
        [], enable_thinking=False, max_tokens=1, temperature=0, top_p=1))
    try:
        await _wait_until(entered.is_set)
        if cancel:
            request.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else InferenceTimeoutError):
            await request
        assert manager.snapshot().active_requests == 1
        assert manager._slots.locked()
        closing = asyncio.create_task(manager.close())
        await asyncio.sleep(0.02)
        assert not closing.done() and not engine.unloaded.is_set()
        gate.set()
        await asyncio.wait_for(closing, timeout=2)
        assert manager.snapshot().active_requests == 0
    finally:
        gate.set()
        await manager.close()


class ControllableEngine(BaseEngine):
    """load_model 会一直等在闸门上，直到 `release()` 被调用。"""

    def __init__(self, name: str = "Qwen3-4B", *, fail: bool = False) -> None:
        self._name = name
        self._fail = fail
        self._gate = threading.Event()
        self.unloaded = threading.Event()
        self.enter_load = threading.Event()

    def release(self) -> None:
        self._gate.set()

    def load_model(self, report=None, cancel=None) -> None:
        if report is not None:
            report("weights", 55.0, "加载模型权重")
        self.enter_load.set()
        if not self._gate.wait(timeout=TIMEOUT):
            raise TimeoutError("gate never released")
        if cancel is not None:
            cancel.raise_if_cancelled()
        if self._fail:
            raise RuntimeError("权重读取失败")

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
        return self._name

    @property
    def provider(self) -> str:
        return "test"

    @property
    def info(self) -> dict:
        return {"engine": "test"}


def loading_factory(engine: ControllableEngine):
    """替代 ``create_engine`` 的同步工厂：阻塞在闸门上直到放行。"""

    def factory(**kwargs) -> ControllableEngine:
        engine.load_model(
            report=kwargs.get("report"), cancel=kwargs.get("cancel")
        )
        return engine

    return factory


@pytest.fixture
def fake_create(monkeypatch):
    """替换 runtime 模块里的 create_engine。"""
    import llm_server.runtime as runtime_module

    def install(factory) -> None:
        monkeypatch.setattr(runtime_module, "create_engine", factory)

    return install


_managers: list[EngineManager] = []


@pytest.fixture(autouse=True)
async def _cleanup_managers():
    """每个用例结束都收尾，避免加载线程与执行器泄漏到后续用例。"""
    yield
    for manager in _managers:
        manager.cancel_load()
        try:
            await asyncio.wait_for(manager.close(), timeout=2)
        except (asyncio.TimeoutError, Exception):  # noqa: B014 - 收尾失败不影响断言
            pass
    _managers.clear()


def make_manager(engine: BaseEngine | None = None) -> EngineManager:
    manager = EngineManager(engine if engine is not None else ControllableEngine())
    _managers.append(manager)
    return manager


async def _wait_until(predicate, timeout: float = TIMEOUT) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached in time")


class TestIdleState:
    def test_noop_engine_starts_idle(self):
        from llm_server.engines import NoopEngine

        manager = make_manager(NoopEngine())
        assert manager.status == STATUS_IDLE
        assert manager.is_ready is False
        assert manager.busy is False

    def test_initial_engine_is_ready(self):
        manager = make_manager()
        assert manager.status == STATUS_READY
        assert manager.is_ready is True

    def test_runtime_state_shape(self):
        state = make_manager().runtime_state()
        assert state["status"] == STATUS_READY
        assert state["busy"] is False
        assert state["ready"] is True
        assert state["progress"]["percent"] == 0.0
        assert state["progress"]["stage"] == "queued"

    def test_invalid_limits_are_rejected(self):
        with pytest.raises(ValueError, match="Invalid engine runtime limits"):
            EngineManager(ControllableEngine(), max_concurrency=0)


class TestStartLoad:
    async def test_returns_immediately_and_reports_progress(self, fake_create):
        engine = ControllableEngine()
        fake_create(loading_factory(engine))
        manager = make_manager(ControllableEngine("old"))

        progress = await manager.start_load(backend="hf")

        assert manager.busy is True
        assert manager.status == STATUS_LOADING
        assert progress.stage == "queued"

        await _wait_until(lambda: manager.progress.stage == "weights")
        assert manager.progress.percent == 55.0

        engine.release()
        await _wait_until(lambda: not manager.busy)

    async def test_concurrent_load_is_rejected(self, fake_create):
        engine = ControllableEngine()
        fake_create(loading_factory(engine))
        manager = make_manager()

        await manager.start_load(backend="hf")
        with pytest.raises(LoadInProgressError):
            await manager.start_load(backend="hf")

        engine.release()
        await _wait_until(lambda: not manager.busy)

    async def test_old_engine_is_unloaded_first(self, fake_create):
        old = ControllableEngine("old")
        engine = ControllableEngine()
        fake_create(loading_factory(engine))
        manager = make_manager(old)

        await manager.start_load(backend="hf")
        await _wait_until(lambda: old.unloaded.is_set())
        await _wait_until(lambda: engine.enter_load.is_set())

        engine.release()
        await _wait_until(lambda: not manager.busy)

    async def test_engine_is_swapped_on_success(self, fake_create):
        engine = ControllableEngine("Qwen3-4B")
        fake_create(loading_factory(engine))
        manager = make_manager(ControllableEngine("old"))

        await manager.start_load(backend="hf")
        engine.release()
        await _wait_until(lambda: not manager.busy)

        assert manager.model_name == "Qwen3-4B"
        assert manager.status == STATUS_READY
        assert manager.progress.stage == "ready"
        assert manager.progress.percent == 100.0

    async def test_inference_is_rejected_while_loading(self, fake_create):
        engine = ControllableEngine()
        fake_create(loading_factory(engine))
        manager = make_manager()

        await manager.start_load(backend="hf")
        await _wait_until(lambda: manager.progress.stage == "weights")

        with pytest.raises(RuntimeError, match="No model loaded"):
            await manager.generate(
                [{"role": "user", "content": "hi"}],
                enable_thinking=False,
                max_tokens=None,
                temperature=None,
                top_p=None,
            )

        engine.release()
        await _wait_until(lambda: not manager.busy)


class TestStopLoading:
    async def test_unload_stops_an_in_flight_load(self, fake_create):
        engine = ControllableEngine()
        fake_create(loading_factory(engine))
        manager = make_manager(ControllableEngine("old"))

        await manager.start_load(backend="hf")
        await _wait_until(lambda: engine.enter_load.is_set())

        action = await manager.unload_model()
        assert action == "cancelling"
        assert manager.status == STATUS_CANCELLING

        engine.release()
        await _wait_until(lambda: not manager.busy)

        assert manager.model_name == ""
        assert manager.status == STATUS_IDLE
        assert manager.progress.cancelled is True

    async def test_weights_loaded_after_stop_are_released(self, fake_create):
        """取消发生在不可中断的读取之后：引擎已返回，必须显式卸载再丢弃。"""
        engine = ControllableEngine()
        calls: list[str] = []
        original_unload = engine.unload

        def tracking_unload() -> None:
            calls.append("unload")
            original_unload()

        engine.unload = tracking_unload  # type: ignore[method-assign]

        def factory(**kwargs) -> ControllableEngine:
            # 不检查取消：模拟 from_pretrained 无法中断
            engine.load_model(report=kwargs.get("report"), cancel=None)
            return engine

        fake_create(factory)
        manager = make_manager(ControllableEngine("old"))

        await manager.start_load(backend="hf")
        await _wait_until(lambda: engine.enter_load.is_set())
        await manager.unload_model()
        engine.release()
        await _wait_until(lambda: not manager.busy)

        assert calls == ["unload"]
        assert engine.unloaded.is_set()
        assert manager.status == STATUS_IDLE

    async def test_stop_before_weights_avoids_loading(self, fake_create):
        calls: list[str] = []

        def factory(**_kwargs) -> ControllableEngine:
            calls.append("create")
            return ControllableEngine()

        fake_create(factory)
        manager = make_manager(ControllableEngine("old"))

        await manager.start_load(backend="hf")
        assert await manager.unload_model() == "cancelling"
        await _wait_until(lambda: not manager.busy)

        assert calls == []
        assert manager.status == STATUS_IDLE
        assert manager.progress.cancelled is True

    async def test_cancel_is_noop_when_idle(self):
        assert make_manager().cancel_load() is False

    async def test_progress_reports_pending_release(self, fake_create):
        engine = ControllableEngine()
        fake_create(loading_factory(engine))
        manager = make_manager()

        await manager.start_load(backend="hf")
        await _wait_until(lambda: manager.progress.stage == "weights")
        assert manager.cancel_load() is True

        assert manager.progress.stage == "cancelling"
        assert "释放" in manager.progress.message

        engine.release()
        await _wait_until(lambda: not manager.busy)

    async def test_stopped_load_can_be_restarted(self, fake_create):
        first = ControllableEngine("first")
        fake_create(loading_factory(first))
        manager = make_manager(ControllableEngine("old"))

        await manager.start_load(backend="hf")
        await _wait_until(lambda: first.enter_load.is_set())
        await manager.unload_model()
        first.release()
        await _wait_until(lambda: not manager.busy)

        second = ControllableEngine("second")
        fake_create(loading_factory(second))
        await manager.start_load(backend="hf")
        second.release()
        await _wait_until(lambda: not manager.busy)

        assert manager.model_name == "second"
        assert manager.status == STATUS_READY


class TestFailedLoad:
    async def test_failure_is_recorded_and_engine_cleared(self, fake_create):
        def factory(**_kwargs):
            raise RuntimeError("CUDA out of memory")

        fake_create(factory)
        manager = make_manager(ControllableEngine("old"))

        await manager.start_load(backend="hf")
        await _wait_until(lambda: not manager.busy)

        state = manager.runtime_state()
        assert state["status"] == STATUS_ERROR
        assert state["error"] == "CUDA out of memory"
        assert state["progress"]["stage"] == "failed"
        assert "CUDA out of memory" in state["progress"]["message"]
        assert state["model"] == ""

    async def test_commitment_limit_is_translated(self, fake_create):
        """os error 1455 常被误读成显存不足，必须给出可操作提示。"""
        error = OSError(1455, "页面文件太小，无法完成操作。")
        error.winerror = 1455  # type: ignore[attr-defined]

        def factory(**_kwargs):
            raise error

        fake_create(factory)
        manager = make_manager(ControllableEngine("old"))

        await manager.start_load(backend="hf")
        await _wait_until(lambda: not manager.busy)

        state = manager.runtime_state()
        assert "提交额度不足" in state["error"]
        assert "不是显存不足" in state["error"]
        assert "虚拟内存" in state["error"]
        assert state["progress"]["error"] == state["error"]

    async def test_load_failure_unloads_partial_engine(self, fake_create):
        engine = ControllableEngine(fail=True)
        fake_create(loading_factory(engine))
        manager = make_manager(ControllableEngine("old"))

        await manager.start_load(backend="hf")
        engine.release()
        await _wait_until(lambda: not manager.busy)

        assert manager.status == STATUS_ERROR
        assert "权重读取失败" in manager.runtime_state()["error"]

    async def test_empty_engine_is_reported_as_missing_weights(self, fake_create):
        from llm_server.engines import NoopEngine

        fake_create(lambda **_kwargs: NoopEngine())
        manager = make_manager(ControllableEngine("old"))

        await manager.start_load(backend="hf")
        await _wait_until(lambda: not manager.busy)

        assert manager.status == STATUS_IDLE
        assert "未发现可用权重" in manager.progress.message


class TestUnload:
    async def test_unload_releases_and_marks_idle(self):
        engine = ControllableEngine()
        manager = make_manager(engine)

        assert await manager.unload_model() == "unloaded"
        assert engine.unloaded.is_set()
        assert manager.status == STATUS_IDLE
        assert manager.model_name == ""
        assert manager.progress.stage == "unloaded"

    async def test_unload_survives_engine_failure(self):
        class BrokenEngine(ControllableEngine):
            def unload(self) -> None:
                raise RuntimeError("boom")

        manager = make_manager(BrokenEngine())
        assert await manager.unload_model() == "unloaded"
        assert manager.status == STATUS_IDLE

    async def test_unloading_status_is_observable(self):
        gate = threading.Event()
        engine = ControllableEngine()

        def unload() -> None:
            if not gate.wait(timeout=TIMEOUT):
                raise TimeoutError("unload gate never released")
            engine.unloaded.set()

        engine.unload = unload
        manager = make_manager(engine)
        task = asyncio.create_task(manager.unload_model())
        try:
            await _wait_until(lambda: manager.status == STATUS_UNLOADING)
            assert not task.done()
        finally:
            gate.set()
            await task
        assert task.result() == "unloaded"


class TestDescribeLoadError:
    def test_passes_through_ordinary_messages(self):
        assert describe_load_error(ValueError("目录不存在")) == "目录不存在"

    def test_maps_windows_commitment_limit(self):
        error = OSError(1455, "页面文件太小，无法完成操作。")
        error.winerror = 1455  # type: ignore[attr-defined]
        hint = describe_load_error(error)
        assert "提交额度不足" in hint
        assert "页面文件太小" not in hint
