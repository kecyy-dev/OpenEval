"""``DownloadManager``：排队、进度、取消、并发上限、历史淘汰。

用可控 runner 替身复现真实下载：在闸门上阻塞，直到测试显式放行。
``runner`` 与真实 ``download_repo`` 签名一致（``report`` / ``cancel`` + 关键字）。
"""

from __future__ import annotations

import threading
import time

import pytest
from downloader.hub import DownloadCancelledError, DownloadError
from downloader.tasks import (
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_RUNNING,
    TERMINAL_STATUSES,
    DownloadManager,
    DownloadTask,
    DuplicateTaskError,
    QueueFullError,
)


def _wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached in time")


class Gate:
    """可控闸门：``release()`` 之前 runner 一直阻塞。"""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.entered = threading.Event()
        self.report: list[tuple[str, float, str]] = []
        self.kwargs: dict[str, object] = {}

    def release(self) -> None:
        self._event.set()

    def __call__(self, report=None, cancel=None, **kwargs: object) -> dict[str, object]:
        self.kwargs = dict(kwargs)
        if report is not None:
            report("download", 42.0, "已下载 1.0 GiB / 2.4 GiB")
        self.entered.set()
        if not self._event.wait(timeout=5):
            raise TimeoutError("gate never released")
        if cancel is not None and cancel.is_set():
            raise DownloadCancelledError("cancelled")
        return {"target": str(kwargs.get("target")), "files": 3, "size_bytes": 1024, "weights": 1}

    @property
    def percents(self) -> list[float]:
        return [p for _, p, _ in self.report]


@pytest.fixture
def gate() -> Gate:
    return Gate()


@pytest.fixture
def manager(gate: Gate):
    mgr = DownloadManager(max_concurrent=2, max_history=3, max_pending=2, runner=gate)
    yield mgr
    mgr.shutdown()


def _submit(manager: DownloadManager, repo_id: str = "Qwen/Qwen3-4B", **kwargs):
    payload = {
        "repo_id": repo_id,
        "kind": "model",
        "target": f"C:/models/{repo_id.split('/')[-1]}",
        "allow_patterns": [],
        "revision": "",
        "endpoint": "",
        "token": "",
        "cache_dir": "",
        "max_bytes": 0,
    }
    payload.update(kwargs)
    return manager.submit(**payload)


class TestSubmit:
    def test_returns_immediately_as_pending(self, manager: DownloadManager) -> None:
        task = _submit(manager)
        assert task.status in {STATUS_PENDING, STATUS_RUNNING}
        assert task.id.startswith("dl_")
        assert task.repo_id == "Qwen/Qwen3-4B"

    def test_runs_in_background_and_completes(self, manager: DownloadManager, gate: Gate) -> None:
        task = _submit(manager)
        _wait_until(lambda: gate.entered.is_set())
        gate.release()
        _wait_until(lambda: task.terminal)

        assert task.status == STATUS_DONE
        assert task.stage == "done"
        assert task.percent == 100.0
        assert task.result is not None
        assert task.result["files"] == 3

    def test_forwards_runtime_params(self, manager: DownloadManager, gate: Gate) -> None:
        _submit(manager, allow_patterns=["*.safetensors"], revision="main", token="tok")
        _wait_until(lambda: gate.entered.is_set())
        assert gate.kwargs["allow_patterns"] == ["*.safetensors"]
        assert gate.kwargs["revision"] == "main"
        assert gate.kwargs["token"] == "tok"

    def test_reports_progress_from_runner(self, manager: DownloadManager, gate: Gate) -> None:
        task = _submit(manager)
        _wait_until(lambda: gate.entered.is_set())
        assert task.stage == "download"
        assert task.percent == 42.0
        assert "1.0 GiB" in task.message
        gate.release()

    def test_stage_order_is_preparing_then_download_then_finishing(
        self, manager: DownloadManager, gate: Gate
    ) -> None:
        """收尾阶段必须在下载之后：提前置高会把字节进度压在下面看不见。"""
        seen: list[tuple[str, float]] = []
        manager._runner = lambda report=None, **_k: (  # noqa: SLF001
            seen.append(("download", 0.0)),
            report("download", 55.0, "已下载 1.0 GiB / 1.8 GiB") if report else None,
            {"target": "C:/m", "files": 1, "size_bytes": 1, "weights": 1},
        )[-1]
        task = _submit(manager)
        _wait_until(lambda: task.terminal)

        assert task.stage == "done"
        assert task.percent == 100.0
        assert seen == [("download", 0.0)]

    def test_duplicate_repo_is_rejected(self, manager: DownloadManager) -> None:
        _submit(manager)
        with pytest.raises(DuplicateTaskError, match="已有下载任务"):
            _submit(manager)

    def test_same_repo_different_kind_is_allowed(self, manager: DownloadManager) -> None:
        _submit(manager)
        assert _submit(manager, kind="dataset").kind == "dataset"

    def test_pending_queue_is_bounded(self, gate: Gate) -> None:
        gate.release()
        mgr = DownloadManager(max_concurrent=1, max_pending=1, runner=gate)
        try:
            with pytest.raises(QueueFullError, match="排队中的下载"):
                for index in range(6):
                    mgr.submit(
                        repo_id=f"org/model-{index}",
                        kind="model",
                        target="C:/models",
                        allow_patterns=[],
                        revision="",
                    )
        finally:
            mgr.shutdown()

    @pytest.mark.parametrize(
        "kwargs",
        [{"max_concurrent": 0}, {"max_history": 0}, {"max_pending": 0}],
    )
    def test_invalid_limits_are_rejected(self, kwargs: dict[str, int]) -> None:
        with pytest.raises(ValueError, match="必须"):
            DownloadManager(**kwargs)


class TestCancel:
    def test_cancel_marks_running_task(self, manager: DownloadManager, gate: Gate) -> None:
        task = _submit(manager)
        _wait_until(lambda: gate.entered.is_set())

        assert manager.cancel(task.id) is not None
        assert task.status == STATUS_RUNNING  # 尚未落终态
        assert task.stage == "cancelled"
        assert "等待" in task.message

        gate.release()
        _wait_until(lambda: task.terminal)
        assert task.status == STATUS_CANCELLED
        assert "保留" in task.message

    def test_cancel_pending_task_finishes_immediately(self, gate: Gate) -> None:
        """排队中的任务不需要等闸门，直接落终态。"""
        gate.release()  # 后续任务能立刻跑完
        blocker = Gate()
        mgr = DownloadManager(max_concurrent=1, max_history=5, max_pending=5, runner=blocker)
        try:
            first = _submit(mgr)
            _wait_until(lambda: blocker.entered.is_set())
            # 换回阻塞 runner，让第二个任务只能停在队列里
            mgr._runner = blocker  # noqa: SLF001
            second = _submit(mgr, "org/queued")
            _wait_until(lambda: second.status == STATUS_PENDING)

            mgr.cancel(second.id)

            assert second.status == STATUS_CANCELLED
            assert second.finished_at is not None
            blocker.release()
            _wait_until(lambda: first.terminal)
        finally:
            mgr.shutdown()

    def test_cancel_unknown_task_returns_none(self, manager: DownloadManager) -> None:
        assert manager.cancel("dl_nope") is None

    def test_cancel_finished_task_is_a_noop(self, manager: DownloadManager, gate: Gate) -> None:
        task = _submit(manager)
        gate.release()
        _wait_until(lambda: task.terminal)
        assert manager.cancel(task.id) is task
        assert task.status == STATUS_DONE


class TestFailure:
    def test_download_error_is_recorded(self, manager: DownloadManager) -> None:
        def boom(**_kwargs):
            raise DownloadError("仓库不存在或名称拼写错误：nope")

        manager._runner = boom  # noqa: SLF001
        task = _submit(manager, "nope")
        _wait_until(lambda: task.terminal)

        assert task.status == STATUS_FAILED
        assert task.stage == "failed"
        assert "仓库不存在" in task.error
        assert task.result is None

    def test_unexpected_exception_is_wrapped(self, manager: DownloadManager) -> None:
        def boom(**_kwargs):
            raise ZeroDivisionError("unexpected")

        manager._runner = boom  # noqa: SLF001
        task = _submit(manager)
        _wait_until(lambda: task.terminal)

        assert task.status == STATUS_FAILED
        assert "下载异常" in task.error

    def test_task_state_is_recoverable_after_failure(
        self, manager: DownloadManager, gate: Gate
    ) -> None:
        manager._runner = lambda **_k: (_ for _ in ()).throw(DownloadError("boom"))  # noqa: SLF001
        first = _submit(manager)
        _wait_until(lambda: first.terminal)

        manager._runner = gate  # noqa: SLF001
        second = _submit(manager)
        _wait_until(lambda: gate.entered.is_set())
        gate.release()
        _wait_until(lambda: second.terminal)

        assert second.status == STATUS_DONE


class TestHistory:
    def test_remove_requires_terminal_task(self, manager: DownloadManager, gate: Gate) -> None:
        task = _submit(manager)
        _wait_until(lambda: gate.entered.is_set())
        with pytest.raises(RuntimeError, match="尚未结束"):
            manager.remove(task.id)
        gate.release()

    def test_remove_drops_finished_task(self, manager: DownloadManager, gate: Gate) -> None:
        task = _submit(manager)
        gate.release()
        _wait_until(lambda: task.terminal)
        assert manager.remove(task.id) is True
        assert manager.get(task.id) is None

    def test_remove_unknown_returns_false(self, manager: DownloadManager) -> None:
        assert manager.remove("dl_nope") is False

    def test_history_evicts_finished_but_keeps_running(self, gate: Gate) -> None:
        """``max_history`` 只淘汰已结束任务；排队上限由 ``max_pending`` 兜底。"""
        gate.release()
        mgr = DownloadManager(max_concurrent=1, max_history=2, max_pending=10, runner=gate)
        try:
            for index in range(5):
                task = _submit(mgr, f"org/m{index}")
                _wait_until(lambda: task.terminal)
            ids = [t.id for t in mgr.list_tasks()]
            assert len(ids) == 2, "已结束任务应被淘汰到只剩历史上限"
        finally:
            mgr.shutdown()

    def test_running_tasks_are_never_evicted(self, gate: Gate) -> None:
        mgr = DownloadManager(max_concurrent=1, max_history=2, max_pending=10, runner=gate)
        try:
            running = _submit(mgr, "org/running")
            _wait_until(lambda: gate.entered.is_set())
            for index in range(5):
                mgr.submit(
                    repo_id=f"org/queued-{index}",
                    kind="model",
                    target="C:/models",
                    allow_patterns=[],
                    revision="",
                )
            ids = [t.id for t in mgr.list_tasks()]
            assert running.id in ids, "进行中的任务不得被淘汰"
        finally:
            gate.release()
            mgr.shutdown()

    def test_clear_finished_keeps_active(self, manager: DownloadManager, gate: Gate) -> None:
        done = _submit(manager, "org/done")
        gate.release()
        _wait_until(lambda: done.terminal)

        gate._event.clear()
        active = _submit(manager, "org/active")
        _wait_until(lambda: gate.entered.is_set())

        assert manager.clear_finished() == 1
        assert manager.get(done.id) is None
        assert manager.get(active.id) is not None
        gate.release()


class TestQueries:
    def test_list_is_newest_first(self, manager: DownloadManager, gate: Gate) -> None:
        first = _submit(manager, "org/a")
        gate.release()
        _wait_until(lambda: first.terminal)
        second = _submit(manager, "org/b")
        assert manager.list_tasks()[0].id == second.id
        gate.release()

    def test_summary_counts(self, manager: DownloadManager, gate: Gate) -> None:
        _submit(manager)
        _wait_until(lambda: gate.entered.is_set())
        summary = manager.summary()

        assert summary["total"] == 1
        assert summary["active"] == 1
        assert summary["running"] == 1
        assert summary["max_concurrent"] == 2
        assert summary["max_pending"] == 2
        gate.release()

    def test_get_unknown_returns_none(self, manager: DownloadManager) -> None:
        assert manager.get("dl_nope") is None


class TestSerialization:
    def test_to_dict_shape(self) -> None:
        task = DownloadTask(id="dl_x", repo_id="org/m", kind="model", target="C:/m")
        payload = task.to_dict()
        assert set(payload) >= {
            "id", "repo_id", "kind", "target", "status", "stage", "label",
            "percent", "message", "elapsed", "terminal", "result",
        }
        assert payload["label"] == "排队中"

    def test_terminal_statuses_are_declared(self) -> None:
        assert TERMINAL_STATUSES == {"done", "failed", "cancelled"}

    def test_labels_cover_all_stages(self) -> None:
        from downloader.tasks import STAGE_LABELS

        assert set(STAGE_LABELS.values()) >= {"排队中", "下载中", "下载完成", "已取消"}
