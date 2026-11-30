"""下载任务管理：后台执行、阶段进度、取消、并发上限、历史淘汰。

与模型加载的状态机同构：一个仓库一个任务，任务在执行器线程里跑（下载是
阻塞 IO），进度经 ``/downloads/tasks/{id}`` 轮询，取消靠线程安全的 Event。
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .hub import DownloadCancelledError, DownloadError, download_repo

logger = logging.getLogger("downloader.tasks")

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"

TERMINAL_STATUSES = frozenset({STATUS_DONE, STATUS_FAILED, STATUS_CANCELLED})

STAGE_QUEUED = "queued"
STAGE_PREPARING = "preparing"
STAGE_DOWNLOAD = "download"
STAGE_FINISHING = "finishing"
STAGE_DONE = "done"
STAGE_CANCELLED = "cancelled"
STAGE_FAILED = "failed"

STAGE_LABELS: dict[str, str] = {
    STAGE_QUEUED: "排队中",
    STAGE_PREPARING: "解析仓库信息",
    STAGE_DOWNLOAD: "下载中",
    STAGE_FINISHING: "校验落盘结果",
    STAGE_DONE: "下载完成",
    STAGE_CANCELLED: "已取消",
    STAGE_FAILED: "下载失败",
}


CANCELLED_MESSAGE = "已取消（已下载部分保留，可续传）"


class QueueFullError(RuntimeError):
    """排队任务数已达上限。"""


class DuplicateTaskError(RuntimeError):
    """同一仓库已有任务在跑。"""


@dataclass
class DownloadTask:
    """一次下载的完整状态。"""

    id: str
    repo_id: str
    kind: str
    target: str
    allow_patterns: list[str] = field(default_factory=list)
    revision: str = ""
    source: str = ""
    status: str = STATUS_PENDING
    stage: str = STAGE_QUEUED
    percent: float = 0.0
    message: str = "等待开始"
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def active(self) -> bool:
        return not self.terminal

    def elapsed(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        start = self.started_at if self.started_at is not None else self.created_at
        return max(0.0, end - start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "repo_id": self.repo_id,
            "kind": self.kind,
            "target": self.target,
            "allow_patterns": self.allow_patterns,
            "revision": self.revision,
            "source": self.source,
            "status": self.status,
            "stage": self.stage,
            "label": STAGE_LABELS.get(self.stage, self.stage),
            "percent": round(self.percent, 1),
            "message": self.message,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "elapsed": round(self.elapsed(), 2),
            "terminal": self.terminal,
            "result": self.result,
        }


class DownloadManager:
    """管理下载任务的排队、执行、取消与历史保留。"""

    def __init__(
        self,
        max_concurrent: int = 2,
        max_history: int = 50,
        max_pending: int = 20,
        runner: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent 必须 >= 1")
        if max_history < 1:
            raise ValueError("max_history 必须 >= 1")
        if max_pending < 1:
            raise ValueError("max_pending 必须 >= 1")
        self._max_concurrent = max_concurrent
        self._max_history = max_history
        self._max_pending = max_pending
        self._tasks: dict[str, DownloadTask] = {}
        self._lock = threading.Lock()
        self._runner = runner
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrent, thread_name_prefix="hf-download"
        )

    # ── 查询 ──

    def list_tasks(self) -> list[DownloadTask]:
        with self._lock:
            return sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)

    def get(self, task_id: str) -> DownloadTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def summary(self) -> dict[str, Any]:
        tasks = self.list_tasks()
        return {
            "total": len(tasks),
            "active": sum(1 for t in tasks if t.active),
            "running": sum(1 for t in tasks if t.status == STATUS_RUNNING),
            "pending": sum(1 for t in tasks if t.status == STATUS_PENDING),
            "max_concurrent": self._max_concurrent,
            "max_pending": self._max_pending,
        }

    # ── 创建 / 取消 / 清理 ──

    def submit(self, **kwargs: Any) -> DownloadTask:
        """登记并排队一个下载任务，立即返回。"""
        with self._lock:
            self._evict_locked()
            queued = sum(
                1 for t in self._tasks.values() if t.status == STATUS_PENDING
            )
            if queued >= self._max_pending:
                raise QueueFullError(
                    f"排队中的下载已达 {self._max_pending} 个，请等待完成或取消部分任务"
                )
            repo_id = kwargs["repo_id"]
            if any(
                t.active and t.repo_id == repo_id and t.kind == kwargs["kind"]
                for t in self._tasks.values()
            ):
                raise DuplicateTaskError(f"仓库 {repo_id} 已有下载任务在进行")
            task = DownloadTask(
                id=f"dl_{uuid.uuid4().hex[:8]}",
                repo_id=repo_id,
                kind=kwargs["kind"],
                target=kwargs["target"],
                allow_patterns=list(kwargs.get("allow_patterns") or []),
                revision=kwargs.get("revision", ""),
                source=kwargs.get("source", ""),
            )
            self._tasks[task.id] = task
        self._executor.submit(self._run, task, dict(kwargs))
        return task

    def cancel(self, task_id: str) -> DownloadTask | None:
        """请求取消。已在收尾阶段的任务不受影响。"""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.terminal:
                return task
            task.cancel.set()
            task.updated_at = time.time()
            if task.status == STATUS_PENDING:
                task.status = STATUS_CANCELLED
                task.stage = STAGE_CANCELLED
                task.message = "排队中被取消"
                task.finished_at = task.updated_at
            else:
                task.stage = STAGE_CANCELLED
                task.message = "已请求取消，等待当前数据块结束"
            return task

    def remove(self, task_id: str) -> bool:
        """从历史中移除一个已结束的任务。"""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False
            if not task.terminal:
                raise RuntimeError("任务尚未结束，无法移除")
            del self._tasks[task_id]
            return True

    def clear_finished(self) -> int:
        with self._lock:
            before = len(self._tasks)
            for key in [k for k, t in self._tasks.items() if t.terminal]:
                del self._tasks[key]
            return before - len(self._tasks)

    def shutdown(self) -> None:
        for task in self.list_tasks():
            task.cancel.set()
        self._executor.shutdown(wait=False, cancel_futures=True)

    # ── 内部 ──

    def _evict_locked(self) -> None:
        """超出历史上限时丢弃最旧的**已结束**任务，进行中的永不淘汰。"""
        overflow = len(self._tasks) - self._max_history + 1
        if overflow <= 0:
            return
        for task in sorted(self._tasks.values(), key=lambda t: t.created_at):
            if overflow <= 0:
                break
            if task.terminal:
                del self._tasks[task.id]
                overflow -= 1

    def _advance(self, task: DownloadTask, stage: str, percent: float, message: str) -> None:
        task.stage = stage
        task.percent = max(0.0, min(100.0, percent))
        task.message = message
        task.updated_at = time.time()
        logger.info("[%s] %s [%s] %3.0f%% %s", task.id, task.repo_id, stage, percent, message)

    def _run(self, task: DownloadTask, kwargs: dict[str, Any]) -> None:
        if task.cancel.is_set():
            self._finish(task, STATUS_CANCELLED, STAGE_CANCELLED, "已取消")
            return

        task.status = STATUS_RUNNING
        task.started_at = time.time()
        self._advance(task, STAGE_PREPARING, 0.0, f"开始下载 {task.repo_id}")

        def report(_stage: str, percent: float, message: str) -> None:
            self._advance(task, STAGE_DOWNLOAD, percent, message)

        try:
            if self._runner is not None:
                result = self._runner(report=report, cancel=task.cancel, **kwargs)
            elif kwargs.get("source") == "modelscope":
                from .modelscope import download
                result = download(report=report, cancel=task.cancel, **kwargs)
            else:
                result = download_repo(
                    repo_id=task.repo_id,
                    kind=task.kind,
                    target=kwargs["target"],
                    allow_patterns=task.allow_patterns,
                    revision=task.revision,
                    endpoint=kwargs.get("endpoint", ""),
                    token=kwargs.get("token", ""),
                    cache_dir=kwargs.get("cache_dir", ""),
                    report=report,
                    cancel=task.cancel,
                    max_bytes=kwargs.get("max_bytes", 0),
                ).to_dict()
            # 收尾阶段放在下载**之后**：提前置 99% 会把随后上报的字节进度
            # 全部压在下面，UI 看起来像"卡在 99%"。这里沿用当前百分比。
            self._advance(task, STAGE_FINISHING, task.percent, "校验落盘结果")
        except DownloadCancelledError:
            self._finish(task, STATUS_CANCELLED, STAGE_CANCELLED, CANCELLED_MESSAGE)
            return
        except DownloadError as exc:
            self._finish(task, STATUS_FAILED, STAGE_FAILED, str(exc), error=str(exc))
            return
        except Exception as exc:
            logger.exception("Download task %s crashed", task.id)
            self._finish(
                task, STATUS_FAILED, STAGE_FAILED, f"下载异常：{exc}", error=f"下载异常：{exc}"
            )
            return

        if task.cancel.is_set():
            self._finish(task, STATUS_CANCELLED, STAGE_CANCELLED, CANCELLED_MESSAGE)
            return

        task.result = result
        self._finish(
            task,
            STATUS_DONE,
            STAGE_DONE,
            f"完成：{result.get('target', task.target)}"
            f"（{result.get('files', 0)} 个文件）",
        )

    def _finish(
        self,
        task: DownloadTask,
        status: str,
        stage: str,
        message: str,
        error: str | None = None,
    ) -> None:
        """落终态。进度与时间戳在此收口，调用方只管给语义。"""
        task.status = status
        task.stage = stage
        task.message = message
        task.error = error
        task.finished_at = time.time()
        task.updated_at = task.finished_at
        task.percent = 100.0 if status == STATUS_DONE else task.percent
        logger.info("[%s] %s -> %s (%s)", task.id, task.repo_id, status, message)


__all__ = [
    "DuplicateTaskError",
    "DownloadManager",
    "DownloadTask",
    "QueueFullError",
    "STATUS_CANCELLED",
    "STATUS_DONE",
    "STATUS_FAILED",
    "STATUS_PENDING",
    "STATUS_RUNNING",
    "STAGE_LABELS",
    "TERMINAL_STATUSES",
]
