from __future__ import annotations

import asyncio
import gc
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypeVar

import torch

from llm_server.engines import BaseEngine, NoopEngine, create_engine
from llm_server.progress import (
    STAGE_CANCELLED,
    STAGE_CANCELLING,
    STAGE_FAILED,
    STAGE_READY,
    STAGE_RELEASE,
    STAGE_UNLOADED,
    STAGE_UNLOADING,
    CancelToken,
    LoadCancelledError,
    LoadProgress,
    advance,
    new_progress,
)

logger = logging.getLogger("llm_server.runtime")
T = TypeVar("T")

STATUS_READY = "ready"
STATUS_IDLE = "unavailable"
STATUS_LOADING = "loading"
STATUS_CANCELLING = "cancelling"
STATUS_UNLOADING = "unloading"
STATUS_ERROR = "error"

BUSY_STATUSES: frozenset[str] = frozenset(
    {STATUS_LOADING, STATUS_CANCELLING, STATUS_UNLOADING}
)


@dataclass(frozen=True)
class RuntimeSnapshot:
    status: str
    active_requests: int
    model: str
    provider: str
    error: str | None = None


class QueueFullError(RuntimeError):
    pass


class InferenceTimeoutError(RuntimeError):
    pass


class LoadInProgressError(RuntimeError):
    """已有加载任务在跑，拒绝并发加载。"""


def _release_memory(rounds: int = 3) -> None:
    """多轮清显存 + 回收，覆盖残留的 CUDA 缓存块。"""
    for _ in range(rounds):
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()


# Windows 的 ERROR_COMMITMENT_LIMIT：内存映射申请不到提交额度。
# 报错文本只有"页面文件太小"，用户容易误以为是显存不够——而显存其实完全够。
_COMMITMENT_LIMIT_HINT = (
    "Windows 提交额度不足（os error 1455），这不是显存不足。"
    "加载权重时 safetensors 用内存映射读盘，瞬时提交量约为模型大小的两倍；"
    "请关闭占用内存的应用，或调大页面文件"
    "（系统属性 → 高级 → 性能设置 → 高级 → 虚拟内存 → 设为系统托管或更大固定值）。"
)


def describe_load_error(exc: BaseException) -> str:
    """把晦涩的底层异常翻译成可操作的中文提示。"""
    if getattr(exc, "winerror", None) == 1455 or "1455" in str(exc):
        return _COMMITMENT_LIMIT_HINT
    return str(exc)


class EngineManager:
    """Coordinates one active model, reloads, and bounded inference."""

    def __init__(
        self,
        initial_engine: BaseEngine,
        *,
        max_concurrency: int = 1,
        queue_size: int = 8,
        timeout_seconds: float = 300.0,
    ) -> None:
        if max_concurrency < 1 or queue_size < 0 or timeout_seconds <= 0:
            raise ValueError("Invalid engine runtime limits")
        self._engine = initial_engine
        self._status = STATUS_READY if self._has_model(initial_engine) else STATUS_IDLE
        self._last_error: str | None = None
        self._reload_lock = asyncio.Lock()
        self._slots = asyncio.Semaphore(max_concurrency)
        self._waiting = 0
        self._active = 0
        self._inflight: set[asyncio.Task[Any]] = set()
        self._queue_size = queue_size
        self._timeout = timeout_seconds
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrency,
            thread_name_prefix="llm-inference",
        )
        self._load_task: asyncio.Task[None] | None = None
        self._cancel = CancelToken()
        self._progress: LoadProgress = new_progress("尚未加载模型")

    @staticmethod
    def _has_model(engine: BaseEngine) -> bool:
        return bool(getattr(engine, "model_name", ""))

    @property
    def model_name(self) -> str:
        return self._engine.model_name

    @property
    def provider(self) -> str:
        return self._engine.provider

    @property
    def info(self) -> dict[str, Any]:
        return self._engine.info

    @property
    def is_ready(self) -> bool:
        return self._status == STATUS_READY and self._has_model(self._engine)

    @property
    def status(self) -> str:
        return self._status

    @property
    def busy(self) -> bool:
        """加载 / 停止 / 卸载进行中。"""
        return self._load_task is not None and not self._load_task.done()

    @property
    def progress(self) -> LoadProgress:
        return self._progress

    def snapshot(self) -> RuntimeSnapshot:
        return RuntimeSnapshot(
            status=self._status,
            active_requests=self._active,
            model=self.model_name,
            provider=self.provider,
            error=self._last_error,
        )

    def runtime_state(self) -> dict[str, Any]:
        """给 `/model/status` 与 `/health` 用的完整运行态快照。"""
        state = self.snapshot()
        return {
            "status": state.status,
            "busy": self.busy,
            "ready": self.is_ready,
            "model": state.model,
            "provider": state.provider,
            "error": state.error,
            "active_requests": state.active_requests,
            "progress": self._progress.to_dict(),
        }

    def _report(self, stage: str, percent: float, message: str) -> None:
        advance(self._progress, stage, percent, message)
        logger.info("Load progress [%s] %3.0f%% %s", stage, percent, message)

    async def _run_blocking(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))

    async def count_prompt_tokens(self, messages: list[dict[str, str]],
                                  enable_thinking: bool) -> int:
        return await self._run_blocking(self._engine.count_prompt_tokens, messages, enable_thinking)

    @property
    def supports_streaming(self) -> bool:
        return self.provider in {'huggingface', 'lm_eval_hf'}

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        enable_thinking: bool,
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> tuple[Any, float]:
        if not self.is_ready:
            raise RuntimeError("No model loaded. Use /model/reload to load a model first.")
        if self._waiting >= self._queue_size:
            raise QueueFullError("Inference queue is full")
        self._waiting += 1
        try:
            try:
                await asyncio.wait_for(self._slots.acquire(), timeout=self._timeout)
            except asyncio.TimeoutError as exc:
                raise InferenceTimeoutError("Timed out waiting for an inference slot") from exc
        finally:
            self._waiting -= 1

        self._active += 1
        started = time.perf_counter()
        engine = self._engine

        async def generate_work() -> Any:
            prompt = await self._run_blocking(engine.build_prompt, messages, enable_thinking)
            return await self._run_blocking(
                engine.generate, prompt, max_tokens, temperature, top_p,
                **({"top_k": top_k} if top_k is not None else {}),
                **({"on_text": on_text} if on_text else {}))

        work = asyncio.create_task(generate_work())
        self._inflight.add(work)

        def release(completed: asyncio.Task[Any]) -> None:
            self._inflight.discard(completed)
            self._active -= 1
            self._slots.release()
            # A timed-out/disconnected caller may no longer consume this result.
            if not completed.cancelled():
                completed.exception()

        work.add_done_callback(release)
        try:
            # Cancelling a Python future does not terminate a running GPU thread.
            # Return on deadline, but retain the slot until the actual worker ends.
            result = await asyncio.wait_for(asyncio.shield(work), timeout=self._timeout)
            return result, time.perf_counter() - started
        except asyncio.TimeoutError as exc:
            error = InferenceTimeoutError("Inference timed out")
            error.worker = work
            raise error from exc
        except asyncio.CancelledError as exc:
            exc.worker = work
            raise

    async def start_load(self, **kwargs: Any) -> LoadProgress:
        """启动后台加载任务，立即返回；进度经 `progress` 轮询。"""
        if self.busy:
            raise LoadInProgressError("模型正在加载或切换中，请先停止当前任务")
        self._cancel.reset()
        self._progress = new_progress("准备加载模型")
        self._status = STATUS_LOADING
        self._last_error = None
        self._load_task = asyncio.create_task(self._load_worker(**kwargs))
        return self._progress

    async def _load_worker(self, **kwargs: Any) -> None:
        try:
            async with self._reload_lock:
                await self._slots.acquire()
                try:
                    await self._do_load(**kwargs)
                finally:
                    self._slots.release()
        except asyncio.CancelledError:
            self._engine = NoopEngine()
            self._status = STATUS_IDLE
            advance(self._progress, STAGE_CANCELLED, 0.0, "加载已取消")
            raise
        except LoadCancelledError:
            self._engine = NoopEngine()
            self._status = STATUS_IDLE
            advance(self._progress, STAGE_CANCELLED, 0.0, "已停止加载，显存已释放")
        except Exception as exc:  # 兜底：闸门本身失败也要复位状态
            message = describe_load_error(exc)
            self._engine = NoopEngine()
            self._status = STATUS_ERROR
            self._last_error = message
            advance(self._progress, STAGE_FAILED, 0.0, f"加载失败：{message}")
            self._progress.error = message
            logger.exception("Model load failed")
        finally:
            self._load_task = None

    async def _do_load(self, **kwargs: Any) -> None:
        self._status = STATUS_LOADING
        self._cancel.raise_if_cancelled()
        self._report(STAGE_RELEASE, 15.0, "释放旧模型与显存")
        old_engine = self._engine
        try:
            await self._run_blocking(old_engine.unload)
        except Exception as exc:
            logger.warning("Old engine unload failed (ignored): %s", exc)
        _release_memory()
        self._engine = NoopEngine()

        self._cancel.raise_if_cancelled()
        new_engine = await self._run_blocking(
            create_engine, report=self._report, cancel=self._cancel, **kwargs
        )

        if self._cancel.cancelled:
            # 权重已读进显存但用户要求停止：立即释放，别让它占着显存。
            self._status = STATUS_CANCELLING
            advance(
                self._progress,
                STAGE_CANCELLING,
                self._progress.percent,
                "已停止加载，正在释放已读入的权重",
            )
            try:
                await self._run_blocking(new_engine.unload)
            except Exception as exc:
                logger.warning("Unload after stop failed (ignored): %s", exc)
            _release_memory()
            self._engine = NoopEngine()
            self._status = STATUS_IDLE
            advance(self._progress, STAGE_CANCELLED, 0.0, "已停止加载，显存已释放")
            return

        if not self._has_model(new_engine):
            self._engine = NoopEngine()
            self._status = STATUS_IDLE
            advance(self._progress, STAGE_FAILED, 0.0, "模型目录中未发现可用权重")
            return

        self._engine = new_engine
        self._status = STATUS_READY
        self._report(
            STAGE_READY, 100.0, f"加载完成：{new_engine.model_name}（{new_engine.provider}）"
        )

    def cancel_load(self) -> bool:
        """请求停止正在进行的加载。返回是否确有任务被请求取消。"""
        if not self.busy:
            return False
        self._cancel.cancel()
        self._status = STATUS_CANCELLING
        advance(
            self._progress,
            STAGE_CANCELLING,
            self._progress.percent,
            "已请求停止；权重读取返回后将释放显存",
        )
        return True

    async def unload_model(self) -> str:
        """卸载模型；加载进行中则先停止加载。返回终态动作名。"""
        if self.busy:
            self.cancel_load()
            return "cancelling"

        async with self._reload_lock:
            async with self._slots:
                self._status = STATUS_UNLOADING
                self._last_error = None
                advance(self._progress, STAGE_UNLOADING, 0.0, "卸载模型并释放显存")
                try:
                    await self._run_blocking(self._engine.unload)
                except Exception as exc:
                    logger.warning("Unload error (ignored): %s", exc)
                try:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                except Exception:
                    pass
                _release_memory()
                self._engine = NoopEngine()
                self._status = STATUS_IDLE
                advance(self._progress, STAGE_UNLOADED, 0.0, "模型已卸载，显存已释放")
                return "unloaded"

    async def close(self) -> None:
        if self._inflight:
            await asyncio.shield(asyncio.gather(*self._inflight, return_exceptions=True))
        if self.busy:
            self.cancel_load()
            task = self._load_task
            if task is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=5)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    logger.warning("Load still running during shutdown; giving up on it")
        if not self.busy:
            try:
                await self._run_blocking(self._engine.unload)
            except Exception as exc:
                logger.warning("Shutdown unload failed (ignored): %s", exc)
        _release_memory()
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._status = STATUS_IDLE


__all__ = [
    "BUSY_STATUSES",
    "EngineManager",
    "InferenceTimeoutError",
    "LoadInProgressError",
    "QueueFullError",
    "RuntimeSnapshot",
    "STATUS_CANCELLING",
    "STATUS_ERROR",
    "STATUS_IDLE",
    "STATUS_LOADING",
    "STATUS_READY",
    "STATUS_UNLOADING",
    "describe_load_error",
]
