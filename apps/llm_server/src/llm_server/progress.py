"""模型加载进度与协作式取消。

加载在执行器线程里跑（`transformers.from_pretrained` 是不可中断的 C 扩展调用），
所以这里提供两件事：

1. **阶段化进度** —— 每个可观测环节回报 ``(stage, percent, message)``；
   权重读取环节额外按 safetensors 分片累计字节数，给出细粒度百分比。
2. **协作式取消** —— ``CancelToken`` 只在可控的环节生效。已经进入
   ``from_pretrained`` 的那次调用无法强杀，只能等它返回后再释放权重；
   调用方需如实展示"等待释放"，不要谎称已中止。
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

WEIGHT_SUFFIX = ".safetensors"

ProgressCallback = Callable[[str, float, str], None]

STAGE_QUEUED = "queued"
STAGE_DISCOVER = "discover"
STAGE_RELEASE = "release"
STAGE_ENGINE = "engine"
STAGE_WEIGHTS = "weights"
STAGE_DEVICE = "device"
STAGE_COMPILE = "compile"
STAGE_READY = "ready"
STAGE_CANCELLING = "cancelling"
STAGE_CANCELLED = "cancelled"
STAGE_UNLOADING = "unloading"
STAGE_UNLOADED = "unloaded"
STAGE_FAILED = "failed"

STAGE_LABELS: dict[str, str] = {
    STAGE_QUEUED: "排队中",
    STAGE_DISCOVER: "扫描模型目录",
    STAGE_RELEASE: "释放旧模型",
    STAGE_ENGINE: "初始化推理引擎",
    STAGE_WEIGHTS: "加载模型权重",
    STAGE_DEVICE: "迁移到运行设备",
    STAGE_COMPILE: "图编译优化",
    STAGE_READY: "加载完成",
    STAGE_CANCELLING: "等待释放权重",
    STAGE_CANCELLED: "已停止",
    STAGE_UNLOADING: "卸载中",
    STAGE_UNLOADED: "已卸载",
    STAGE_FAILED: "加载失败",
}

# 权重读取占整体进度的区间：[WEIGHTS_START, WEIGHTS_END)
WEIGHTS_START = 30.0
WEIGHTS_END = 88.0

TERMINAL_STAGES: frozenset[str] = frozenset(
    {STAGE_READY, STAGE_CANCELLED, STAGE_UNLOADED, STAGE_FAILED}
)


class LoadCancelledError(Exception):
    """在可控环节检测到取消请求。"""


@dataclass
class CancelToken:
    """线程安全的取消信号。"""

    _event: threading.Event = field(default_factory=threading.Event)

    def cancel(self) -> None:
        self._event.set()

    def reset(self) -> None:
        self._event.clear()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise LoadCancelledError("load cancelled")


@dataclass
class LoadProgress:
    """一次加载（或卸载）的进度快照，可直接 JSON 序列化。"""

    stage: str = STAGE_QUEUED
    percent: float = 0.0
    message: str = "等待开始"
    started_at: float | None = None
    updated_at: float | None = None
    elapsed: float = 0.0
    cancelled: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "label": STAGE_LABELS.get(self.stage, self.stage),
            "percent": round(self.percent, 1),
            "message": self.message,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "elapsed": round(self.elapsed, 2),
            "cancelled": self.cancelled,
            "error": self.error,
            "terminal": self.stage in TERMINAL_STAGES,
        }


def new_progress(message: str = "等待开始") -> LoadProgress:
    now = time.time()
    return LoadProgress(
        stage=STAGE_QUEUED, percent=0.0, message=message, started_at=now, updated_at=now
    )


def advance(progress: LoadProgress, stage: str, percent: float, message: str) -> LoadProgress:
    """就地推进进度，返回同一对象便于链式调用。"""
    now = time.time()
    if progress.started_at is None:
        progress.started_at = now
    progress.stage = stage
    progress.percent = max(0.0, min(100.0, percent))
    progress.message = message
    progress.updated_at = now
    progress.elapsed = now - progress.started_at
    if stage == STAGE_CANCELLED:
        progress.cancelled = True
    return progress


def human_bytes(size: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GiB"


def _norm(path: str) -> str:
    """统一路径形态，用于把回调里的文件名对上清单。"""
    return os.path.normcase(os.path.abspath(path))


def _shard_inventory(model_dir: str) -> tuple[list[tuple[str, int, int]], dict[str, int]]:
    """列出该目录会被加载的 safetensors 分片。

    返回 ``(分片列表, 别名索引)``，分片元素为 ``(路径, 字节数, 张量数)``。
    路径同时以绝对路径和文件名的形式登记进别名索引——transformers 两种都
    可能传回来。别名**不**参与求和，否则总量与进度都会翻倍。

    张量数优先取自 ``model.safetensors.index.json``（零额外 IO），单文件模型
    退回读一次分片头。
    """
    shards: list[tuple[str, int, int]] = []
    try:
        names = sorted(n for n in os.listdir(model_dir) if n.endswith(WEIGHT_SUFFIX))
    except OSError:
        return shards, {}

    per_shard_tensors: dict[str, int] = {}
    try:
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        with open(index_path, encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map") or {}
        for shard in weight_map.values():
            per_shard_tensors[shard] = per_shard_tensors.get(shard, 0) + 1
    except (OSError, ValueError, AttributeError):
        per_shard_tensors = {}

    aliases: dict[str, int] = {}
    for name in names:
        path = os.path.join(model_dir, name)
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        count = per_shard_tensors.get(name)
        if count is None:
            try:
                from safetensors import safe_open

                with safe_open(path, framework="pt") as handle:
                    count = len(handle.keys())
            except Exception:
                count = 0
        aliases[_norm(path)] = len(shards)
        aliases[name] = len(shards)
        shards.append((path, size, count))
    return shards, aliases


class _WeightTracker:
    """按已读取的张量数换算权重阶段的字节进度。"""

    def __init__(
        self,
        shards: list[tuple[str, int, int]],
        aliases: dict[str, int],
        report: ProgressCallback,
    ) -> None:
        self._report = report
        self._sizes = [size for _, size, _ in shards]
        self._counts = [count for _, _, count in shards]
        self._aliases = aliases
        self._total = sum(self._sizes) or 1
        self._read = [0] * len(shards)

    def _index(self, path: str) -> int:
        for key in (_norm(path), path, os.path.basename(path)):
            if key in self._aliases:
                return self._aliases[key]
        return -1

    def _loaded(self) -> float:
        total = 0.0
        for size, count, read in zip(self._sizes, self._counts, self._read):
            if count:
                total += size * min(1.0, read / count)
            elif read:
                total += size
        return total

    def _emit(self) -> None:
        loaded = self._loaded()
        span = WEIGHTS_END - WEIGHTS_START
        percent = WEIGHTS_START + span * min(1.0, loaded / self._total)
        self._report(
            STAGE_WEIGHTS, percent, f"加载权重 {human_bytes(loaded)} / {human_bytes(self._total)}"
        )

    def on_tensor(self, path: str) -> None:
        index = self._index(path)
        if index < 0:
            return
        self._read[index] += 1
        self._emit()

    def on_shard_complete(self, path: str) -> None:
        index = self._index(path)
        if index < 0:
            return
        self._read[index] = self._counts[index] or 1
        self._emit()


class _TrackedHandle:
    """代理 safetensors 句柄，在 ``get_tensor`` / ``get_slice`` 时累计进度。

    transformers 的 ``load_state_dict`` 直接用 ``from safetensors import
    safe_open``（模块导入期绑定），因此只能包裹
    ``transformers.modeling_utils.safe_open`` 这个名字，绕不过去。
    """

    def __init__(self, handle: Any, tracker: _WeightTracker, path: str) -> None:
        self._handle = handle
        self._tracker = tracker
        self._path = path

    def __enter__(self) -> _TrackedHandle:
        self._handle.__enter__()
        return self

    def __exit__(self, *exc: object) -> bool | None:
        return self._handle.__exit__(*exc)

    def get_tensor(self, name: str, *args: Any, **kwargs: Any) -> Any:
        tensor = self._handle.get_tensor(name, *args, **kwargs)
        self._tracker.on_tensor(self._path)
        return tensor

    def get_slice(self, name: str, *args: Any, **kwargs: Any) -> Any:
        self._tracker.on_tensor(self._path)
        return self._handle.get_slice(name, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._handle, name)


def _install_hooks(tracker: _WeightTracker) -> Callable[[], None]:
    """临时包裹 safetensors 读取入口，返回还原函数。"""
    undo: list[Callable[[], None]] = []

    try:
        import transformers.modeling_utils as modeling_utils

        original_open = modeling_utils.safe_open

        def safe_open(filename: str, *args: Any, **kwargs: Any) -> Any:
            handle = original_open(filename, *args, **kwargs)
            device = kwargs.get("device", args[1] if len(args) > 1 else "cpu")
            if str(device).startswith("meta"):
                return handle  # meta 张量不落盘读取，不计进度
            return _TrackedHandle(handle, tracker, filename)

        modeling_utils.safe_open = safe_open  # type: ignore[assignment]
        undo.append(lambda: setattr(modeling_utils, "safe_open", original_open))
    except Exception as exc:
        logger.debug("无法包裹 transformers safetensors 读取：%s", exc)

    try:
        import safetensors.torch as safetensors_torch

        original_load = safetensors_torch.load_file

        def load_file(filename: str, *args: Any, **kwargs: Any) -> Any:
            state = original_load(filename, *args, **kwargs)
            tracker.on_shard_complete(filename)
            return state

        safetensors_torch.load_file = load_file  # type: ignore[assignment]
        undo.append(lambda: setattr(safetensors_torch, "load_file", original_load))
    except Exception as exc:
        logger.debug("无法包裹 safetensors.load_file：%s", exc)

    def restore() -> None:
        for action in undo:
            try:
                action()
            except Exception as exc:  # pragma: no cover - 还原失败不应遮蔽原始异常
                logger.warning("还原 safetensors 补丁失败：%s", exc)

    return restore


@contextmanager
def weight_progress(
    model_dir: str,
    report: ProgressCallback | None,
    *,
    quiet_native_bar: bool = True,
) -> Iterator[None]:
    """把权重读取进度换算成 ``weights`` 阶段的百分比。

    入口有两处：``transformers.modeling_utils.safe_open``（分片权重的主路径）
    与 ``safetensors.torch.load_file``（单文件权重 / lm_eval 直接调用）。
    同时关掉 transformers 自带的 tqdm 进度条——它写 stderr，被守护进程重定向
    后用户根本看不见，却会和新进度条重复。拿不到分片清单或补丁失败时静默
    降级为阶段级进度，不影响加载本身。
    """
    if report is None:
        yield
        return

    shards, aliases = _shard_inventory(model_dir)
    if not shards:
        yield
        return

    tracker = _WeightTracker(shards, aliases, report)
    restore = _install_hooks(tracker)

    if quiet_native_bar:
        try:
            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()
        except Exception as exc:  # pragma: no cover - 版本差异时降级
            logger.debug("关闭 transformers 进度条失败：%s", exc)

    try:
        yield
    finally:
        restore()
        if quiet_native_bar:
            try:
                from transformers.utils import logging as hf_logging

                hf_logging.enable_progress_bar()
            except Exception:
                pass


__all__ = [
    "CancelToken",
    "LoadCancelledError",
    "LoadProgress",
    "ProgressCallback",
    "STAGE_CANCELLED",
    "STAGE_CANCELLING",
    "STAGE_COMPILE",
    "STAGE_DEVICE",
    "STAGE_DISCOVER",
    "STAGE_ENGINE",
    "STAGE_FAILED",
    "STAGE_LABELS",
    "STAGE_QUEUED",
    "STAGE_READY",
    "STAGE_RELEASE",
    "STAGE_UNLOADED",
    "STAGE_UNLOADING",
    "STAGE_WEIGHTS",
    "TERMINAL_STAGES",
    "WEIGHTS_END",
    "WEIGHTS_START",
    "advance",
    "human_bytes",
    "new_progress",
    "weight_progress",
    "WEIGHT_SUFFIX",
]
