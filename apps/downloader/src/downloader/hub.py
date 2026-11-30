"""HuggingFace Hub 交互：仓库校验、落盘规划、远端探查、带进度的下载。

设计要点：

* **repo id 是不可信输入**。它会被拼进文件路径，因此先做字符白名单校验，
  再校验最终落盘路径确实位于配置的根目录内（双重防线防目录穿越）。
* **进度是真的**。`snapshot_download` 自带的 tqdm 写 stderr，被守护进程重定向
  后用户看不见；这里包裹它的 `tqdm_class` 把每个文件的字节数汇入统一进度。
* **取消是可执行的**。在 tqdm 的 `update()` 里检查取消标志并抛出，粒度约等于
  一个数据块；已下载的部分留在 hub 缓存里，下次续传。
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

WEIGHT_SUFFIXES = frozenset(
    {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx"}
)
MIN_WEIGHT_BYTES = 1024 * 1024

# repo id 允许 org/name，name 段可再含一层（HF 的命名空间嵌套）
_NAME_SEGMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_FORBIDDEN_CHARS = set('\\:*?"<>|\0')

KIND_MODEL = "model"
KIND_DATASET = "dataset"
KINDS = (KIND_MODEL, KIND_DATASET)

# 探测远端仓库时的文件体积上限：超出部分只统计不列举，避免几十 MB 的 JSON。
MAX_LISTED_FILES = 500


class RepoIdError(ValueError):
    """仓库 ID / 资源类型 / 目录输入不合法。

    刻意继承 ``ValueError``：这属于入参校验，调用方（含 CLI 脚本）普遍按
    ``ValueError`` 捕获。
    """


class DownloadError(RuntimeError):
    """下载过程失败，message 直接面向用户。"""


class DownloadCancelledError(DownloadError):
    """收到取消请求。"""


# ────────────────────────────── 校验与路径规划 ──────────────────────────────


def validate_repo_id(repo_id: str) -> str:
    """校验 HF 仓库 ID，返回规范化结果。"""
    cleaned = (repo_id or "").strip().strip("/")
    if not cleaned:
        raise RepoIdError("仓库 ID 不能为空")
    if len(cleaned) > 200:
        raise RepoIdError("仓库 ID 过长")
    if any(ch in _FORBIDDEN_CHARS for ch in cleaned):
        raise RepoIdError(f"仓库 ID 含非法字符：{repo_id}")
    parts = cleaned.split("/")
    if len(parts) > 2:
        raise RepoIdError(f"仓库 ID 格式错误：{repo_id}（应为 org/name 或 name）")
    for part in parts:
        if part in {".", ".."} or not _NAME_SEGMENT.match(part):
            raise RepoIdError(f"仓库 ID 含非法字符：{repo_id}")
    return cleaned


def validate_kind(kind: str) -> str:
    normalized = (kind or KIND_MODEL).strip().lower()
    if normalized not in KINDS:
        raise RepoIdError(f"未知资源类型：{kind}（应为 {'/'.join(KINDS)}）")
    return normalized


def repo_display_name(repo_id: str) -> str:
    """仓库 ID 的末段，作为落盘目录名。"""
    return validate_repo_id(repo_id).split("/")[-1]


def plan_target(repo_id: str, root: str) -> Path:
    """规划落盘目录，并确保它位于 ``root`` 之内。

    ``validate_repo_id`` 已排除路径分隔符，这里再验一次最终路径，是防目录穿越
    的第二道防线——配置里的 ``root`` 之外的任何位置都不允许写入。
    """
    repo_id = validate_repo_id(repo_id)
    base = Path(root).expanduser()
    if not base.is_absolute():
        base = (Path.cwd() / base).resolve()
    base = base.resolve()
    target = (base / repo_display_name(repo_id)).resolve()
    if target != base and base not in target.parents:
        raise RepoIdError(f"落盘路径越出根目录：{target}")
    return target


def parse_patterns(raw: Any) -> list[str]:
    """把 allow_patterns 归一化成 glob 列表。"""
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        items = [part.strip() for part in raw.replace(";", ",").split(",")]
    elif isinstance(raw, list):
        items = [str(part).strip() for part in raw]
    else:
        raise RepoIdError(f"allow_patterns 类型错误：{type(raw).__name__}")
    return [item for item in items if item]


def normalize_env(endpoint: str, token: str, cache_dir: str) -> dict[str, str]:
    """构造 huggingface_hub 读取的环境变量副本（不污染进程环境）。"""
    env = {
        "HF_HOME": cache_dir,
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    if endpoint:
        env["HF_ENDPOINT"] = endpoint
    if token:
        env["HUGGINGFACE_HUB_TOKEN"] = token
    return env


@contextmanager
def hub_env(endpoint: str, token: str, cache_dir: str) -> Iterator[None]:
    """临时注入 HF 环境变量，退出时精确还原。

    huggingface_hub 在 import 期读取这些常量，因此必须在 import 之前设置；
    服务进程常驻，所以用完必须还原，避免影响其它请求。
    """
    previous = {key: os.environ.get(key) for key in
                ("HF_HOME", "HF_ENDPOINT", "HUGGINGFACE_HUB_TOKEN", "HF_TOKEN",
                 "HF_HUB_OFFLINE", "HF_HUB_DISABLE_SYMLINKS_WARNING",
                 "HF_HUB_DISABLE_TELEMETRY")}
    os.environ.update(normalize_env(endpoint, token, cache_dir))
    # 显式清掉离线开关，否则之前设过 HF_HUB_OFFLINE=1 会让下载永远失败
    os.environ.pop("HF_HUB_OFFLINE", None)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


# ────────────────────────────── 本地目录扫描 ──────────────────────────────


def dir_size(path: Path) -> int:
    """目录占用的字节数，忽略无法 stat 的条目。"""
    total = 0
    for entry in path.rglob("*"):
        try:
            if entry.is_file():
                total += entry.stat().st_size
        except OSError:
            continue
    return total


def find_weights(directory: Path) -> list[Path]:
    """找出目录下体积正常的权重文件。"""
    return sorted(
        p
        for p in directory.rglob("*")
        if p.is_file()
        and p.suffix.lower() in WEIGHT_SUFFIXES
        and p.stat().st_size > MIN_WEIGHT_BYTES
    )


@dataclass
class LocalRepo:
    """已下载到本地的资源。"""

    name: str
    path: str
    kind: str
    size_bytes: int
    files: int
    weights: int
    has_tokenizer: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "kind": self.kind,
            "size_bytes": self.size_bytes,
            "files": self.files,
            "weights": self.weights,
            "has_tokenizer": self.has_tokenizer,
        }


def _looks_like_model(entry: Path) -> bool:
    return any(
        (entry / name).is_file()
        for name in ("config.json", "model.safetensors.index.json", "tokenizer.json")
    ) or any(child.name.endswith(".safetensors") for child in entry.iterdir())


def _looks_like_dataset(entry: Path) -> bool:
    names = {child.name for child in entry.iterdir()}
    return bool(
        names & {"dataset_info.json", "state.json", "dataset_dict.json"}
        or any(n.endswith((".parquet", ".jsonl", ".arrow")) for n in names)
    )


def scan_root(root: str, kind: str) -> list[LocalRepo]:
    """列出根目录下已下载的资源。"""
    kind = validate_kind(kind)
    base = Path(root).expanduser()
    if not base.is_dir():
        return []

    found: list[LocalRepo] = []
    for entry in sorted(base.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            files = [p for p in entry.rglob("*") if p.is_file()]
            weights = [p for p in files if p.suffix.lower() in WEIGHT_SUFFIXES]
            names = {child.name for child in entry.iterdir()}
            found.append(
                LocalRepo(
                    name=entry.name,
                    path=str(entry),
                    kind=kind,
                    size_bytes=sum(p.stat().st_size for p in files),
                    files=len(files),
                    weights=len(weights),
                    has_tokenizer=bool(
                        names & {"tokenizer.json", "tokenizer_config.json"}
                    )
                    or _looks_like_model(entry)
                    or _looks_like_dataset(entry),
                )
            )
        except OSError as exc:
            logger.warning("扫描 %s 失败：%s", entry, exc)
    return found


# ────────────────────────────── 远端探查 ──────────────────────────────


@dataclass
class RemoteFile:
    path: str
    size: int

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "size": self.size}


@dataclass
class RemoteRepo:
    repo_id: str
    kind: str
    files: list[RemoteFile] = field(default_factory=list)
    total_bytes: int = 0
    listed_files: int = 0
    gated: bool = False
    private: bool = False
    sha: str | None = None
    downloads: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "kind": self.kind,
            "files": [f.to_dict() for f in self.files],
            "file_count": len(self.files),
            "listed_files": self.listed_files,
            "truncated": self.listed_files > len(self.files),
            "total_bytes": self.total_bytes,
            "gated": self.gated,
            "private": self.private,
            "sha": self.sha,
            "downloads": self.downloads,
        }


def inspect_remote(
    repo_id: str,
    kind: str = KIND_MODEL,
    *,
    endpoint: str = "",
    token: str = "",
    cache_dir: str = "",
    revision: str = "",
) -> RemoteRepo:
    """查询远端仓库的文件清单与体积，不下载。"""
    repo_id = validate_repo_id(repo_id)
    kind = validate_kind(kind)
    from huggingface_hub import HfApi

    try:
        info = HfApi(endpoint=endpoint or "https://huggingface.co", token=token or False).repo_info(
            repo_id, repo_type=kind, files_metadata=True, revision=revision or None
        )
    except Exception as exc:
        raise DownloadError(_describe_hub_error(exc, repo_id)) from exc

    siblings = list(getattr(info, "siblings", None) or [])
    remote = RemoteRepo(
        repo_id=repo_id,
        kind=kind,
        listed_files=len(siblings),
        gated=bool(getattr(info, "gated", False)),
        private=bool(getattr(info, "private", False)),
        sha=getattr(info, "sha", None),
        downloads=getattr(info, "downloads", None),
    )
    for sibling in siblings[:MAX_LISTED_FILES]:
        size = getattr(sibling, "size", None) or 0
        remote.files.append(RemoteFile(path=sibling.rfilename, size=int(size)))
        remote.total_bytes += int(size)
    if len(siblings) > MAX_LISTED_FILES:
        for sibling in siblings[MAX_LISTED_FILES:]:
            remote.total_bytes += int(getattr(sibling, "size", None) or 0)
    return remote


def _describe_hub_error(exc: Exception, repo_id: str) -> str:
    """把 hub 的异常翻译成用户能据此行动的提示。"""
    text = str(exc).strip().rstrip("。.!！")
    lowered = text.lower()
    if "401" in lowered or "unauthorized" in lowered or "gated" in lowered:
        return (
            f"无权访问仓库 {repo_id}：可能是私有或需要申请授权。"
            "请在设置里填写 HuggingFace token。"
        )
    if "404" in lowered or "not found" in lowered or "doesn't exist" in lowered:
        return f"仓库不存在或名称拼写错误：{repo_id}"
    if "cannot find the appropriate snapshot folder" in lowered:
        return (
            f"无法连接 HuggingFace：{text}。"
            "请检查网络，或重试时在下载弹窗中选择镜像源。"
        )
    if "connection" in lowered or "timed out" in lowered or "max retries" in lowered:
        return f"连接 HuggingFace 失败：{text}。可重试并在下载弹窗中选择镜像源。"
    return f"操作失败：{text}"


# ────────────────────────────── 下载 ──────────────────────────────


ProgressCallback = Callable[[str, float, str], None]


class _ByteTracker:
    """汇总 snapshot_download 各文件的字节进度。

    huggingface_hub 为每个文件建一个 tqdm 实例，``total`` 是该文件大小、
    ``n`` 是已下载字节。已完成文件累加，当前文件按 ``n/total`` 折算。

    分母优先用 ``set_expected_total()`` 预先登记的仓库总体积——那样从 0% 起
    就是准的。若拿不到（离线/限流），退化为"已登记文件之和"，此时新文件开始
    时分母会变大、百分比自然回落，故加一道单调下限，保证进度条不倒退。
    """

    def __init__(self, report: ProgressCallback, cancel: threading.Event) -> None:
        self._report = report
        self._cancel = cancel
        self._done: dict[str, int] = {}
        self._current: dict[str, tuple[int, int]] = {}
        self._declared: dict[str, int] = {}
        self._expected: int | None = None
        self._floor = 0.0

    def set_expected_total(self, total: int) -> None:
        if total > 0:
            self._expected = total

    def declare(self, filename: str, total: int) -> None:
        self._declared.setdefault(filename, max(0, total))

    def update(self, filename: str, done: int, total: int) -> None:
        if self._cancel.is_set():
            raise DownloadCancelledError("下载已取消")
        self._current[filename] = (done, total)
        if total and done >= total:
            self._done[filename] = total
            self._current.pop(filename, None)
        self._emit()

    def finish(self, filename: str) -> None:
        declared = self._declared.get(filename)
        if declared is not None:
            self._done[filename] = declared
            self._current.pop(filename, None)
            self._emit()

    def loaded_bytes(self) -> int:
        total = sum(self._done.values())
        for done, size in self._current.values():
            total += min(done, size)
        return total

    def total_bytes(self) -> int:
        if self._expected:
            return self._expected
        declared = sum(self._declared.values())
        if declared:
            return declared
        return self.loaded_bytes()

    def _emit(self) -> None:
        loaded = self.loaded_bytes()
        total = self.total_bytes()
        raw = (loaded / total * 100.0) if total else 0.0
        percent = max(self._floor, min(100.0, raw))
        self._floor = percent
        self._report(
            "download",
            percent,
            f"已下载 {human_bytes(loaded)} / {human_bytes(total)}"
            f"（{len(self._done) + len(self._current)} 个文件）",
        )


def human_bytes(size: float) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def _tqdm_base() -> type:
    """定位 huggingface_hub 实际使用的 tqdm 类。

    ``huggingface_hub.utils.tqdm`` 在包 ``__init__`` 里被同名类覆盖，因此经
    ``sys.modules`` 取真正的模块；再退回普通 ``tqdm`` 兜底。
    """
    module = sys.modules.get("huggingface_hub.utils.tqdm")
    candidate = getattr(module, "tqdm", None) if module is not None else None
    if isinstance(candidate, type):
        return candidate

    from huggingface_hub.utils import tqdm as exported

    if isinstance(exported, type):
        return exported
    import tqdm as vanilla

    return vanilla.tqdm


def build_tqdm_class(tracker: _ByteTracker) -> type:
    """产出 hub 内部 tqdm 的子类：上报字节进度、并在 update 里响应取消。

    注入点必须选对。huggingface_hub 0.36 里：

    * ``snapshot_download(tqdm_class=...)`` 只作用于**外层**的文件计数条
      （``total`` 是文件数），拿不到字节数；
    * 真正的字节进度在 ``utils/tqdm.py`` 的 ``_get_progress_bar_context()`` 里，
      它硬编码引用同模块的全局 ``tqdm``。

    因此这里返回的类被安装到 ``huggingface_hub.utils.tqdm`` 模块的全局名上，
    见 :func:`track_download_progress`。``desc`` 是文件名，``total`` 是该文件
    字节数，正是汇总所需的两个量。
    """
    base = _tqdm_base()

    class TrackedTqdm(base):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            desc = kwargs.get("desc")
            if desc is None and args:
                desc = args[0]
            self._tracker_name = str(desc or "")
            # 强制打开：我们自己渲染进度，不受 hub 全局开关或日志级别影响。
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)
            # 建条时就登记大小——tracker 的分母来自已登记的 total，
            # 否则分母会退化成"已下载量"，进度恒为 100%。
            total = int(getattr(self, "total", None) or 0)
            if self._tracker_name and total:
                tracker.declare(self._tracker_name, total)

        def update(self, n: int = 1) -> None:  # type: ignore[override]
            total = int(getattr(self, "total", None) or 0)
            done = int(getattr(self, "n", 0)) + n
            tracker.update(self._tracker_name, done, total)
            super().update(n)

        def close(self) -> None:
            tracker.finish(self._tracker_name)
            super().close()

    return TrackedTqdm


@contextmanager
def track_download_progress(
    report: ProgressCallback | None,
    cancel: threading.Event,
    tracker: _ByteTracker | None = None,
) -> Iterator[_ByteTracker]:
    """把 hub 内部的 tqdm 换成会汇报进度的实现，退出时还原。

    ``huggingface_hub.utils.tqdm`` 这个名字在包 ``__init__`` 里被**类**覆盖了
    （``from .tqdm import tqdm``），所以只能经 ``sys.modules`` 拿到真正的模块
    对象，再替换它的全局名——这恰好也是 ``_get_progress_bar_context()`` 查找的
    位置。

    即使 ``report`` 为 ``None`` 也必须挂钩：取消正是靠 ``update()`` 里的检查
    生效的，只上报不检查会让"取消"静默失效。

    产出 tracker，便于调用方在下载前登记仓库总体积（``set_expected_total``）。
    """
    module = sys.modules.get("huggingface_hub.utils.tqdm")
    if module is None:
        module = importlib.import_module("huggingface_hub.utils.tqdm")
    if not hasattr(module, "tqdm"):
        yield tracker if tracker is not None else _ByteTracker(_noop_report, cancel)
        return

    active = tracker if tracker is not None else _ByteTracker(report or _noop_report, cancel)
    original = module.tqdm
    module.tqdm = build_tqdm_class(active)  # type: ignore[attr-defined]
    try:
        yield active
    finally:
        module.tqdm = original  # type: ignore[attr-defined]


@dataclass
class DownloadResult:
    repo_id: str
    kind: str
    target: str
    files: int
    size_bytes: int
    weights: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "kind": self.kind,
            "target": self.target,
            "files": self.files,
            "size_bytes": self.size_bytes,
            "weights": self.weights,
        }


def expected_download_bytes(remote: RemoteRepo, patterns: list[str] | None) -> int:
    """本次实际会下载的字节数。

    带 ``allow_patterns`` 时只统计命中的文件——否则进度分母是整个仓库，而实际
    只会下一部分，百分比会长时间停滞再突然跳满。
    """
    if not patterns:
        return remote.total_bytes
    total = 0
    for item in remote.files:
        if any(fnmatch(item.path, pattern) for pattern in patterns):
            total += item.size
    # 文件清单可能被截断，此时宁可高估也不要让分母偏小
    return total or remote.total_bytes


def download_repo(
    repo_id: str,
    kind: str,
    target: Path,
    *,
    allow_patterns: list[str] | None = None,
    revision: str = "",
    endpoint: str = "",
    token: str = "",
    cache_dir: str = "",
    report: ProgressCallback | None = None,
    cancel: threading.Event | None = None,
    max_bytes: int = 0,
) -> DownloadResult:
    """把一个仓库下载到 ``target``，全程回报进度并响应取消。"""
    stop = cancel if cancel is not None else threading.Event()

    # 一次元数据查询换来两件事：稳定的进度分母（新文件开始时百分比才不会倒退），
    # 以及体积上限的判定。注意上限校验**不能**依赖是否接了进度回调——那是安全
    # 闸门，绕过它就等于没有。
    expected = 0
    if max_bytes > 0 or report is not None:
        try:
            remote = inspect_remote(
                repo_id, kind, endpoint=endpoint, token=token, cache_dir=cache_dir,
                revision=revision,
            )
            expected = expected_download_bytes(remote, allow_patterns)
            if max_bytes > 0 and remote.total_bytes > max_bytes:
                # 上限针对整个仓库，而不是过滤后的子集——否则"下全量"就绕过了闸门
                raise DownloadError(
                    f"仓库体积 {human_bytes(remote.total_bytes)} 超过上限 "
                    f"{human_bytes(max_bytes)}。确认 ID 无误，或调高 max_repo_gb。"
                )
        except DownloadError as exc:
            if max_bytes > 0:
                raise DownloadError(
                    f"无法确认仓库体积，已中止下载：{exc}"
                    f"（设了 max_repo_gb 上限时必须先查到体积；"
                    f"可重试，或把上限调大 / 设为 0 关闭该校验）"
                ) from exc
            logger.info("无法预取仓库体积，进度分母将按已见文件累加：%s", exc)

    if report is not None and expected:
        report("download", 0.0, f"远端共 {human_bytes(expected)}")

    with track_download_progress(report, stop) as tracker:
        tracker.set_expected_total(expected)
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:  # pragma: no cover - 依赖缺失
            raise DownloadError(f"缺少 huggingface_hub：{exc}") from exc

        try:
            path = snapshot_download(
                repo_id=repo_id,
                repo_type=kind,
                endpoint=endpoint or "https://huggingface.co",
                token=token or False,
                cache_dir=cache_dir or None,
                local_dir=str(target),
                revision=revision or None,
                allow_patterns=allow_patterns or None,
            )
        except DownloadCancelledError:
            raise
        except Exception as exc:
            raise DownloadError(_describe_hub_error(exc, repo_id)) from exc

    files = [p for p in Path(path).rglob("*") if p.is_file()]
    return DownloadResult(
        repo_id=repo_id,
        kind=kind,
        target=str(target),
        files=len(files),
        size_bytes=sum(p.stat().st_size for p in files),
        weights=len(find_weights(Path(path))),
    )


def _noop_report(_stage: str, _percent: float, _message: str) -> None:
    """默认进度回调：只落日志，供不关心进度的调用方使用。"""

    logger.info("[download] %3.0f%% %s", _percent, _message)


__all__ = [
    "DownloadCancelledError",
    "DownloadError",
    "DownloadResult",
    "KINDS",
    "KIND_DATASET",
    "KIND_MODEL",
    "LocalRepo",
    "MIN_WEIGHT_BYTES",
    "RemoteRepo",
    "RepoIdError",
    "WEIGHT_SUFFIXES",
    "build_tqdm_class",
    "dir_size",
    "download_repo",
    "expected_download_bytes",
    "find_weights",
    "human_bytes",
    "hub_env",
    "inspect_remote",
    "normalize_env",
    "parse_patterns",
    "plan_target",
    "repo_display_name",
    "scan_root",
    "track_download_progress",
    "validate_kind",
    "validate_repo_id",
]
