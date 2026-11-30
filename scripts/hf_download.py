"""从 HuggingFace 下载模型或单个文件到本地（CLI 入口）。

与下载服务（``apps/downloader``）的关系：

* 纯逻辑（仓库 ID 校验、权重识别、目录体积、HF 环境变量装配）复用
  ``downloader.hub``，两处不会漂移。
* 本脚本保留 CLI 独有的部分：``--file`` 单文件模式、``--dest`` 语义为**最终
  目录**（服务侧 ``--dest``/``model_dir`` 是**根目录**，会自动追加仓库名）、
  停滞看门狗与 ``hf_transfer`` 开关。
* 交互式、带进度与取消的下载请用 WebUI 的「资源下载」页或下载服务 HTTP 接口。

用法::

    uv run python scripts/hf_download.py Qwen/Qwen3-4B
    uv run python scripts/hf_download.py Qwen/Qwen3-4B --mirror
    uv run python scripts/hf_download.py <repo> --file data.jsonl --dest data/datasets
    uv run openeval-cli download Qwen/Qwen3-4B
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

from common.registry import repo_root
from downloader.config import validate_endpoint
from downloader.hub import (
    MIN_WEIGHT_BYTES,
    WEIGHT_SUFFIXES,
    dir_size,
    find_weights,
    validate_repo_id,
)

DEFAULT_MIRROR = "https://hf-mirror.com"
MIRROR_CHOICES = ("official", "mirror", "custom")
DEFAULT_STALL_TIMEOUT = 180

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NO_WEIGHTS = 2
EXIT_INTERRUPTED = 130

__all__ = [
    "DEFAULT_MIRROR",
    "DEFAULT_STALL_TIMEOUT",
    "EXIT_FAILED",
    "EXIT_INTERRUPTED",
    "EXIT_NO_WEIGHTS",
    "EXIT_OK",
    "MIN_WEIGHT_BYTES",
    "WEIGHT_SUFFIXES",
    "StallMonitor",
    "default_cache_dir",
    "default_models_dir",
    "dir_size",
    "download",
    "find_weights",
    "main",
    "resolve_base",
    "target_dir",
    "target_file",
    "validate_repo_id",
]


def default_models_dir() -> Path:
    return repo_root() / "models"


def default_cache_dir() -> Path:
    return repo_root() / ".hf-cache"


def resolve_base(dest: str, models_dir: Path | None = None) -> Path:
    """解析落盘基准目录。

    ``dest`` 为空时用项目约定的 ``models/``；否则按用户指定目录处理。
    Windows 上 ``/tmp/oe`` 这类 POSIX 绝对路径会被 ``Path`` 解析到当前盘符根
    目录，此处显式识别并还原为真正的绝对路径。
    """
    if not dest:
        return (models_dir or default_models_dir()).resolve()
    candidate = Path(dest).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    # 形如 /tmp/x 或 \tmp\x 的 POSIX 风格路径在 Windows 上 is_absolute() 为
    # False（无盘符），需按锚定路径处理，避免落到当前盘根目录。
    if dest.startswith(("/", "\\")):
        return Path(Path(dest).anchor + dest.lstrip("/\\")).resolve()
    return (Path.cwd() / candidate).resolve()


def target_dir(repo_id: str, dest: str = "", models_dir: Path | None = None) -> Path:
    """规划下载目标目录。

    - 未指定 ``dest``：落到项目约定目录 ``models/<模型名>``
    - 指定了 ``dest``：作为目标**最终目录**，直接使用（不再追加模型名）

    ``--file`` 单文件模式下同样如此：``--dest D:/out`` 就是文件所在目录。
    """
    repo_id = repo_id.rstrip("/")
    base = resolve_base(dest, models_dir)
    if dest:
        return base
    return base / repo_id.split("/")[-1]


def target_file(
    repo_id: str,
    filename: str,
    dest: str = "",
    models_dir: Path | None = None,
) -> Path:
    """单文件下载的最终路径。"""
    return target_dir(repo_id, dest, models_dir) / filename


def validate_repo_id_or_exit(repo_id: str) -> str:
    """校验失败即以 EXIT_FAILED 退出，供 CLI 使用。"""
    try:
        return validate_repo_id(repo_id)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(EXIT_FAILED) from exc


class StallMonitor:
    """无进度看门狗：超过 ``timeout`` 秒目录大小没有增长则终止下载。"""

    def __init__(self, target: Path, timeout: int, interval: int = 30) -> None:
        self._target = target
        self._timeout = timeout
        self._interval = interval
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> StallMonitor:
        if self._timeout > 0:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._done.set()

    def _run(self) -> None:
        last_size = dir_size(self._target)
        last_change = time.monotonic()
        while not self._done.wait(timeout=self._interval):
            current = dir_size(self._target)
            if current > last_size:
                last_size = current
                last_change = time.monotonic()
                continue
            if time.monotonic() - last_change > self._timeout:
                print(
                    f"[ERROR] 下载停滞：{self._timeout}s 内无进展（{self._target}）",
                    flush=True,
                )
                # 线程无法优雅终止主流程，直接结束进程。
                os._exit(EXIT_FAILED)


def _apply_env(endpoint: str, token: str, cache_dir: Path, enable_transfer: bool) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1" if enable_transfer else "0"
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
    if token:
        os.environ["HUGGINGFACE_HUB_TOKEN"] = token


def download(
    repo_id: str,
    dest: str = "",
    filename: str = "",
    mirror: str | bool = False,
    token: str = "",
    stall_timeout: int = DEFAULT_STALL_TIMEOUT,
    enable_transfer: bool = False,
    models_dir: Path | None = None,
) -> Path:
    """下载模型仓库或其中的单个文件，返回落盘目录。

    未指定 ``dest`` 时落到项目约定目录（默认 ``models/``）；指定 ``dest`` 时
    该目录即为最终落点，不再自动追加模型名。
    """
    repo_id = validate_repo_id_or_exit(repo_id)

    try:
        endpoint = resolve_endpoint(mirror)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(EXIT_FAILED) from exc

    token = token or os.environ.get("HUGGINGFACE_HUB_TOKEN", "") or os.environ.get("HF_TOKEN", "")
    cache_dir = Path(os.environ.get("HF_CACHE_DIR") or default_cache_dir())
    local_dir = target_dir(repo_id, dest, models_dir)
    final_path = target_file(repo_id, filename, dest, models_dir) if filename else local_dir
    local_dir.mkdir(parents=True, exist_ok=True)

    scope = "项目约定目录" if not dest else "用户指定目录"
    print(f"[INFO] 仓库：{repo_id}")
    print(f"[INFO] 落盘位置（{scope}）：{local_dir}")
    if filename:
        print(f"[INFO] 单文件模式：{filename}")
        print(f"[INFO] 最终路径：{final_path}")
    print(f"[INFO] 缓存目录：{cache_dir}")
    print(f"[INFO] 下载源：{endpoint or 'huggingface.co'}")
    print(f"[INFO] hf_transfer：{'开启' if enable_transfer else '关闭'}")
    if token:
        print("[INFO] 使用 HuggingFace token")

    _apply_env(endpoint, token, cache_dir, enable_transfer)

    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:
        print(f"[ERROR] 缺少 huggingface_hub：{exc}", file=sys.stderr)
        raise SystemExit(EXIT_FAILED) from exc

    try:
        with StallMonitor(local_dir, stall_timeout):
            if filename:
                path = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_dir=str(local_dir),
                )
                print(f"[INFO] 已保存：{path}")
            else:
                snapshot_download(repo_id=repo_id, local_dir=str(local_dir))
                weights = find_weights(local_dir)
                if not weights:
                    print(
                        "[ERROR] 未找到权重文件（需要 .safetensors/.bin 等，"
                        f"且单文件大于 {MIN_WEIGHT_BYTES // 1024 // 1024} MiB）：{local_dir}",
                        file=sys.stderr,
                    )
                    raise SystemExit(EXIT_NO_WEIGHTS)
                print(f"[INFO] 权重文件 {len(weights)} 个，共 {dir_size(local_dir) / 1e6:.1f} MB")
    except KeyboardInterrupt:
        print("\n[INFO] 下载已中断", flush=True)
        raise SystemExit(EXIT_INTERRUPTED) from None

    print(f"[INFO] 完成：{local_dir}")
    return local_dir


def resolve_endpoint(mirror: str | bool = False) -> str:
    """确定下载源。

    ``--mirror`` 不带值时用 ``DEFAULT_MIRROR``；带值时按"预设名 or URL"处理
    （与设置页的下载源选择器一致）。``HF_ENDPOINT`` 已设时以其为准。
    """
    from downloader.config import SOURCE_MIRROR, SOURCE_OFFICIAL

    endpoint = os.environ.get("HF_ENDPOINT", "")
    if endpoint:
        return endpoint
    if mirror is True:
        return DEFAULT_MIRROR
    if isinstance(mirror, str) and mirror:
        if mirror == SOURCE_OFFICIAL:
            return ""
        if mirror == SOURCE_MIRROR:
            return DEFAULT_MIRROR
        return validate_endpoint(mirror)
    return ""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hf_download",
        description="从 HuggingFace 下载模型或文件到本地（需显式执行）",
    )
    parser.add_argument("repo_id", help="仓库 ID，如 Qwen/Qwen3-4B 或 meta-llama/Llama-3-8B")
    parser.add_argument("--dest", default="", help="目标父目录，默认 models/")
    parser.add_argument("--file", default="", help="只下载仓库中的单个文件")
    parser.add_argument(
        "-m",
        "--mirror",
        nargs="?",
        const=DEFAULT_MIRROR,
        default="",
        metavar="URL",
        help=(
            f"使用镜像源；不带值时用 {DEFAULT_MIRROR}，"
            f"也可传 official / mirror / custom 预设名或任意 https:// 地址"
        ),
    )
    parser.add_argument("--token", default="", help="HuggingFace 访问令牌（私有模型）")
    parser.add_argument(
        "--stall-timeout",
        type=int,
        default=int(os.environ.get("DOWNLOAD_STALL_TIMEOUT", DEFAULT_STALL_TIMEOUT)),
        help="无进度超时秒数，0 表示不限制",
    )
    parser.add_argument(
        "--enable-transfer",
        action="store_true",
        help="启用 hf_transfer 加速（需先 pip install hf_transfer）",
    )
    parser.add_argument("--version", action="version", version="hf_download 0.1.0")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        download(
            repo_id=args.repo_id,
            dest=args.dest,
            filename=args.file,
            mirror=args.mirror,
            token=args.token,
            stall_timeout=args.stall_timeout,
            enable_transfer=args.enable_transfer,
        )
    except SystemExit as exc:
        return int(exc.code or EXIT_OK)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
