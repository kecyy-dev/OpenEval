"""ModelScope 独立适配器；不借用 HF endpoint、环境变量或凭据。"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from .hub import (
    DownloadCancelledError,
    DownloadError,
    DownloadResult,
    find_weights,
    validate_kind,
    validate_repo_id,
)

ENDPOINT = "https://modelscope.cn"
POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="modelscope-metadata")
SLOTS = threading.BoundedSemaphore(4)


def client(token: str = "") -> Any:
    from modelscope_hub import HubApi
    from modelscope_hub._legacy_api import LegacyClient
    from modelscope_hub._openapi import OpenAPIClient

    api = HubApi(endpoint=ENDPOINT, token=token)
    # 仅配置此实例；锁定 SDK 次版本以约束适配层接口。
    api._openapi = OpenAPIClient(api._config, timeout=6, max_retries=0)
    api._legacy = LegacyClient(token=token, endpoint=ENDPOINT, timeout=6, max_retries=0)
    return api


def safe_file(path: str) -> str:
    if (not path or "\\" in path or ":" in path or any(ord(c) < 32 for c in path)
            or any(part in {"", ".", ".."} for part in path.split("/"))):
        raise DownloadError("来源返回了不安全的文件路径")
    return path


def hashes(sha256: str | None, blob: str | None) -> dict[str, str]:
    result = {}
    if isinstance(sha256, str) and re.fullmatch(r"[a-fA-F0-9]{64}", sha256):
        result["sha256"] = sha256.lower()
    if isinstance(blob, str) and re.fullmatch(r"[a-fA-F0-9]{40}", blob):
        result["git_sha1"] = blob.lower()
    return result


def inspect(repo_id: str, kind: str, token: str = "", revision: str = "") -> dict[str, Any]:
    repo_id, kind = validate_repo_id(repo_id), validate_kind(kind)
    api = client(token)
    try:
        info = api.get_repo(repo_id, kind)
        if info.repo_id != repo_id:
            raise DownloadError("ModelScope 返回的仓库身份不匹配")
        if (info.gated or info.private) and not token:
            raise DownloadError("ModelScope 仓库需要独立访问令牌或授权")
        entries = api.list_repo_files(repo_id, kind, revision=revision or "master")
        files = [{"path": safe_file(f.path), "size": int(f.size),
                  "hashes": hashes(f.sha256, f.blob_id)} for f in entries if not f.is_dir]
        if not files or len({f["path"] for f in files}) != len(files):
            raise DownloadError("ModelScope 未返回完整有效的文件清单")
        if any(f["size"] < 0 for f in files):
            raise DownloadError("ModelScope 返回了无效文件大小")
        digest = hashlib.sha256(json.dumps(sorted(files, key=lambda f: f["path"]),
                                          sort_keys=True).encode()).hexdigest()
        return {"repo_id": repo_id, "kind": kind, "source": "modelscope", "files": files,
                "file_count": len(files), "listed_files": len(files), "truncated": False,
                "total_bytes": sum(f["size"] for f in files), "gated": bool(info.gated),
                "private": bool(info.private), "downloads": info.downloads,
                "sha": digest, "revision": revision or "master"}
    except DownloadError:
        raise
    except Exception:
        raise DownloadError("ModelScope 仓库或文件读取失败，请检查仓库、网络及独立令牌权限"
                            ) from None


async def inspect_async(*args: Any, **kwargs: Any) -> dict[str, Any]:
    # 硬限制后台线程，超时请求不继续堆积新的阻塞 SDK 工作。
    if not SLOTS.acquire(blocking=False):
        raise DownloadError("ModelScope 元数据查询繁忙，请稍后重试")

    def run() -> dict[str, Any]:
        try:
            return inspect(*args, **kwargs)
        finally:
            SLOTS.release()

    future = POOL.submit(run)
    wrapped = asyncio.wrap_future(future)
    wrapped.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
    try:
        return await asyncio.wait_for(asyncio.shield(wrapped), timeout=10)
    except TimeoutError:
        raise DownloadError("ModelScope 元数据查询超时") from None


def download(*, repo_id: str, kind: str, target: Path, token: str = "",
             revision: str = "", manifest_hash: str = "", allow_patterns: list[str] | None = None,
             report: Any = None, cancel: threading.Event | None = None,
             max_bytes: int = 0, **_: Any) -> dict[str, Any]:
    stop = cancel if cancel is not None else threading.Event()
    if stop.is_set():
        raise DownloadCancelledError("已取消")
    info = inspect(repo_id, kind, token, revision)
    if manifest_hash and info["sha"] != manifest_hash:
        raise DownloadError("ModelScope 文件清单已变化，请重新预览并提交下载")
    if max_bytes and info["total_bytes"] > max_bytes:
        raise DownloadError("ModelScope 仓库体积超过下载上限")
    selected = [f for f in info["files"] if not allow_patterns
                or any(fnmatchcase(f["path"], pattern) for pattern in allow_patterns)]
    if not selected:
        raise DownloadError("没有匹配的下载文件")
    base = target.resolve()
    for f in selected:
        if not (base / f["path"]).resolve().is_relative_to(base):
            raise DownloadError("目标文件路径越出下载目录")
    total = sum(f["size"] for f in selected)
    lock = threading.Lock()
    done = 0
    from modelscope_hub._download import ProgressCallback

    class Progress(ProgressCallback):
        def __init__(self, filename: str, file_size: int) -> None:
            if stop.is_set():
                raise DownloadCancelledError("已取消")
            super().__init__(filename, file_size)

        def update(self, size: int) -> None:
            nonlocal done
            if stop.is_set():
                raise DownloadCancelledError("已取消")
            with lock:
                done += max(0, size)
                if report:
                    report("download", min(99, done * 100 / max(total, 1)),
                           f"ModelScope：{min(done, total)} / {total} 字节")

    try:
        client(token).download_repo(
            repo_id, kind, revision=info["revision"], local_dir=target,
            file_list=[{"Path": f["path"], "Size": f["size"],
                        "Sha256": f["hashes"].get("sha256"), "Type": "blob"} for f in selected],
            progress_callbacks=[Progress], max_workers=2,
        )
    except Exception:
        if stop.is_set():
            raise DownloadCancelledError("已取消") from None
        raise DownloadError("ModelScope 下载失败；已完成文件与缓存保留，可重试") from None
    if stop.is_set():
        raise DownloadCancelledError("已取消")
    # SDK 负责 SHA256 校验；额外核对已选文件完整落盘与大小。
    for f in selected:
        path = base / f["path"]
        if not path.is_file() or path.stat().st_size != f["size"]:
            raise DownloadError("ModelScope 下载结果不完整或文件大小不符")
    return {**DownloadResult(repo_id=repo_id, kind=kind, target=str(target), files=len(selected),
                            size_bytes=total, weights=len(find_weights(target))).to_dict(),
            "source": "modelscope", "manifest_hash": info["sha"]}
