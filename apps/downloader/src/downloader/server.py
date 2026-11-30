"""下载服务的 HTTP 接口。

分工：``hub`` 只管 HuggingFace 交互，``tasks`` 只管并发与状态机，本文件把两者
接到 HTTP 上，并把可调设置（下载目录、下载源、token）落到状态文件。
"""

from __future__ import annotations

import asyncio
import glob
import logging
import os
import platform
from pathlib import Path
from typing import Any, Literal

from common.logs import LOG_LEVELS, configure_file_logging, read_log_tail
from common.registry import CORS_ORIGINS
from common.secrets import mask_secret
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import modelscope
from .config import (
    KEY_DATASET_DIR,
    KEY_ENDPOINT,
    KEY_MIRROR_FALLBACK,
    KEY_MODEL_DIR,
    KEY_MODELSCOPE_TOKEN,
    KEY_SOURCE,
    KEY_TOKEN,
    SOURCE_CUSTOM,
    SOURCE_LABELS,
    SOURCE_MIRROR,
    SOURCE_OFFICIAL,
    SOURCE_PRESETS,
    apply_persisted,
    default_cache_dir,
    default_dataset_dir,
    default_model_dir,
    is_pinned,
    persist,
    resolve_source,
    settings,
    source_is_pinned,
    validate_endpoint,
)
from .hub import (
    DownloadError,
    RepoIdError,
    inspect_remote,
    parse_patterns,
    plan_target,
    scan_root,
    validate_kind,
    validate_repo_id,
)
from .source_check import check_source, enrich_for_comparison, equivalent
from .tasks import DownloadManager, DuplicateTaskError, QueueFullError

logger = logging.getLogger(__name__)

TOKEN_MASK = "********"


class ConfigUpdate(BaseModel):
    model_dir: str | None = None
    dataset_dir: str | None = None
    source: str | None = None
    endpoint: str | None = None
    token: str | None = None
    clear_token: bool = False
    modelscope_token: str | None = None
    clear_modelscope_token: bool = False
    mirror_fallback_enabled: bool | None = None


class DownloadRequest(BaseModel):
    repo_id: str = Field(min_length=1)
    kind: str = "model"
    allow_patterns: list[str] | str | None = None
    revision: str = ""
    selected_files: list[str] | None = Field(default=None, min_length=1, max_length=5000)
    source: Literal["official", "mirror", "modelscope"] | None = None
    reference_source: Literal["official", "mirror", "modelscope"] | None = None
    reference_sha: str = Field(default="", max_length=128)
    expected_sha: str = Field(default="", max_length=128)


class InspectRequest(BaseModel):
    repo_id: str = Field(min_length=1)
    kind: str = "model"
    revision: str = ""
    source: Literal["official", "mirror", "modelscope", "auto"] | None = None


def source_options() -> list[dict[str, str]]:
    """供 UI 渲染下拉框，保证前后端的选项不会漂移。"""
    return [
        {
            "value": SOURCE_OFFICIAL,
            "label": SOURCE_LABELS[SOURCE_OFFICIAL],
            "url": "",
        },
        {
            "value": SOURCE_MIRROR,
            "label": SOURCE_LABELS[SOURCE_MIRROR],
            "url": SOURCE_PRESETS[SOURCE_MIRROR],
        },
        {
            "value": SOURCE_CUSTOM,
            "label": SOURCE_LABELS[SOURCE_CUSTOM],
            "url": "",
        },
    ]


def _apply_source(body: ConfigUpdate) -> dict[str, Any]:
    """落下载源设置。

    ``source`` 与 ``endpoint`` 可以一起提交（选"自定义"时同时带上地址）。
    选预设时**不清空**已存的 ``endpoint``，方便来回切换。

    先算出目标状态并校验，通过后才赋值 + 落盘——否则一次被拒绝的请求会留下
    ``source=custom`` + 空地址这种自相矛盾的持久化状态。
    """
    if body.source is None and body.endpoint is None:
        return {}
    if source_is_pinned():
        raise HTTPException(
            status_code=400,
            detail="HF_ENDPOINT / OPE_DOWNLOADER_ENDPOINT 已设置，下载源由环境变量锁定",
        )

    new_source = settings.source
    if body.source is not None:
        raw = body.source.strip().lower()
        if raw not in (SOURCE_OFFICIAL, SOURCE_MIRROR, SOURCE_CUSTOM):
            raise HTTPException(
                status_code=400,
                detail=f"未知下载源：{body.source}"
                f"（应为 {SOURCE_OFFICIAL}/{SOURCE_MIRROR}/{SOURCE_CUSTOM}）",
            )
        new_source = raw
    elif body.endpoint is not None:
        # 只填地址没选模式时，默认理解为"自定义"
        new_source = SOURCE_CUSTOM

    new_endpoint = settings.endpoint
    if body.endpoint is not None:
        try:
            new_endpoint = validate_endpoint(body.endpoint)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    if new_source == SOURCE_CUSTOM and not new_endpoint:
        raise HTTPException(status_code=400, detail="选择自定义下载源时必须填写地址")

    changed: dict[str, Any] = {}
    if new_source != settings.source:
        settings.source = new_source
        persist(KEY_SOURCE, new_source)
        changed["source"] = new_source
    if new_endpoint != settings.endpoint:
        settings.endpoint = new_endpoint
        persist(KEY_ENDPOINT, new_endpoint)
        changed["endpoint"] = new_endpoint
    return changed


def _setup_logging() -> logging.Logger:
    return configure_file_logging("downloader", settings.log_file, settings.log_level)


def _normalize_dir(raw: str) -> str:
    """规整目录输入。空串必须拒绝——``abspath("")`` 会退化成当前工作目录。"""
    cleaned = (raw or "").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="目录不能为空")
    path = os.path.abspath(os.path.expanduser(cleaned))
    if not os.path.isdir(path):
        raise HTTPException(
            status_code=400,
            detail=f"目录不存在或不是目录：{path}。请先创建该目录或改用已存在的路径。",
        )
    return path


def create_app(manager: DownloadManager | None = None) -> FastAPI:
    log = _setup_logging()
    restored = apply_persisted()
    if restored:
        log.info("Restored persisted settings: %s", ", ".join(restored))

    # 根目录不存在时自动创建：用户可能刚改完配置就想下载
    for path in (settings.model_dir, settings.dataset_dir):
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log.warning("无法创建下载根目录 %s：%s", path, exc)

    downloads = manager or DownloadManager(
        max_concurrent=settings.max_concurrent, max_history=settings.max_history
    )

    app = FastAPI(title="OpenEval Downloader", version="0.1.0")
    app.state.manager = downloads
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    def root_for(kind: str) -> str:
        return settings.dataset_dir if kind == "dataset" else settings.model_dir

    @app.get("/health")
    async def health():
        summary = downloads.summary()
        return {
            "status": "ok",
            "active": summary["active"],
            "running": summary["running"],
            "pending": summary["pending"],
            "max_concurrent": summary["max_concurrent"],
            "hub_version": _hub_version(),
        }

    @app.get("/ready")
    async def ready():
        return {"status": "ready", "ready": True}

    @app.get("/search")
    async def search(
        query: str = Query(min_length=1, max_length=200),
        kind: Literal["model", "dataset", "all"] = "model",
        limit: int = Query(20, ge=1, le=50),
    ) -> dict[str, Any]:
        from .search import search_resources

        result = await search_resources(
            query, limit, SOURCE_PRESETS[SOURCE_MIRROR], settings.token,
            settings.modelscope_token, kind=kind,
            mirror_fallback_enabled=settings.mirror_fallback_enabled,
        )
        if result.get("unavailable"):
            raise HTTPException(502, "所有来源的搜索均暂不可用，请稍后重试")
        return result

    @app.get("/info")
    async def info():
        return {
            "server": {
                "name": "OpenEval Downloader",
                "version": "0.1.0",
                "host": settings.host,
                "port": settings.port,
                "python": platform.python_version(),
            },
            "hub": {
                "version": _hub_version(),
                "cache_dir": settings.cache_dir,
                **resolve_source().to_dict(),
            },
            "dirs": _dirs_payload(),
            "limits": {
                "max_concurrent": settings.max_concurrent,
                "max_repo_gb": settings.max_repo_gb,
                "max_history": settings.max_history,
            },
        }

    @app.post("/credentials/{provider}")
    async def reveal_credential(provider: str):
        from fastapi.responses import JSONResponse
        if provider not in {"hf", "ms"}:
            raise HTTPException(404, "下载来源不存在")
        return JSONResponse({"token": settings.token if provider == "hf"
                             else settings.modelscope_token}, headers={"Cache-Control": "no-store"})

    @app.get("/config")
    async def get_config():
        payload = _dirs_payload()
        payload.update(
            {
                # 用户填写的自定义地址（切换到官方/镜像时仍保留，便于来回切换）
                "endpoint": settings.endpoint,
                "source_options": source_options(),
                "has_token": bool(settings.token),
                "token_masked": mask_secret(settings.token),
                "modelscope_token_masked": mask_secret(settings.modelscope_token),
                "has_modelscope_token": bool(settings.modelscope_token),
                "mirror_fallback_enabled": settings.mirror_fallback_enabled,
                "mirror_fallback_locked": is_pinned(KEY_MIRROR_FALLBACK),
                "token": TOKEN_MASK if settings.token else "",
                "cache_dir": settings.cache_dir,
                "default_cache_dir": default_cache_dir(),
                "max_concurrent": settings.max_concurrent,
                "max_repo_gb": settings.max_repo_gb,
                **resolve_source().to_dict(),
            }
        )
        return payload

    @app.post("/config")
    async def update_config(body: ConfigUpdate):
        changed: dict[str, Any] = {}

        if body.mirror_fallback_enabled is not None:
            if (is_pinned(KEY_MIRROR_FALLBACK)
                    and body.mirror_fallback_enabled != settings.mirror_fallback_enabled):
                raise HTTPException(400, "镜像回退由环境变量配置，不能在页面覆盖")
            settings.mirror_fallback_enabled = body.mirror_fallback_enabled
            persist(KEY_MIRROR_FALLBACK, settings.mirror_fallback_enabled)
            changed[KEY_MIRROR_FALLBACK] = settings.mirror_fallback_enabled

        if body.model_dir is not None:
            path = _normalize_dir(body.model_dir)
            if path == settings.model_dir:
                changed["model_dir"] = path
            elif is_pinned(KEY_MODEL_DIR):
                raise HTTPException(
                    status_code=400,
                    detail="OPE_DOWNLOADER_MODEL_DIR 已设置，下载目录由环境变量锁定",
                )
            else:
                settings.model_dir = path
                persist(KEY_MODEL_DIR, path)
                changed["model_dir"] = path

        if body.dataset_dir is not None:
            path = _normalize_dir(body.dataset_dir)
            if path == settings.dataset_dir:
                changed["dataset_dir"] = path
            elif is_pinned(KEY_DATASET_DIR):
                raise HTTPException(
                    status_code=400,
                    detail="OPE_DOWNLOADER_DATASET_DIR 已设置，下载目录由环境变量锁定",
                )
            else:
                settings.dataset_dir = path
                persist(KEY_DATASET_DIR, path)
                changed["dataset_dir"] = path

        if body.clear_token:
            settings.token = ""
            persist(KEY_TOKEN, "")
            changed["token"] = ""
        elif body.token is not None:
            settings.token = body.token.strip()
            persist(KEY_TOKEN, settings.token)
            changed["token"] = TOKEN_MASK if settings.token else ""

        if body.clear_modelscope_token or body.modelscope_token is not None:
            if is_pinned(KEY_MODELSCOPE_TOKEN):
                raise HTTPException(400, "ModelScope 令牌由环境变量配置，不能在页面覆盖")
            settings.modelscope_token = "" if body.clear_modelscope_token else (
                body.modelscope_token or "").strip()
            persist(KEY_MODELSCOPE_TOKEN, settings.modelscope_token)
            changed["modelscope_token"] = TOKEN_MASK if settings.modelscope_token else ""

        changed.update(_apply_source(body))

        if changed:
            log.info("Config updated: %s", changed)
            _ensure_roots()
        return {"updated": changed, "config": await get_config()}

    @app.get("/dirs")
    async def list_dirs():
        return _dirs_payload()

    @app.get("/local")
    async def list_local(
        kind: str = Query("model", description="model 或 dataset"),
    ):
        """列出已下载到本地的资源。"""
        try:
            kind = validate_kind(kind)
        except (DownloadError, RepoIdError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        root = root_for(kind)
        return {
            "kind": kind,
            "directory": root,
            "count": len(scan_root(root, kind)),
            "repos": [r.to_dict() for r in scan_root(root, kind)],
        }

    @app.post("/sources")
    async def available_sources(body: DownloadRequest) -> dict[str, Any]:
        """只返回已验证的可选源；保留各来源失败原因供界面解释。"""
        try:
            repo_id, kind = validate_repo_id(body.repo_id), validate_kind(body.kind)
        except RepoIdError as exc:
            raise HTTPException(400, str(exc)) from exc
        async def probe(source: str) -> dict[str, Any]:
            return await check_source(source, repo_id, kind, token=(settings.modelscope_token
                         if source == "modelscope" else settings.token),
                         revision=body.revision, selected_files=body.selected_files)

        checks = list(await asyncio.gather(*(
            probe(source) for source in (SOURCE_OFFICIAL, "modelscope")
        )))
        if (body.source == SOURCE_MIRROR or body.reference_source == SOURCE_MIRROR
                or (settings.mirror_fallback_enabled and not checks[0]["available"])):
            checks.append(await probe(SOURCE_MIRROR))
        if body.reference_source:
            await enrich_for_comparison(checks, repo_id, kind, settings.token)
            reference = next(c for c in checks if c["value"] == body.reference_source)
            if body.reference_sha and reference.get("sha") != body.reference_sha:
                reference.update(available=False, message="预览版本已变化，请重新查看文件")
            for check in checks:
                if check["value"] != reference["value"] and not equivalent(reference, check):
                    check.update(available=False, status="unconfirmed",
                                 message="无法确认与预览来源内容一致，不能替代下载")
        # 文件哈希仅供服务端比对，界面只接收核验结论。
        visible = [{k: v for k, v in c.items() if k != "files"} for c in checks]
        return {"repo_id": repo_id, "kind": kind,
                "sources": [check for check in visible if check["available"]], "checks": visible}

    @app.post("/inspect")
    async def inspect(body: InspectRequest):
        """查询远端仓库的文件清单与体积，不下载。"""
        try:
            if body.source == "modelscope":
                remote_ms = await modelscope.inspect_async(
                    body.repo_id, body.kind, settings.modelscope_token, body.revision)
                return {**remote_ms, "files": remote_ms["files"][:500],
                        "truncated": len(remote_ms["files"]) > 500}
            endpoint = resolve_source().url
            if body.source == "auto":
                verified = await available_sources(DownloadRequest(
                    repo_id=body.repo_id, kind=body.kind, revision=body.revision,
                ))
                if not verified["sources"]:
                    raise DownloadError("官方源与镜像源均未通过验证，请稍后重试")
                chosen = next((c for c in verified["sources"] if c["value"] != "modelscope"), None)
                if chosen is None:
                    ms = await modelscope.inspect_async(
                        body.repo_id, body.kind, settings.modelscope_token, body.revision)
                    return {**ms, "files": ms["files"][:500], "truncated": len(ms["files"]) > 500}
                endpoint = chosen["url"]
            elif body.source:
                endpoint = SOURCE_PRESETS[body.source]
            remote = await asyncio.to_thread(
                inspect_remote,
                body.repo_id,
                body.kind,
                endpoint=endpoint,
                token=settings.token,
                cache_dir=settings.cache_dir,
                revision=body.revision,
            )
        except (DownloadError, RepoIdError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return remote.to_dict()

    @app.post("/download", status_code=202)
    async def start_download(body: DownloadRequest):
        """启动下载任务，立即返回；进度经 ``/downloads/tasks/{id}`` 轮询。"""
        try:
            kind = validate_kind(body.kind)
            repo_id = validate_repo_id(body.repo_id)
            patterns = parse_patterns(body.allow_patterns)
            if body.selected_files is not None:
                for file in body.selected_files:
                    parts = file.split("/")
                    if (not file or "\\" in file or ":" in file or any(ord(c) < 32 for c in file)
                            or any(part in {"", ".", ".."} for part in parts)):
                        raise RepoIdError("选定文件必须是仓库内的相对文件路径")
                patterns = [glob.escape(file) for file in dict.fromkeys(body.selected_files)]
            root = root_for(kind)
            target = plan_target(("modelscope--" + repo_id.replace("/", "--"))
                                 if body.source == "modelscope" else repo_id, root)
        except (DownloadError, RepoIdError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        endpoint = resolve_source().url
        revision = body.revision.strip()
        if body.source:
            check = await check_source(
                body.source, repo_id, kind, token=(settings.modelscope_token
                if body.source == "modelscope" else settings.token),
                revision=revision, selected_files=body.selected_files,
            )
            if not check["available"]:
                raise HTTPException(400, f"{check['label']}：{check['message']}；请重新选择下载源")
            if body.expected_sha and body.expected_sha != check["sha"]:
                raise HTTPException(409, "来源版本已变化，请重新选择下载源")
            if body.reference_source:
                verified = await available_sources(body)
                if body.source not in {c["value"] for c in verified["sources"]}:
                    raise HTTPException(409, "来源内容与预览不一致，请重新检查")
            endpoint = check["url"]
            revision = (check.get("revision", "master")
                        if body.source == "modelscope" else check["sha"])

        try:
            task = downloads.submit(
                repo_id=repo_id,
                kind=kind,
                target=target,
                allow_patterns=patterns,
                revision=revision,
                endpoint=endpoint,
                token=(settings.modelscope_token
                       if body.source == "modelscope" else settings.token),
                cache_dir=settings.cache_dir,
                max_bytes=settings.max_repo_gb * 1024**3,
                **({"source": "modelscope", "manifest_hash": check["sha"],
                    } if body.source == "modelscope" else {}),
            )
        except DuplicateTaskError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc))

        log.info("Download queued: %s (%s) -> %s", repo_id, kind, target)
        return task.to_dict()

    @app.get("/tasks")
    async def list_tasks():
        return {
            "summary": downloads.summary(),
            "tasks": [t.to_dict() for t in downloads.list_tasks()],
        }

    @app.get("/tasks/{task_id}")
    async def get_task(task_id: str):
        task = downloads.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{task_id}")
        return task.to_dict()

    @app.post("/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str):
        task = downloads.cancel(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"任务不存在：{task_id}")
        return task.to_dict()

    @app.post("/tasks/{task_id}/remove")
    async def remove_task(task_id: str):
        """从历史中移除已结束的任务。

        刻意用 POST 而非 DELETE：WebUI 作为 BFF 的 CORS 白名单限定
        ``GET/POST/OPTIONS``，为一次清理动作放宽策略不值得。
        """
        if not downloads.remove(task_id):
            raise HTTPException(status_code=404, detail=f"任务不存在：{task_id}")
        return {"status": "removed", "id": task_id}

    @app.post("/tasks/clear")
    async def clear_tasks():
        return {"removed": downloads.clear_finished()}

    log_path = Path(settings.log_file)

    @app.get("/logs")
    async def get_logs(
        tail: int = Query(50, ge=1, le=10000, description="Number of recent lines"),
        level: str | None = Query(
            None, description=f"Filter by level ({', '.join(LOG_LEVELS)})"
        ),
    ):
        result = read_log_tail(log_path, tail, level)
        return {
            "lines": result.lines,
            "total": result.total,
            "scanned": result.scanned,
            "truncated": result.truncated,
            "file": str(log_path),
        }

    @app.on_event("shutdown")
    async def shutdown() -> None:
        downloads.shutdown()

    log.info(
        "Downloader ready — model_dir=%s dataset_dir=%s source=%s (%s)",
        settings.model_dir,
        settings.dataset_dir,
        settings.source,
        resolve_source().display,
    )
    return app


def _dirs_payload() -> dict[str, Any]:
    """两个根目录的当前值、默认值与来源标记。"""
    return {
        "model_dir": settings.model_dir,
        "model_dir_default": default_model_dir(),
        "model_dir_is_default": _same(settings.model_dir, default_model_dir()),
        "model_dir_pinned": is_pinned(KEY_MODEL_DIR),
        "dataset_dir": settings.dataset_dir,
        "dataset_dir_default": default_dataset_dir(),
        "dataset_dir_is_default": _same(settings.dataset_dir, default_dataset_dir()),
        "dataset_dir_pinned": is_pinned(KEY_DATASET_DIR),
    }


def _same(left: str, right: str) -> bool:
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def _ensure_roots() -> None:
    for path in (settings.model_dir, settings.dataset_dir):
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("无法创建下载根目录 %s：%s", path, exc)


def _hub_version() -> str:
    try:
        import huggingface_hub

        return str(huggingface_hub.__version__)
    except Exception:
        return "unavailable"


__all__ = ["ConfigUpdate", "DownloadRequest", "InspectRequest", "create_app"]
