from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from ..services.download_service import DownloadService

router = APIRouter()
service = DownloadService()


@router.get("/search")
async def search(query: str = Query(min_length=1, max_length=200), kind: str = "model",
                 limit: int = Query(20, ge=1, le=50)) -> dict[str, Any]:
    return await service.search(query, kind, limit)


@router.get("/health")
async def health() -> dict[str, Any]:
    return await service.health()


@router.get("/info")
async def info() -> dict[str, Any]:
    return await service.info()


@router.get("/config")
async def get_config() -> dict[str, Any]:
    return await service.config()


@router.post("/credentials/{provider}")
async def reveal_credential(provider: str) -> dict[str, Any]:
    from fastapi import HTTPException
    if provider not in {"hf", "ms"}:
        raise HTTPException(404, "下载来源不存在")
    return await service._post(f"/credentials/{provider}")


@router.post("/config")
async def update_config(payload: dict[str, Any]) -> dict[str, Any]:
    return await service.update_config(payload)


@router.get("/dirs")
async def dirs() -> dict[str, Any]:
    return await service.dirs()


@router.get("/local")
async def local(kind: str = Query("model", description="model 或 dataset")) -> dict[str, Any]:
    return await service.local(kind)


@router.post("/inspect")
async def inspect(payload: dict[str, Any]) -> dict[str, Any]:
    return await service.inspect(
        payload.get("repo_id", ""), payload.get("kind", "model"), payload.get("revision", ""),
        **({"source": payload["source"]} if "source" in payload else {}),
    )


@router.post("/sources")
async def sources(payload: dict[str, Any]) -> dict[str, Any]:
    return await service.sources(payload)


@router.post("")
async def start_download(payload: dict[str, Any]) -> dict[str, Any]:
    """启动下载任务，立即返回；进度经 ``/api/downloads/tasks/{id}`` 轮询。"""
    return await service.start(payload)


@router.get("/tasks")
async def list_tasks() -> dict[str, Any]:
    return await service.tasks()


@router.post("/tasks/clear")
async def clear_tasks() -> dict[str, Any]:
    return await service.clear_finished()


@router.get("/tasks/{task_id}")
async def get_task(task_id: str) -> dict[str, Any]:
    return await service.task(task_id)


@router.post("/tasks/{task_id}/cancel")
async def cancel_task(task_id: str) -> dict[str, Any]:
    return await service.cancel(task_id)


@router.post("/tasks/{task_id}/remove")
async def remove_task(task_id: str) -> dict[str, Any]:
    """从历史中移除已结束的任务。

    刻意用 POST 而非 DELETE——WebUI 的 CORS 白名单限定
    ``GET/POST/OPTIONS``，为一次清理动作放宽策略不值得。
    """
    return await service.remove(task_id)


@router.get("/logs")
async def log_tail(
    tail: int = Query(100, ge=1, le=10000, description="Number of tail lines"),
    level: str = Query("", description="Filter by log level"),
) -> dict[str, Any]:
    return await service.log_tail(tail, level)
