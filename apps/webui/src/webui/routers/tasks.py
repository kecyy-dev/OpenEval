from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from ..services.task_service import TaskService

router = APIRouter()
service = TaskService()


@router.get("")
async def list_tasks(
    status: str | None = Query(None, description="按状态过滤"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    return await service.list_tasks(status=status, limit=limit, offset=offset)


@router.get("/{task_id}")
async def get_task(task_id: str) -> dict[str, Any]:
    """任务详情 + 报告 + 样本计数。evaluator 返回 404 时这里原样透出 ``error``。"""
    return await service.get_task(task_id)


@router.post("")
async def create_task(payload: dict[str, Any]) -> dict[str, Any]:
    return await service.create_task(payload)


@router.post("/{task_id}/run")
async def run_task(task_id: str) -> dict[str, Any]:
    """执行或断点续评。evaluator 用 202 表示已入队。"""
    return await service.run_task(task_id)


@router.post("/{task_id}/cancel")
async def cancel_task(task_id: str) -> dict[str, Any]:
    return await service.cancel_task(task_id)


@router.post("/{task_id}/report")
async def rebuild_report(task_id: str) -> dict[str, Any]:
    """按当前结果重算报告。"""
    return await service.rebuild_report(task_id)


@router.get("/{task_id}/results")
async def list_results(
    task_id: str,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    return await service.task_results(task_id, limit=limit, offset=offset)


@router.get("/{task_id}/events")
async def list_events(
    task_id: str,
    limit: int = Query(500, ge=1, le=5000),
) -> dict[str, Any]:
    return await service.task_events(task_id, limit=limit)


@router.delete("/{task_id}")
async def delete_task(task_id: str) -> dict[str, Any]:
    return await service.delete_task(task_id)
