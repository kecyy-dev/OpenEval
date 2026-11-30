from __future__ import annotations

from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from ..services.report_service import ReportService

router = APIRouter()
service = ReportService()


@router.get("/{task_id}/download")
async def download_report(task_id: str) -> Response:
    async with httpx.AsyncClient() as client:
        try:
            result = await client.get(f"{service._endpoint}/reports/{task_id}/download", timeout=60)
        except httpx.RequestError as exc:
            raise HTTPException(502, "无法连接评测服务") from exc
    if not result.is_success:
        raise HTTPException(result.status_code, "报告尚未生成或无法下载")
    return Response(result.content, media_type="application/zip", headers={
        "Content-Disposition": result.headers.get("content-disposition", "attachment"),
    })


@router.get("")
async def list_reports(
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    return await service.list_reports(limit=limit, offset=offset)


@router.get("/{task_id}")
async def get_report(task_id: str) -> dict[str, Any]:
    return await service.get_report(task_id)
