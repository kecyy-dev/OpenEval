"""数据映射 API：源目录由服务配置约束，构建仅发布新数据集。"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import Field

from .. import data_mapping
from ..config import settings
from ..data_mapping import MappingRequest, SourceRequest


class RecordsRequest(SourceRequest):
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=1, le=50)


async def _roots(request: Request) -> list[Path]:
    """每次从下载服务读取目录，目录调整后立即生效，不回退扩大检索范围。"""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(f"{settings.downloader_endpoint.rstrip('/')}/config")
            response.raise_for_status()
            directory = response.json().get("dataset_dir")
            if not isinstance(directory, str) or not directory.strip():
                raise ValueError("下载目录未配置")
        return [Path(directory).resolve()]
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(503, "无法读取数据集下载目录，请检查下载服务") from exc


def build_router() -> APIRouter:
    router = APIRouter(prefix="/data-mapping", tags=["data-mapping"])

    @router.get("/files")
    async def files(request: Request, query: str = Query("", max_length=200)) -> dict[str, Any]:
        return await asyncio.to_thread(data_mapping.catalog, await _roots(request), query)

    @router.post("/analyze")
    async def analyze(request: Request, payload: SourceRequest) -> dict[str, Any]:
        return await asyncio.to_thread(data_mapping.analyze, await _roots(request), payload)

    @router.post("/preview")
    async def preview(request: Request, payload: MappingRequest) -> dict[str, Any]:
        return await asyncio.to_thread(data_mapping.preview, await _roots(request), payload)

    @router.post("/records")
    async def records(request: Request, payload: RecordsRequest) -> dict[str, Any]:
        return await asyncio.to_thread(
            data_mapping.records_preview, await _roots(request), payload,
            payload.offset, payload.limit
        )

    @router.post("/build")
    async def build(request: Request, payload: MappingRequest) -> dict[str, Any]:
        return await asyncio.to_thread(data_mapping.build, await _roots(request),
                                       Path(request.app.state.dataset_dir), payload)

    return router
