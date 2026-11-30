"""JSON / JSONL 文件上传、原文件下载与全量字段检查。"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import Field

from ..data_mapping import SourceRequest, check_fields, records_preview
from ..dataset_files import download_source, save_upload, validate_filename
from ..datasets import MAX_DATASET_BYTES


class DatasetRecordsRequest(SourceRequest):
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=10, ge=1, le=50)


def build_router() -> APIRouter:
    router = APIRouter(prefix="/datasets", tags=["datasets"])

    @router.post("/upload", status_code=201)
    async def upload(request: Request, filename: str = Query(min_length=1, max_length=200)
                     ) -> dict[str, Any]:
        validate_filename(filename)
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_DATASET_BYTES:
                raise HTTPException(413, "文件超过 100 MB，请先拆分")
            raw.extend(chunk)
        try:
            return await asyncio.to_thread(
                save_upload, Path(request.app.state.dataset_dir), filename, bytes(raw)
            )
        except FileExistsError as exc:
            raise HTTPException(409, "同名文件已存在，请重命名后上传") from exc

    @router.get("/file")
    async def download(request: Request, file: str = Query(min_length=1, max_length=1000)
                       ) -> FileResponse:
        try:
            path = await asyncio.to_thread(
                download_source, Path(request.app.state.dataset_dir), file
            )
        except FileNotFoundError as exc:
            raise HTTPException(404, "数据文件不存在") from exc
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")

    @router.post("/records")
    async def records(request: Request, payload: DatasetRecordsRequest) -> dict[str, Any]:
        return await asyncio.to_thread(
            records_preview, [Path(request.app.state.dataset_dir)], payload,
            payload.offset, payload.limit,
        )

    @router.post("/check")
    async def check(request: Request, payload: SourceRequest) -> dict[str, Any]:
        return await asyncio.to_thread(check_fields, [Path(request.app.state.dataset_dir)], payload)

    return router
