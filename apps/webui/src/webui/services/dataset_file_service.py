"""通过 HTTP 转发数据文件，WebUI 不直接访问评测服务的文件系统。"""
from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..config import settings


async def _check_response(response: httpx.Response) -> None:
    if response.is_success:
        return
    await response.aread()
    try:
        detail = response.json().get("detail", "数据文件操作失败")
    except ValueError:
        detail = "数据文件操作失败"
    raise HTTPException(response.status_code, detail)


async def upload_file(request: Request, filename: str) -> JSONResponse:
    """流式转发请求体，大小限制及独占发布由评测服务检查。"""
    try:
        async with httpx.AsyncClient(timeout=300) as client:
            response = await client.post(
                f"{settings.evaluator_endpoint}/datasets/upload", params={"filename": filename},
                content=request.stream(), headers={"Content-Type": "application/octet-stream"},
            )
            await _check_response(response)
            return JSONResponse(response.json(), status_code=response.status_code)
    except httpx.HTTPError as exc:
        raise HTTPException(503, "无法连接评测服务，请稍后重试") from exc


async def download_file(file: str) -> StreamingResponse:
    """保留附件响应头和原始字节，下载结束或中断时关闭上游连接。"""
    client = httpx.AsyncClient(timeout=300)
    response: httpx.Response | None = None
    try:
        response = await client.send(client.build_request(
            "GET", f"{settings.evaluator_endpoint}/datasets/file", params={"file": file}
        ), stream=True)
        await _check_response(response)
    except Exception as exc:
        if response is not None:
            await response.aclose()
        await client.aclose()
        if isinstance(exc, httpx.HTTPError):
            raise HTTPException(503, "无法连接评测服务，请稍后重试") from exc
        raise

    async def chunks() -> AsyncIterator[bytes]:
        try:
            async for chunk in response.aiter_bytes():
                yield chunk
        finally:
            await response.aclose()
            await client.aclose()

    headers = {key: response.headers[key] for key in ("content-type", "content-disposition")
               if key in response.headers}
    return StreamingResponse(chunks(), headers=headers)
