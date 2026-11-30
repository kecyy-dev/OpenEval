from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..services import dataset_file_service
from ..services.evaluator_service import EvaluatorService
from ..services.task_service import TaskService

router = APIRouter()
service = EvaluatorService()
tasks = TaskService()


@router.get("/task-types")
async def task_types() -> dict[str, Any]:
    return await tasks._request("GET", "/task-types")


@router.get("/status")
async def get_status() -> dict[str, Any]:
    return await service.get_status()


@router.get("/info")
async def get_info() -> dict[str, Any]:
    return await service.get_info()


@router.get("/datasets")
async def list_datasets() -> dict[str, Any]:
    """可用数据集。建任务表单的数据集下拉框数据源。"""
    return await tasks.datasets()


@router.post("/datasets/open-directory")
async def open_dataset_directory() -> dict[str, str]:
    from fastapi import HTTPException

    from ..services.local_directories import open_directory
    result = await tasks.datasets()
    if result.get("error"):
        raise HTTPException(503, result["error"])
    try:
        return open_directory(result.get("dataset_dir", ""))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/datasets/upload", status_code=201)
async def upload_dataset(request: Request, filename: str = Query(min_length=1, max_length=200)
                         ) -> JSONResponse:
    return await dataset_file_service.upload_file(request, filename)


@router.get("/datasets/file")
async def download_dataset(file: str = Query(min_length=1, max_length=1000)) -> StreamingResponse:
    return await dataset_file_service.download_file(file)


@router.post("/datasets/records")
async def dataset_records(payload: dict[str, Any]) -> dict[str, Any]:
    return await tasks._request("POST", "/datasets/records", payload=payload)


@router.post("/datasets/check")
async def check_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    return await tasks._request("POST", "/datasets/check", payload=payload, timeout=300)


@router.get("/data-mapping/files")
async def mapping_files(query: str = Query("", max_length=200)) -> dict[str, Any]:
    return await tasks._request("GET", "/data-mapping/files", params={"query": query})


@router.post("/data-mapping/analyze")
async def mapping_analyze(payload: dict[str, Any]) -> dict[str, Any]:
    return await tasks._request("POST", "/data-mapping/analyze", payload=payload)


@router.post("/data-mapping/preview")
async def mapping_preview(payload: dict[str, Any]) -> dict[str, Any]:
    return await tasks._request("POST", "/data-mapping/preview", payload=payload)


@router.post("/data-mapping/records")
async def mapping_records(payload: dict[str, Any]) -> dict[str, Any]:
    return await tasks._request("POST", "/data-mapping/records", payload=payload)


@router.get("/metrics")
async def list_metrics() -> dict[str, Any]:
    """可用指标与聚合方式。"""
    return await tasks.metrics()


@router.get("/prompt-templates")
async def list_prompt_templates() -> dict[str, Any]:
    """内置 prompt 模板。"""
    return await tasks.prompt_templates()


@router.get("/logs")
async def get_logs(
    tail: int = Query(100, ge=1, le=10000, description="Number of tail lines"),
    level: str = Query("", description="Filter by log level"),
) -> str:
    return await service.get_logs(tail, level)
