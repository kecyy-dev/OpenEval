from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from ..services.job_service import JobService

router = APIRouter()


class Submission(BaseModel):
    kind: Literal[
        "download", "deploy", "unload", "connect", "evaluation", "report", "chat", "data_mapping"
    ]
    payload: dict[str, Any] = Field(default_factory=dict)
    name: str = Field(default="", max_length=200)
    depends_on: list[str] = Field(default_factory=list, max_length=20)


def service(request: Request) -> JobService:
    return request.app.state.jobs


@router.get("")
async def list_jobs(
    request: Request,
    kind: str = "",
    status: str = "",
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> dict:
    await service(request).import_history()
    rows = [
        job
        for job in service(request).store.all()
        if (not kind or job["kind"] == kind) and (not status or job["status"] == status)
    ]
    return {"jobs": rows[offset : offset + limit], "total": len(rows)}


@router.post("", status_code=202)
async def submit(request: Request, payload: Submission) -> dict:
    try:
        return service(request).submit(
            payload.kind, payload.payload, payload.name, payload.depends_on
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/instances")
async def instances(request: Request) -> dict:
    return await service(request).instances()


@router.get("/library")
async def library(request: Request) -> dict:
    return await service(request).library()


@router.get("/{job_id}")
async def get_job(request: Request, job_id: str) -> dict:
    try:
        return service(request).store.get(job_id)
    except KeyError as exc:
        raise HTTPException(404, "任务不存在") from exc


@router.post("/{job_id}/cancel")
async def cancel(request: Request, job_id: str) -> dict:
    try:
        return await service(request).cancel(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/{job_id}/retry", status_code=202)
async def retry(request: Request, job_id: str) -> dict:
    try:
        return service(request).retry(job_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc
