from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..services.evaluation_plan_service import EvaluationPlanService

router = APIRouter()
Category = Literal["metrics", "classes", "definitions", "suites"]


class BatchRequest(BaseModel):
    name: str = Field(default="批量评测", max_length=100)
    model_keys: list[str] = Field(min_length=1, max_length=100)
    targets: list[str] = Field(min_length=1, max_length=100)
    embedding_key: str = ""
    sample_selection: dict[str, Any] = Field(default_factory=lambda: {"mode": "all"})
    model_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    metric_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    request_id: str = Field(default="", max_length=100)
    preview_hash: str = Field(default="", max_length=64)


def service(request: Request) -> EvaluationPlanService:
    return request.app.state.jobs.plans


@router.get("/catalog")
async def catalog(request: Request) -> dict[str, Any]:
    return await service(request).catalog()


@router.post("/metric-test")
async def metric_test(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    result = await request.app.state.jobs.evaluations._request(
        "POST",
        "/metric-scripts/test",
        payload=payload,
    )
    if result.get("error"):
        raise HTTPException(400, str(result["error"]))
    return result


@router.post("/batches/preview")
async def preview(request: Request, payload: BatchRequest) -> dict[str, Any]:
    try:
        prepared = await service(request).prepare(payload.model_dump())
        digest = hashlib.sha256(json.dumps(prepared, sort_keys=True).encode()).hexdigest()
        return {
            "preview_hash": digest,
            "count": prepared["count"],
            "rows": [
                {
                    "name": row["name"],
                    "model": row["model_label"],
                    "definition_id": row["definition_id"],
                    "sample_count": row.get("sample_count"),
                    "dataset_total": row.get("dataset_total"),
                    "generation_config": {
                        key: row["payload"].get(key)
                        for key in ("temperature", "top_p", "max_tokens", "enable_thinking")
                    } | row["payload"].get("runtime_config", {}).get("generation_config", {}),
                }
                for row in prepared["specs"]
            ],
        }
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/batches", status_code=201)
async def launch(request: Request, payload: BatchRequest) -> dict[str, Any]:
    try:
        return await service(request).launch(payload.model_dump())
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/batches")
async def batches(request: Request) -> dict[str, Any]:
    return {"batches": service(request).batches()}


@router.get("/batches/{batch_id}")
async def batch(request: Request, batch_id: str) -> dict[str, Any]:
    try:
        return service(request).batch(batch_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.post("/{category}", status_code=201)
async def save(request: Request, category: Category, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        return await service(request).save(category, payload)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(400, str(exc)) from exc
