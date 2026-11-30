"""来源测试后确认登记；模型选择与密钥代理单独处理。"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, SecretStr

from ..services.model_source_service import ModelSourceService, SourceError

router = APIRouter()


class SourceTest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    endpoint: str = Field(min_length=1, max_length=1000)
    api_type: Literal["openai", "openeval", "ollama"]
    api_key: SecretStr = SecretStr("")


class Confirmation(BaseModel):
    test_id: str = Field(min_length=1, max_length=64)


class ModelSelection(BaseModel):
    id: str = Field(min_length=1, max_length=500)
    role: Literal["generation", "embedding"] = "generation"


class Configuration(BaseModel):
    models: list[ModelSelection] = Field(min_length=1, max_length=500)


@router.post("/{source_id}/test-model")
async def test_model(request: Request, source_id: str, body: ModelSelection) -> dict[str, Any]:
    return await service(request).test_model(source_id, body.id, body.role)


@router.post("/{source_id}/key")
async def reveal_key(request: Request, source_id: str) -> dict[str, str]:
    """Explicit UI action; default lists only expose a masked value."""
    try:
        return {"api_key": service(request).get(source_id)["api_key"]}
    except (SourceError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from None


def service(request: Request) -> ModelSourceService:
    return request.app.state.jobs.sources


@router.get("")
async def list_sources(request: Request) -> dict[str, Any]:
    return {"sources": service(request).list_sources()}


@router.post("/test")
async def test_source(request: Request, body: SourceTest) -> dict[str, Any]:
    try:
        return await service(request).test(
            body.name, body.endpoint, body.api_type, body.api_key.get_secret_value(),
        )
    except SourceError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("", status_code=201)
async def register(request: Request, body: Confirmation) -> dict[str, Any]:
    try:
        return service(request).register(body.test_id)
    except SourceError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/{source_id}/models")
async def discover(request: Request, source_id: str) -> dict[str, Any]:
    try:
        svc = service(request)
        source = svc.get(source_id)
        return {"models": await svc.discover(source), "configured": source["models"]}
    except SourceError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/{source_id}/models")
async def configure(request: Request, source_id: str, body: Configuration) -> dict[str, Any]:
    try:
        selected = [row.model_dump() for row in body.models]
        return await service(request).configure(source_id, selected)
    except SourceError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/{source_id}/v1/models")
async def proxy_models(request: Request, source_id: str) -> dict[str, Any]:
    try:
        source = service(request).get(source_id)
        return {"object": "list", "data": [
            {"id": row["id"], "object": "model"} for row in source["models"]
        ]}
    except SourceError as exc:
        raise HTTPException(404, str(exc)) from exc


async def forward(
    request: Request, source_id: str, operation: str, payload: dict[str, Any],
) -> dict[str, Any]:
    try:
        return await service(request).forward(source_id, operation, payload)
    except SourceError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/{source_id}/v1/chat/completions")
async def proxy_chat(request: Request, source_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return await forward(request, source_id, "chat/completions", payload)


@router.post("/{source_id}/v1/embeddings")
async def proxy_embeddings(
    request: Request, source_id: str, payload: dict[str, Any],
) -> dict[str, Any]:
    return await forward(request, source_id, "embeddings", payload)
