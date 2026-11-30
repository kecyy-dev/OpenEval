from __future__ import annotations

import logging

from fastapi import APIRouter
from pydantic import BaseModel

from llm_server.engines import BaseEngine

logger = logging.getLogger("llm_server.api.models")


class ModelEntry(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "openeval"
    loaded: bool = True


class ModelListResponse(BaseModel):
    object: str = "list"
    data: list[ModelEntry]


def build_router(engine: BaseEngine) -> APIRouter:
    """每次调用返回独立 router，避免多次建app 时重复注册路由。"""
    router = APIRouter()

    @router.get("/v1/models")
    async def list_models() -> ModelListResponse:
        import time

        from llm_server.engines import get_available_models

        available = get_available_models()

        if available:
            entries = [
                ModelEntry(
                    id=m["name"],
                    created=int(time.time()),
                    owned_by="openeval",
                    loaded=(m["name"] == engine.model_name),
                )
                for m in available
            ]
        elif engine.model_name:
            entries = [
                ModelEntry(
                    id=engine.model_name,
                    created=int(time.time()),
                    owned_by="openeval",
                    loaded=True,
                )
            ]
        else:
            entries = []

        logger.debug("Listing %d models", len(entries))
        return ModelListResponse(data=entries)

    return router
