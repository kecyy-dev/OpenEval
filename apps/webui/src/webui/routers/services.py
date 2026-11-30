from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


@router.get("")
async def service_status(request: Request) -> dict[str, Any]:
    return await request.app.state.service_control.status()


@router.post("/{key}/start")
async def start_service(key: str, payload: dict[str, Any], request: Request) -> dict[str, Any]:
    try:
        return await request.app.state.service_control.start(key)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
