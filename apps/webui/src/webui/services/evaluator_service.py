from __future__ import annotations

from typing import Any

import httpx

from ..config import settings


class EvaluatorService:
    def __init__(self) -> None:
        self._endpoint = settings.evaluator_endpoint

    async def _health_check(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/health", timeout=5)
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            return {"status": "unreachable", "error": str(e)}

    async def get_status(self) -> dict[str, Any]:
        return await self._health_check()

    async def get_info(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/info", timeout=5)
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            return {"error": str(e)}

    async def get_logs(self, tail: int = 100, level: str = "") -> str:
        try:
            params: dict[str, str | int] = {"tail": tail}
            if level:
                params["level"] = level
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/logs", params=params, timeout=10)
                resp.raise_for_status()
                return resp.text
        except Exception as e:
            return f"Error fetching logs: {e}"
