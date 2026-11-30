"""评测报告门面：evaluator 的 BFF 代理层。

与 ``TaskService`` 共用同一套降级约定：连不上 evaluator 时返回 ``{"error": ...}``
且保持 HTTP 200，前端读 ``error`` 判断。
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ..config import settings

logger = logging.getLogger("webui.reports")

QUERY_TIMEOUT = 30


def _describe(exc: Exception) -> str:
    return f"无法连接评测服务（{settings.evaluator_endpoint}）：{exc}"


def _http_error(exc: httpx.HTTPStatusError) -> dict[str, Any]:
    try:
        detail = exc.response.json().get("detail", str(exc))
    except ValueError:
        detail = str(exc)
    return {"error": detail}


class ReportService:
    def __init__(self) -> None:
        self._endpoint = settings.evaluator_endpoint

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"{self._endpoint}{path}", params=params, timeout=QUERY_TIMEOUT
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            return _http_error(exc)
        except Exception as exc:
            logger.warning("evaluator GET %s 失败：%s", path, exc)
            return {"error": _describe(exc)}

    async def list_reports(self, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        result = await self._get("/reports", {"limit": limit, "offset": offset})
        if "error" in result:
            return {"reports": [], "error": result["error"]}
        return result

    async def get_report(self, task_id: str) -> dict[str, Any]:
        return await self._get(f"/reports/{task_id}")


__all__ = ["ReportService"]
