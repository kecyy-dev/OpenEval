"""评测任务门面：evaluator 的 BFF 代理层。

沿用``download_service`` 的约定：捕获异常后返回 ``{"error": ...}`` 且保持
HTTP 200，由前端读 ``error`` 字段判断 —— 这样"evaluator 未启动"不会表现成 502。

列表类接口额外保证**出参形状稳定**：失败时也返回 ``{"tasks": [], ...}``，
前端不必为成功/失败写两套解析。
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ..config import settings

logger = logging.getLogger("webui.tasks")

QUERY_TIMEOUT = 30
START_TIMEOUT = 60


def _describe(exc: Exception) -> str:
    return f"无法连接评测服务（{settings.evaluator_endpoint}）：{exc}"


def _http_error(exc: httpx.HTTPStatusError) -> dict[str, Any]:
    try:
        detail = exc.response.json().get("detail", str(exc))
    except ValueError:
        detail = str(exc)
    return {"error": detail}


class TaskService:
    def __init__(self) -> None:
        self._endpoint = settings.evaluator_endpoint

    @property
    def endpoint(self) -> str:
        return self._endpoint

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        timeout: int = QUERY_TIMEOUT,
    ) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.request(
                    method,
                    f"{self._endpoint}{path}",
                    params=params,
                    json=payload,
                    timeout=timeout,
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            result = _http_error(exc)
            # evaluator 的既有 RunnerError 契约使用 409；只对明确的满队列等待。
            full_queue = (exc.response.status_code == 409
                          and "队列已满" in str(result.get("error", "")))
            if exc.response.status_code == 429 or full_queue:
                result["retryable"] = True
            return result
        except Exception as exc:
            logger.warning("evaluator %s %s 失败：%s", method, path, exc)
            return {"error": _describe(exc)}

    async def list_tasks(
        self,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        result = await self._request("GET", "/tasks", params=params)
        if "error" in result:
            return {
                "tasks": [],
                "summary": {},
                "total": 0,
                "active": [],
                "error": result["error"],
            }
        return result

    async def get_task(self, task_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/tasks/{task_id}")

    async def create_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._request("POST", "/tasks", payload=payload)

    async def run_task(self, task_id: str) -> dict[str, Any]:
        return await self._request(
            "POST", f"/tasks/{task_id}/run", timeout=START_TIMEOUT
        )

    async def cancel_task(self, task_id: str) -> dict[str, Any]:
        return await self._request("POST", f"/tasks/{task_id}/cancel")

    async def delete_task(self, task_id: str) -> dict[str, Any]:
        return await self._request("DELETE", f"/tasks/{task_id}")

    async def task_results(
        self, task_id: str, limit: int = 100, offset: int = 0
    ) -> dict[str, Any]:
        result = await self._request(
            "GET",
            f"/tasks/{task_id}/results",
            params={"limit": limit, "offset": offset},
        )
        if "error" in result:
            return {"results": [], "counts": {}, "total": 0, "error": result["error"]}
        return result

    async def task_events(self, task_id: str, limit: int = 500) -> dict[str, Any]:
        result = await self._request(
            "GET", f"/tasks/{task_id}/events", params={"limit": limit}
        )
        if "error" in result:
            return {"events": [], "error": result["error"]}
        return result

    async def rebuild_report(self, task_id: str) -> dict[str, Any]:
        return await self._request("POST", f"/tasks/{task_id}/report")

    async def datasets(self) -> dict[str, Any]:
        result = await self._request("GET", "/datasets")
        if "error" in result:
            return {"datasets": [], "dataset_dir": "", "error": result["error"]}
        return result

    async def metrics(self) -> dict[str, Any]:
        result = await self._request("GET", "/metrics")
        if "error" in result:
            return {"metrics": [], "aggregation_methods": [], "error": result["error"]}
        return result

    async def prompt_templates(self) -> dict[str, Any]:
        result = await self._request("GET", "/prompt-templates")
        if "error" in result:
            return {"templates": [], "allowed_fields": [], "error": result["error"]}
        return result


__all__ = ["TaskService"]
