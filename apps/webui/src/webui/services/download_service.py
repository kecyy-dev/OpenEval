"""下载服务的 BFF 代理层。

沿用其它 Service 的约定：捕获异常后返回 ``{"error": ...}`` 并保持 HTTP 200，
由前端读 ``error`` 字段判断——这样"下载服务未启动"不会表现成 502。
"""

from __future__ import annotations

from typing import Any

import httpx

from ..config import settings

QUERY_TIMEOUT = 30
START_TIMEOUT = 30


class DownloadService:
    def __init__(self) -> None:
        self._endpoint = settings.downloader_endpoint

    @property
    def endpoint(self) -> str:
        return self._endpoint

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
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
            return {"error": _describe(exc)}

    async def _post(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self._endpoint}{path}", json=payload or {}, timeout=START_TIMEOUT
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            return _http_error(exc)
        except Exception as exc:
            return {"error": _describe(exc)}

    async def health(self) -> dict[str, Any]:
        return await self._get("/health")

    async def search(self, query: str, kind: str, limit: int = 20) -> dict[str, Any]:
        return await self._get("/search", {"query": query, "kind": kind, "limit": limit})

    async def info(self) -> dict[str, Any]:
        return await self._get("/info")

    async def config(self) -> dict[str, Any]:
        return await self._get("/config")

    async def update_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._post("/config", payload)

    async def dirs(self) -> dict[str, Any]:
        return await self._get("/dirs")

    async def local(self, kind: str) -> dict[str, Any]:
        return await self._get("/local", {"kind": kind})

    async def sources(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._post("/sources", payload)

    async def inspect(
        self, repo_id: str, kind: str, revision: str = "", source: str | None = None,
    ) -> dict[str, Any]:
        return await self._post("/inspect", {
            "repo_id": repo_id, "kind": kind, "revision": revision,
            **({"source": source} if source else {}),
        })

    async def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._post("/download", payload)

    async def tasks(self) -> dict[str, Any]:
        return await self._get("/tasks")

    async def task(self, task_id: str) -> dict[str, Any]:
        return await self._get(f"/tasks/{task_id}")

    async def cancel(self, task_id: str) -> dict[str, Any]:
        return await self._post(f"/tasks/{task_id}/cancel")

    async def remove(self, task_id: str) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self._endpoint}/tasks/{task_id}/remove", timeout=QUERY_TIMEOUT
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            return _http_error(exc)
        except Exception as exc:
            return {"error": _describe(exc)}

    async def clear_finished(self) -> dict[str, Any]:
        return await self._post("/tasks/clear")

    async def log_tail(self, tail: int = 100, level: str = "") -> dict[str, Any]:
        params: dict[str, Any] = {"tail": tail}
        if level:
            params["level"] = level
        return await self._get("/logs", params)


def _describe(exc: Exception) -> str:
    return f"无法连接下载服务（{settings.downloader_endpoint}）：{exc}"


def _http_error(exc: httpx.HTTPStatusError) -> dict[str, Any]:
    try:
        detail = exc.response.json().get("detail", str(exc))
    except ValueError:
        detail = str(exc)
    return {"error": detail}


__all__ = ["DownloadService"]
