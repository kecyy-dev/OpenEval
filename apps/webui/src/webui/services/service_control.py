"""服务健康状态与固定入口启动；不接受浏览器提供命令或端口。"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlsplit

import httpx
from common.registry import SERVICES, repo_root

from ..config import settings


class ServiceControl:
    def __init__(self) -> None:
        self._locks = {key: asyncio.Lock() for key in SERVICES}
        self._children: dict[str, tuple[subprocess.Popen, float]] = {}

    def endpoint(self, key: str) -> str:
        return {"webui": f"http://127.0.0.1:{settings.port}",
                "llm": settings.llm_server_endpoint,
                "evaluator": settings.evaluator_endpoint,
                "downloader": settings.downloader_endpoint}[key].rstrip("/")

    async def probe(self, key: str) -> dict[str, Any]:
        endpoint = self.endpoint(key)
        target = urlsplit(endpoint)
        local = (target.scheme == "http" and target.hostname in {"127.0.0.1", "localhost"}
                 and not target.path and not target.username and not target.password)
        row = {"key": key, "name": SERVICES[key].label,
               "port": target.port or (443 if target.scheme == "https" else 80),
               "status": "stopped", "running": False, "can_start": local and key != "webui",
               "message": "未运行" if local else "无法连接，请在服务所在设备启动"}
        if key == "webui":
            return {**row, "status": "running", "running": True,
                    "can_start": False, "message": "运行中"}
        listening = False
        try:
            async with httpx.AsyncClient(timeout=1.5, trust_env=False) as client:
                response = await client.get(endpoint + SERVICES[key].health_path)
            listening = True
            if response.is_success and response.json().get("status") in {"ok", "ready"}:
                return {**row, "status": "running", "running": True,
                        "can_start": False, "message": "运行中"}
        except (httpx.HTTPError, ValueError, AttributeError):
            pass
        child = self._children.get(key)
        if child and child[0].poll() is None:
            starting = time.monotonic() - child[1] < 45
            return {**row, "status": "starting" if starting else "unhealthy",
                    "can_start": False, "message": "启动中…" if starting else
                    "进程已启动，但健康检查未通过，请查看启动日志"}
        if local and not listening:
            try:
                _, writer = await asyncio.wait_for(
                    asyncio.open_connection(target.hostname, row["port"]), timeout=0.5)
                writer.close()
                await writer.wait_closed()
                listening = True
            except (OSError, asyncio.TimeoutError):
                pass
        if listening:
            row.update(status="unhealthy", can_start=False,
                       message="端口已占用，但健康检查未通过")
        elif child:
            row["message"] = f"启动失败，请查看 logs/service-launch-{key}.log"
        return row

    async def status(self) -> dict[str, Any]:
        rows = await asyncio.gather(*(self.probe(key) for key in SERVICES))
        return {"services": rows, "all_running": all(row["running"] for row in rows)}

    def launch(self, key: str) -> subprocess.Popen:
        target = urlsplit(self.endpoint(key))
        prefix = {"llm": "OPE_LLM_", "evaluator": "OPE_EVALUATOR_",
                  "downloader": "OPE_DOWNLOADER_"}[key]
        env = {**os.environ, prefix + "HOST": "127.0.0.1",
               prefix + "PORT": str(target.port or 80), prefix + "RELOAD": "false"}
        log = repo_root() / "logs" / f"service-launch-{key}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        options: dict[str, Any] = (
            {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt"
            else {"start_new_session": True})
        with log.open("ab") as output:
            return subprocess.Popen([sys.executable, "-m", SERVICES[key].module],
                                    cwd=repo_root(), env=env, stdin=subprocess.DEVNULL,
                                    stdout=output, stderr=output, **options)

    async def start(self, key: str) -> dict[str, Any]:
        if key not in SERVICES or key == "webui":
            raise ValueError("不支持启动此服务")
        async with self._locks[key]:
            row = await self.probe(key)
            if row["running"] or row["status"] == "starting":
                return row
            if not row["can_start"]:
                raise ValueError(row["message"])
            try:
                child = await asyncio.to_thread(self.launch, key)
            except OSError as exc:
                raise ValueError("服务启动失败，请检查运行环境和日志目录") from exc
            self._children[key] = (child, time.monotonic())
            return {**row, "status": "starting", "can_start": False, "message": "启动中…"}
