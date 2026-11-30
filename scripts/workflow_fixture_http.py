"""仅用于隔离浏览器验收的 HTTP 替身；不下载权重、不加载模型。"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request


def attach(app: FastAPI, directory: str | Path) -> None:
    root = Path(directory)
    tasks = {}
    models = []
    runtime = {
        "status": "idle",
        "model": "",
        "ready": False,
        "busy": False,
        "progress": {"percent": 0},
        "error": None,
    }
    app.state.fixture_runtime = runtime
    config = {
        "model_dir": str(root / "models"),
        "dataset_dir": str(root / "downloads"),
        "source": "official",
        "endpoint": "",
        "source_locked": False,
        "source_options": [{"value": "official", "label": "验收 HTTP 替身"}],
    }

    @app.get("/config")
    async def get_config() -> dict[str, Any]:
        return config

    @app.get("/search")
    async def search(query: str, kind: str) -> dict[str, Any]:
        return {
            "results": [
                {"id": "fixture/demo-small", "downloads": 1, "pipeline_tag": "text-generation"}
            ]
        }

    @app.post("/inspect")
    async def inspect() -> dict[str, Any]:
        return {"repo_id": "fixture/demo-small", "file_count": 1, "total_bytes": 4, "gated": False}

    @app.post("/download", status_code=202)
    async def download(request: Request) -> dict[str, Any]:
        body = await request.json()
        task_id = uuid.uuid4().hex
        task = {
            "id": task_id,
            **body,
            "status": "running",
            "percent": 0,
            "target": str(root / "models" / "demo-small"),
        }
        tasks[task_id] = task

        async def complete() -> None:
            await asyncio.sleep(2)
            if task["status"] == "cancelled":
                return
            task.update(status="done", percent=100)
            if not models:
                models.append(
                    {
                        "name": "demo-small",
                        "path": task["target"],
                        "valid": True,
                        "model_type": "HTTP 验收替身（无真实权重）",
                        "weights": ["fixture"],
                    }
                )

        asyncio.create_task(complete())
        return task

    @app.get("/tasks")
    async def list_tasks() -> dict[str, Any]:
        return {"tasks": list(tasks.values())}

    @app.get("/tasks/{task_id}")
    async def task(task_id: str) -> dict[str, Any]:
        if task_id not in tasks:
            raise HTTPException(404, "task not found")
        return tasks[task_id]

    @app.post("/tasks/{task_id}/cancel")
    async def cancel(task_id: str) -> dict[str, Any]:
        tasks[task_id]["status"] = "cancelled"
        return tasks[task_id]

    @app.get("/local")
    async def local() -> dict[str, Any]:
        return {"repos": models}

    @app.get("/model-dir")
    async def model_dir() -> dict[str, Any]:
        return {"directory": config["model_dir"], "models": models}

    @app.get("/model/status")
    async def model_status() -> dict[str, Any]:
        return runtime

    @app.get("/v1/models")
    async def model_list() -> dict[str, Any]:
        return {"data": [{"id": runtime["model"]}] if runtime["ready"] else []}

    @app.post("/model/reload", status_code=202)
    async def reload(request: Request) -> dict[str, Any]:
        body = await request.json()
        runtime.update(status="loading", busy=True, ready=False, error=None)

        async def complete() -> None:
            await asyncio.sleep(2)
            if runtime["busy"]:
                runtime.update(
                    status="ready",
                    busy=False,
                    ready=True,
                    model=body["model_name"],
                    progress={"percent": 100},
                )

        asyncio.create_task(complete())
        return runtime

    @app.post("/model/unload")
    async def unload() -> dict[str, Any]:
        runtime.update(status="idle", busy=False, ready=False, model="", progress={"percent": 0})
        return runtime
