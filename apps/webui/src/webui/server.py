from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from common.registry import CORS_ORIGINS
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from .auth import install_auth
from .config import settings
from .routers import (
    downloads,
    evaluation_plans,
    evaluators,
    jobs,
    model_sources,
    models,
    reports,
    services,
    tasks,
)
from .services.job_service import JobService, JobStore
from .services.service_control import ServiceControl


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if Path(settings.task_center_path).resolve() == Path(settings.sqlite_path).resolve():
            raise ValueError("任务中心必须使用独立数据库")
        app.state.jobs = JobService(JobStore(settings.task_center_path))
        await app.state.jobs.restore()
        try:
            yield
        finally:
            await app.state.jobs.close()

    app = FastAPI(
        title="OpenEval WebUI",
        version="0.1.0",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        # DELETE 是 /api/tasks/{id} 的一部分。开发时 vite 走同源代理，
        # 但放开它才能让跨源部署下的删除动作正常工作。
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.state.service_control = ServiceControl()
    install_auth(app, Path(settings.auth_db) if settings.auth_db else
                 Path(settings.task_center_path).with_name("webui-auth.sqlite"))
    app.include_router(services.router, prefix="/api/services", tags=["services"])

    app.include_router(tasks.router, prefix="/api/tasks", tags=["tasks"])
    app.include_router(jobs.router, prefix="/api/jobs", tags=["jobs"])
    app.include_router(
        evaluation_plans.router, prefix="/api/evaluation-plans", tags=["evaluation-plans"],
    )
    app.include_router(model_sources.router, prefix="/api/model-sources", tags=["model-sources"])
    app.include_router(evaluators.router, prefix="/api/evaluators", tags=["evaluators"])
    app.include_router(models.router, prefix="/api/models", tags=["models"])
    app.include_router(reports.router, prefix="/api/reports", tags=["reports"])
    app.include_router(downloads.router, prefix="/api/downloads", tags=["downloads"])

    @app.get("/api/health")
    async def health():
        return {"status": "ok"}

    static_dir = (
        Path(settings.frontend_dist)
        if settings.frontend_dist
        else Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
    )
    index_file = static_dir / "index.html"

    if static_dir.exists():
        static_root = static_dir.resolve()

        @app.get("/{full_path:path}")
        async def spa_fallback(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(404)
            candidate = (static_root / full_path).resolve() if full_path else static_root
            # SPA 回退不得越出 dist 目录，否则 %2e%2e 可读取任意文件。
            if not candidate.is_relative_to(static_root):
                raise HTTPException(404)
            if candidate.is_file():
                return FileResponse(str(candidate))
            if index_file.is_file():
                return HTMLResponse(index_file.read_text(encoding="utf-8"))
            raise HTTPException(404)
    else:

        @app.get("/")
        async def root():
            return HTMLResponse(
                "<h1>OpenEval WebUI</h1><p>Frontend not built. "
                "Run <code>cd apps/webui/frontend && npm install && npm run build</code> "
                "or use <a href='/api/docs'>API docs</a>.</p>"
            )

    return app
