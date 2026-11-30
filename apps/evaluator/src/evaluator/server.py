from __future__ import annotations

import asyncio
import logging
import os
import signal
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from common.logs import LOG_LEVELS, configure_file_logging, read_log_tail
from common.registry import CORS_ORIGINS
from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import settings
from .datasets import DatasetError
from .db import Database
from .embeddings import EmbeddingClient
from .inference import InferenceError, LlmClient
from .metrics import MetricError
from .prompts import PromptTemplateError
from .repository import (
    IllegalTransitionError,
    ReportNotFoundError,
    Repository,
    TaskNotFoundError,
)
from .routers import build_catalog_router, build_reports_router, build_tasks_router
from .routers.data_mapping import build_router as build_data_mapping_router
from .routers.dataset_files import build_router as build_dataset_files_router
from .runner import RunnerError, TaskNotRunnableError, TaskRunner
from .scoring import ScoringError

logger = logging.getLogger("evaluator.server")

#: ``LlmClient`` 的工厂。测试通过 ``create_app(llm_factory=...)`` 注入假实现，
#: 避免端点测试真的去连 llm_server。
LlmFactory = Callable[[], LlmClient]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """打开 SQLite、拉起执行器，关闭时反向收尾。

    顺序有讲究：先 ``fail_stale_running()`` 抢救上次进程留下的 ``running``
    任务，再启动 worker —— 否则那些任务会永远卡住，因为已经没有worker 驱动它们。
    """
    log = configure_file_logging("evaluator", settings.log_file, settings.log_level)
    repository = Repository(Database(settings.sqlite_path))
    await repository.connect()
    log.info("数据库就绪 — %s", settings.sqlite_path)

    llm: LlmClient = app.state.llm_factory()
    embeddings = EmbeddingClient(
        settings.embedding_base_url,
        settings.embedding_model,
        api_key=settings.embedding_api_key.get_secret_value(),
        timeout=settings.embedding_timeout,
        retries=settings.embedding_retries,
    )
    runner = TaskRunner(
        repository,
        llm,
        Path(app.state.dataset_dir),
        queue_size=settings.runner_queue_size,
        task_max_seconds=settings.task_max_seconds,
        embeddings=embeddings,
    )
    await runner.fail_stale_running()
    await runner.start()

    app.state.repository = repository
    app.state.llm = llm
    app.state.runner = runner
    log.info(
        "执行器就绪 — 数据集目录=%s，llm_server=%s",
        app.state.dataset_dir,
        llm.base_url,
    )
    try:
        yield
    finally:
        await runner.shutdown()
        await llm.aclose()
        await embeddings.aclose()
        await repository.close()
        log.info("执行器与数据库连接已关闭")


def _register_error_handlers(app: FastAPI) -> None:
    """把领域异常映射成 HTTP 状态码。

    领域层刻意不感知 HTTP，故映射集中在这里一份。
    """
    mapping: list[tuple[type[Exception], int]] = [
        (TaskNotFoundError, 404),
        (ReportNotFoundError, 404),
        (IllegalTransitionError, 409),
        (TaskNotRunnableError, 409),
        (RunnerError, 409),
        (DatasetError, 422),
        (PromptTemplateError, 422),
        (MetricError, 422),
        (ScoringError, 422),
        (InferenceError, 502),
    ]
    for exc_type, status_code in mapping:
        _add_handler(app, exc_type, status_code)


def _add_handler(app: FastAPI, exc_type: type[Exception], status_code: int) -> None:
    async def handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status_code, content={"detail": str(exc)})

    app.add_exception_handler(exc_type, handler)


def create_app(llm_factory: LlmFactory | None = None) -> FastAPI:
    from .plugins import load_plugins
    load_plugins(settings.plugins)
    configure_file_logging("evaluator", settings.log_file, settings.log_level)

    app = FastAPI(
        title="OpenEval Evaluator",
        version="0.2.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.state.dataset_dir = settings.dataset_dir
    app.state.llm_factory = llm_factory or (
        lambda: LlmClient(
            settings.llm_base_url,
            timeout=settings.inference_timeout,
            api_mode=settings.llm_api_mode,
            api_key=settings.llm_api_key.get_secret_value(),
            model_id=settings.llm_model_id,
        )
    )

    app.include_router(build_catalog_router())
    app.include_router(build_data_mapping_router())
    app.include_router(build_dataset_files_router())
    app.include_router(build_tasks_router())
    app.include_router(build_reports_router())
    _register_error_handlers(app)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "service": "evaluator",
        }

    @app.get("/info")
    async def info(request: Request):
        payload: dict = {
            "service": "evaluator",
            "version": "0.2.0",
            "sqlite_path": settings.sqlite_path,
            "dataset_dir": app.state.dataset_dir,
            "llm_base_url": settings.llm_base_url,
            "llm_api_mode": settings.llm_api_mode,
            "llm_model_id": settings.llm_model_id,
            "embedding_base_url": settings.embedding_base_url,
            "embedding_model": settings.embedding_model,
            "inference_timeout": settings.inference_timeout,
            "task_max_seconds": settings.task_max_seconds,
        }
        runner: TaskRunner | None = getattr(request.app.state, "runner", None)
        if runner is not None:
            payload["runner"] = runner.snapshot()
        return payload

    @app.get("/logs")
    async def get_logs(
        tail: int = Query(100, ge=1, le=10000, description="Number of recent lines"),
        level: str = Query("", description=f"Filter by level ({', '.join(LOG_LEVELS)})"),
    ):
        result = read_log_tail(Path(settings.log_file), tail, level)
        return "\n".join(result.lines)

    @app.post("/shutdown")
    async def shutdown():
        async def _delayed_exit():
            await asyncio.sleep(0.5)
            os.kill(os.getpid(), signal.SIGTERM)

        asyncio.create_task(_delayed_exit())
        return {"status": "shutting_down"}

    logger.info("Evaluator server ready — log_file=%s", settings.log_file)

    return app
