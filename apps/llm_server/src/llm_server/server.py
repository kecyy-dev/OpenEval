from __future__ import annotations

import ipaddress
import logging
import ntpath
import sys
from pathlib import Path
from typing import Any

import torch
from common.logs import LOG_LEVELS, configure_file_logging, read_log_tail
from common.registry import CORS_ORIGINS
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from llm_server.config import settings
from llm_server.engines import (
    VLLM_WINDOWS_ERROR,
    BaseEngine,
    ModelDirError,
    NoopEngine,
    backend_capabilities,
    init_model_registry,
    model_dir_state,
    preview_model_dir,
    set_model_dir,
)
from llm_server.public_api import PublicAPI
from llm_server.public_api_store import AccessError, KeyPolicy, PublicConfig
from llm_server.routers import chat, models
from llm_server.runtime import EngineManager, LoadInProgressError


class ConfigUpdate(BaseModel):
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    enable_thinking: bool | None = None


class ModelReload(BaseModel):
    model_name: str = Field(min_length=1)
    model_path: str | None = None
    backend: str = "auto"
    lm_eval_dtype: str | None = None
    lm_eval_trust_remote_code: bool | None = None
    lm_eval_use_fast_tokenizer: bool | None = None
    lm_eval_add_bos_token: bool | None = None
    lm_eval_max_model_len: int | None = None
    vllm_tensor_parallel_size: int | None = None
    vllm_gpu_memory_utilization: float | None = None
    vllm_max_model_len: int | None = None
    vllm_dtype: str | None = None
    vllm_data_parallel_size: int | None = None
    hf_device_map: str | None = None
    hf_torch_dtype: str | None = None
    hf_load_in_8bit: bool | None = None
    hf_load_in_4bit: bool | None = None


class ModelDirUpdate(BaseModel):
    directory: str = Field(min_length=1)


class ModelScan(BaseModel):
    directory: str = ""


def _setup_logging() -> logging.Logger:
    return configure_file_logging("llm_server", settings.log_file, settings.log_level)


def create_app(initial_engine: BaseEngine | None = None) -> FastAPI:
    logger = _setup_logging()

    init_model_registry()

    initial = initial_engine if initial_engine is not None else NoopEngine()
    manager = EngineManager(
        initial,
        max_concurrency=settings.inference_max_concurrency,
        queue_size=settings.inference_queue_size,
        timeout_seconds=settings.inference_timeout_seconds,
    )
    engine = manager
    logger.info("Engine selected: %s (%s)", engine.provider, engine.model_name)

    app = FastAPI(title="OpenEval LLM Server", version="0.1.0")
    app.state.engine_manager = manager
    public_path = (Path(settings.public_api_db) if settings.public_api_db
                   else Path(settings.state_file).with_name("public-api.sqlite"))
    public = PublicAPI(manager, public_path)
    app.state.public_api = public

    @app.middleware("http")
    async def internal_only(request: Request, call_next):
        peer = request.client.host if request.client else ""
        try:
            local = ipaddress.ip_address(peer).is_loopback
        except ValueError:
            local = peer == "testclient"  # Starlette TestClient 的内存传输。
        if not local:
            return JSONResponse(status_code=403, content={"detail": "内部接口仅允许本机访问"})
        return await call_next(request)

    @app.exception_handler(AccessError)
    async def public_admin_error(_: Request, exc: AccessError):
        return JSONResponse(status_code=exc.status, content={"detail": exc.message})

    @app.get("/public-api")
    async def public_status():
        return public.status()

    @app.post("/public-api")
    async def public_config(body: PublicConfig):
        return await public.update(body)

    @app.post("/public-api/keys", status_code=201)
    async def create_public_key(body: KeyPolicy):
        return public.store.create_key(body)

    @app.post("/public-api/keys/{key_id}")
    async def update_public_key(key_id: str, body: KeyPolicy):
        public.store.update_key(key_id, body)
        return {"updated": True}

    @app.on_event("startup")
    async def restore_public_api() -> None:
        await public.restore()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    def _cuda_info() -> dict:
        has_cuda = getattr(torch, "cuda", None) is not None
        if has_cuda:
            try:
                dev_count = torch.cuda.device_count()
                return {
                    "available": dev_count > 0,
                    "device_count": dev_count,
                    "devices": [
                        {"index": i, "name": torch.cuda.get_device_name(i)}
                        for i in range(dev_count)
                    ],
                }
            except Exception:
                pass
        return {"available": False, "device_count": 0, "devices": []}

    @app.get("/health")
    async def health():
        cuda = _cuda_info()
        state = manager.runtime_state()
        return {
            "status": "ok",
            "model_status": state["status"],
            "busy": state["busy"],
            "progress": state["progress"],
            "ready": manager.is_ready,
            "active_requests": state["active_requests"],
            "provider": engine.provider,
            "model": engine.model_name,
            "engine": engine.info.get("engine"),
            "device": engine.info.get("device") or ("cuda" if cuda["available"] else "cpu"),
            "cuda_devices": cuda["device_count"],
        }

    @app.get("/model/status")
    async def model_status():
        return manager.runtime_state()

    @app.get("/ready")
    async def ready():
        state = manager.snapshot()
        payload = {
            "status": "ready" if manager.is_ready else state.status,
            "ready": manager.is_ready,
            "model": state.model,
            "provider": state.provider,
            "error": state.error,
        }
        if not manager.is_ready:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=503, content=payload)
        return payload

    @app.get("/info")
    async def info():
        import platform

        return {
            "server": {
                "name": "OpenEval LLM Server",
                "version": "0.1.0",
                "host": settings.host,
                "port": settings.port,
                "python": platform.python_version(),
            },
            "engine": engine.info,
            "cuda": _cuda_info(),
        }

    log_path = Path(settings.log_file)

    @app.get("/logs")
    async def get_logs(
        tail: int = Query(50, ge=1, le=10000, description="Number of recent lines"),
        level: str | None = Query(
            None, description=f"Filter by level ({', '.join(LOG_LEVELS)})"
        ),
    ):
        result = read_log_tail(log_path, tail, level)
        return {
            "lines": result.lines,
            "total": result.total,
            "scanned": result.scanned,
            "truncated": result.truncated,
            "file": str(log_path),
        }

    @app.get("/config")
    async def get_config():
        capabilities = backend_capabilities()
        return {
            "model_name": settings.model_name,
            "model_path": settings.model_path,
            "max_tokens": settings.max_tokens,
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "enable_thinking": settings.enable_thinking,
            "lm_eval_dtype": settings.lm_eval_dtype,
            "lm_eval_trust_remote_code": settings.lm_eval_trust_remote_code,
            "lm_eval_use_fast_tokenizer": settings.lm_eval_use_fast_tokenizer,
            "lm_eval_add_bos_token": settings.lm_eval_add_bos_token,
            "lm_eval_max_model_len": settings.lm_eval_max_model_len,
            "vllm_tensor_parallel_size": settings.vllm_tensor_parallel_size,
            "vllm_gpu_memory_utilization": settings.vllm_gpu_memory_utilization,
            "vllm_max_model_len": settings.vllm_max_model_len,
            "vllm_dtype": settings.vllm_dtype,
            "vllm_data_parallel_size": settings.vllm_data_parallel_size,
            "hf_device_map": settings.hf_device_map,
            "hf_torch_dtype": settings.hf_torch_dtype,
            "hf_load_in_8bit": settings.hf_load_in_8bit,
            "hf_load_in_4bit": settings.hf_load_in_4bit,
            "vllm_available": capabilities["vllm_available"],
            "supported_backends": capabilities["supported_backends"],
        }

    @app.post("/config")
    async def update_config(body: ConfigUpdate):
        changed: dict[str, Any] = {}
        if body.max_tokens is not None:
            if body.max_tokens > settings.max_allowed_tokens:
                raise HTTPException(
                    status_code=422,
                    detail=f"max_tokens must be <= {settings.max_allowed_tokens}",
                )
            settings.max_tokens = body.max_tokens
            changed["max_tokens"] = body.max_tokens
        if body.temperature is not None:
            settings.temperature = body.temperature
            changed["temperature"] = body.temperature
        if body.top_p is not None:
            settings.top_p = body.top_p
            changed["top_p"] = body.top_p
        if body.enable_thinking is not None:
            settings.enable_thinking = body.enable_thinking
            changed["enable_thinking"] = body.enable_thinking
        logger.info("Config updated: %s", changed)
        return {"updated": changed}

    @app.get("/model-dir")
    async def get_model_dir():
        return model_dir_state()

    @app.post("/model-dir")
    async def update_model_dir(body: ModelDirUpdate):
        try:
            return set_model_dir(body.directory, persist=True)
        except ModelDirError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/model/scan")
    async def scan_model_dir(body: ModelScan):
        try:
            return preview_model_dir(body.directory)
        except ModelDirError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/model/reload", status_code=202)
    async def reload_model(body: ModelReload):
        if body.backend == "vllm":
            capabilities = backend_capabilities()
            if not capabilities["vllm_available"]:
                detail = VLLM_WINDOWS_ERROR if sys.platform == "win32" else (
                    "vLLM 未安装或无法加载，请在 Linux 环境执行 "
                    "uv sync --package llm_server --extra vllm 后重试。"
                )
                raise HTTPException(status_code=400, detail=detail)

        logger.info("Reloading model — %s", body.model_name)

        raw_name = body.model_name
        if "\\" in raw_name or "/" in raw_name:
            raw_name = ntpath.basename(raw_name.rstrip("\\/"))
        settings.model_name = raw_name
        if body.model_path is not None:
            settings.model_path = body.model_path

        if body.lm_eval_dtype is not None:
            settings.lm_eval_dtype = body.lm_eval_dtype
        # Trust is granted for this deployment only, never inherited from a prior model.
        settings.lm_eval_trust_remote_code = body.lm_eval_trust_remote_code is True
        if body.lm_eval_use_fast_tokenizer is not None:
            settings.lm_eval_use_fast_tokenizer = body.lm_eval_use_fast_tokenizer
        if body.lm_eval_add_bos_token is not None:
            settings.lm_eval_add_bos_token = body.lm_eval_add_bos_token
        if body.lm_eval_max_model_len is not None:
            settings.lm_eval_max_model_len = body.lm_eval_max_model_len
        if body.vllm_tensor_parallel_size is not None:
            settings.vllm_tensor_parallel_size = body.vllm_tensor_parallel_size
        if body.vllm_gpu_memory_utilization is not None:
            settings.vllm_gpu_memory_utilization = body.vllm_gpu_memory_utilization
        if body.vllm_max_model_len is not None:
            settings.vllm_max_model_len = body.vllm_max_model_len
        if body.vllm_dtype is not None:
            settings.vllm_dtype = body.vllm_dtype
        if body.vllm_data_parallel_size is not None:
            settings.vllm_data_parallel_size = body.vllm_data_parallel_size
        if body.hf_device_map is not None:
            settings.hf_device_map = body.hf_device_map
        if body.hf_torch_dtype is not None:
            settings.hf_torch_dtype = body.hf_torch_dtype
        if body.hf_load_in_8bit is not None:
            settings.hf_load_in_8bit = body.hf_load_in_8bit
        if body.hf_load_in_4bit is not None:
            settings.hf_load_in_4bit = body.hf_load_in_4bit

        try:
            progress = await manager.start_load(backend=body.backend)
        except LoadInProgressError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

        # 加载是分钟级的后台任务，这里立即返回；前端轮询 /model/status 看进度。
        return {
            "status": "loading",
            "model": settings.model_name,
            "backend": body.backend,
            "progress": progress.to_dict(),
        }

    @app.post("/model/unload")
    async def unload_model():
        """卸载模型；加载进行中则改为停止加载。"""
        logger.info("Unloading model — %s", manager.snapshot().model)
        try:
            action = await manager.unload_model()
        except Exception:
            logger.exception("Model unload failed")
            raise HTTPException(status_code=500, detail="Model unload failed")
        if action == "cancelling":
            return {
                "status": "cancelling",
                "model": manager.model_name or None,
                "detail": "已请求停止加载，权重读取返回后将释放显存",
            }
        return {"status": "unloaded", "model": None}

    app.include_router(chat.build_router(engine))
    app.include_router(models.build_router(engine))

    @app.on_event("shutdown")
    async def shutdown() -> None:
        await public.stop()
        await manager.close()

    logger.info(
        "LLM server ready — provider=%s model=%s listen=%s:%s",
        engine.provider,
        engine.model_name,
        settings.host,
        settings.port,
    )

    return app
