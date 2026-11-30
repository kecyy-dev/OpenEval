"""只暴露 OpenAI 文本推理 API 的独立监听器。"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import socket
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from common.registry import SERVICES
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.exceptions import HTTPException

from llm_server.config import settings
from llm_server.public_api_store import AccessError, PublicConfig, PublicStore
from llm_server.routers.chat import ChatCompletionRequest, complete_chat
from llm_server.runtime import EngineManager

logger = logging.getLogger("llm_server.public_api")
MAX_BODY_BYTES = 1024 * 1024
_STREAM_TASKS: set[asyncio.Task] = set()


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_usage: bool = False


class PublicChatRequest(ChatCompletionRequest):
    model_config = ConfigDict(extra="forbid")
    stream_options: StreamOptions | None = None
    max_completion_tokens: int | None = Field(default=None, ge=1, strict=True)
    n: int = Field(default=1, ge=1, le=1, strict=True)
    user: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def resolve_output_limit(self) -> PublicChatRequest:
        if self.max_completion_tokens is not None:
            if self.max_tokens is not None and self.max_tokens != self.max_completion_tokens:
                raise ValueError("max_tokens 与 max_completion_tokens 不一致")
            self.max_tokens = self.max_completion_tokens
        return self


def error_response(status: int, message: str, code: str) -> JSONResponse:
    kind = "authentication_error" if status == 401 else (
        "rate_limit_error" if status == 429 else "invalid_request_error"
    )
    headers = {"Retry-After": "60"} if status == 429 else {}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(status_code=status, headers=headers, content={"error": {
        "message": message, "type": kind, "param": None, "code": code,
    }})


def create_public_app(engine: EngineManager, store: PublicStore,
                      is_enabled: Any, streaming_enabled: Any = lambda: False) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(AccessError)
    async def access_error(_: Request, exc: AccessError) -> JSONResponse:
        return error_response(exc.status, exc.message, exc.code)

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        # 不向外部暴露配置路径、内部异常或模型加载管理操作提示。
        message = str(exc.detail) if exc.status_code in (429, 504) else "请求无法处理"
        return error_response(exc.status_code, message, "request_failed")

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, __: RequestValidationError) -> JSONResponse:
        return error_response(400, "请求格式不正确或参数不受支持", "invalid_request_error")

    @app.exception_handler(Exception)
    async def server_error(_: Request, exc: Exception) -> JSONResponse:
        logger.error("Public API request failed (%s)", type(exc).__name__)
        return error_response(500, "模型服务暂时无法处理请求", "server_error")

    @app.middleware("http")
    async def authenticate(request: Request, call_next: Any):
        if not is_enabled():
            return error_response(503, "对外 API 已关闭", "api_disabled")
        try:
            key_id, policy = store.authenticate(request.headers.get("authorization", ""))
        except AccessError as exc:
            return error_response(exc.status, exc.message, exc.code)
        request.state.key_id, request.state.policy = key_id, policy
        return await call_next(request)

    @app.get("/v1/models")
    async def models(request: Request) -> dict[str, Any]:
        request_id = store.reserve(request.state.key_id, 0)
        store.finish(request_id)
        model = engine.model_name if engine.is_ready else ""
        return {"object": "list", "data": [{
            "id": model, "object": "model", "created": int(time.time()), "owned_by": "openeval",
        }] if model else []}

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > MAX_BODY_BYTES:
                raise AccessError(413, "请求体不能超过 1 MiB", "request_too_large")
        try:
            req = PublicChatRequest.model_validate_json(bytes(data))
        except ValidationError:
            raise AccessError(400, "请求格式不正确或参数不受支持",
                              "invalid_request_error") from None
        if req.stream and (not streaming_enabled()
                           or not getattr(engine, "supports_streaming", False)):
            raise AccessError(400, "流式响应未启用或当前引擎不支持流式响应",
                              "unsupported_parameter")
        if not engine.is_ready or req.model != engine.model_name:
            raise AccessError(400, "模型尚未就绪或模型名称不匹配", "model_not_available")
        req.max_tokens = req.max_tokens or settings.max_tokens
        request_id = store.reserve(request.state.key_id, req.max_tokens)
        try:
            prompt_tokens = await engine.count_prompt_tokens(
                [{"role": m.role, "content": m.content} for m in req.messages], req.enable_thinking)
            store.reserve_prompt(request_id, prompt_tokens)
        except BaseException:
            store.finish(request_id, failed=True)
            raise
        if req.stream:
            return stream_response(engine, store, request_id, req)
        try:
            result = await complete_chat(engine, req)
        except BaseException as exc:
            finish_failed_generation(store, request_id, exc)
            raise
        store.finish(request_id, result.usage.prompt_tokens, result.usage.completion_tokens)
        return result

    return app


def finish_failed_generation(store: PublicStore, request_id: str, error: BaseException) -> None:
    """Keep per-key concurrency reserved until a timed-out engine worker really finishes."""
    cause: BaseException | None = error
    worker = None
    seen: set[int] = set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        worker = getattr(cause, 'worker', None)
        if worker is not None:
            break
        cause = cause.__cause__
    if worker is None:
        store.finish(request_id, failed=True, uncertain=True)
        return

    def settled(done: asyncio.Task) -> None:
        try:
            result = done.result()
            store.finish(request_id, result.prompt_tokens, result.completion_tokens, failed=True)
        except BaseException:
            store.finish(request_id, failed=True, uncertain=True)

    worker.add_done_callback(settled)


def stream_response(engine: EngineManager, store: PublicStore, request_id: str,
                    req: PublicChatRequest) -> StreamingResponse:
    async def events():
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        connected = True
        identity = {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion.chunk",
                    "created": int(time.time()), "model": req.model}
        def push(text: str) -> None:
            if connected:
                loop.call_soon_threadsafe(queue.put_nowait, text)
        def chunk(delta: dict, finish: str | None = None) -> str:
            return "data: " + json.dumps({**identity, "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish}]},
                ensure_ascii=False) + "\n\n"
        async def generate():
            try:
                result, _ = await engine.generate(
                    [{"role": m.role, "content": m.content} for m in req.messages],
                    enable_thinking=req.enable_thinking, max_tokens=req.max_tokens,
                    temperature=req.temperature, top_p=req.top_p, top_k=req.top_k, on_text=push)
                store.finish(request_id, result.prompt_tokens, result.completion_tokens)
                return result
            except BaseException as exc:
                finish_failed_generation(store, request_id, exc)
                raise
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)
        task = asyncio.create_task(generate())
        _STREAM_TASKS.add(task)
        task.add_done_callback(_STREAM_TASKS.discard)
        # 客户端断开后生成仍由执行器持有，直到结束才结算用量并释放并发名额。
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        try:
            yield chunk({"role": "assistant", "content": ""})
            while True:
                try:
                    text = await asyncio.wait_for(queue.get(), timeout=15)
                    if text is None:
                        break
                    yield chunk({"content": text})
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
            result = await asyncio.shield(task)
            yield chunk({}, result.finish_reason)
            if req.stream_options and req.stream_options.include_usage:
                yield "data: " + json.dumps({**identity, "choices": [], "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.total_tokens}}) + "\n\n"
            yield "data: [DONE]\n\n"
        except Exception:
            yield 'data: {"error":{"message":"模型生成失败","type":"server_error"}}\n\n'
            yield "data: [DONE]\n\n"
        finally:
            connected = False
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class ListenerServer(uvicorn.Server):
    # 外层模型服务拥有信号处理，子监听器不覆盖它。
    @contextlib.contextmanager
    def capture_signals(self):
        yield

    def install_signal_handlers(self) -> None:
        pass


class PublicAPI:
    def __init__(self, engine: EngineManager, path: Path) -> None:
        self.store = PublicStore(path)
        self.config = self.store.config()
        self.server: ListenerServer | None = None
        self.task: asyncio.Task | None = None
        self.lock = asyncio.Lock()
        self.error = ""
        self.app = create_public_app(engine, self.store, lambda: self.config.enabled,
                                     lambda: self.config.streaming_enabled)

    def status(self) -> dict[str, Any]:
        running = bool(self.server and self.server.started and self.task and not self.task.done())
        return {**self.config.model_dump(), "running": running, "error": self.error,
                "base_url": f"http://<服务器地址>:{self.config.port}/v1",
                "keys": self.store.keys(), "usage_timezone": "UTC",
                "supported_endpoints": ["GET /v1/models", "POST /v1/chat/completions"]}

    async def start(self) -> None:
        if not self.config.enabled:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # Windows 不用 SO_REUSEADDR，确保端口占用时明确失败。
            sock.bind((self.config.host, self.config.port))
            sock.listen(128)
            sock.setblocking(False)
            server = ListenerServer(uvicorn.Config(
                self.app, log_level="warning", access_log=False, proxy_headers=False,
                lifespan="off", timeout_graceful_shutdown=5, http="h11",
            ))
            self.server = server
            self.task = asyncio.create_task(server.serve(sockets=[sock]))
            for _ in range(100):
                if self.task.done():
                    await self.task
                    raise OSError("对外 API 监听器提前退出")
                if server.started:
                    self.error = ""
                    return
                await asyncio.sleep(0.02)
            raise OSError("对外 API 启动超时")
        except BaseException:
            sock.close()
            await self.stop()
            raise

    async def stop(self) -> None:
        if self.server:
            self.server.should_exit = True
        if self.task:
            try:
                await asyncio.wait_for(asyncio.shield(self.task), timeout=8)
            except TimeoutError:
                self.task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self.task
            finally:
                self.task = None
                self.server = None

    async def restore(self) -> None:
        self.store.recover()
        try:
            await self.start()
        except OSError:
            self.error = "对外 API 启动失败，请检查端口占用或监听地址"
            logger.error(self.error)

    async def update(self, config: PublicConfig) -> dict[str, Any]:
        async with self.lock:
            if config.enabled and config.port in {spec.port for spec in SERVICES.values()}:
                raise AccessError(400, "对外 API 端口不能与内部服务端口相同", "port_conflict")
            if config.enabled and not any(key["enabled"] for key in self.store.keys()):
                raise AccessError(400, "请先创建至少一个启用的 API Key", "key_required")
            old = self.config
            # 关闭时先拒绝新请求，再等待已接收请求退出。
            self.config = PublicConfig(**{**old.model_dump(), "enabled": False})
            await self.stop()
            self.config = config
            try:
                await self.start()
                self.store.save_config(config)
            except (OSError, sqlite3.Error) as exc:
                self.config = old
                await self.stop()
                try:
                    await self.start()
                except OSError:
                    self.error = "恢复原对外 API 监听失败"
                raise AccessError(409, "保存或启动失败，请检查端口占用及数据目录权限",
                                  "listener_failed") from exc
            return self.status()
