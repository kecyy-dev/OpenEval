from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from llm_server.engines import BaseEngine
from llm_server.runtime import InferenceTimeoutError, QueueFullError

logger = logging.getLogger("llm_server.api.chat")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=0, strict=True)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    enable_thinking: bool = True


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: UsageInfo


def _to_dict(messages: list[ChatMessage]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in messages]


async def complete_chat(engine: BaseEngine, req: ChatCompletionRequest) -> ChatCompletionResponse:
    """内部接口和独立对外 API 共用的生成实现。"""
    if req.stream:
        raise HTTPException(status_code=400, detail="Streaming not supported")

    loaded = engine.model_name
    if not loaded:
        raise HTTPException(
            status_code=400,
            detail="No model loaded. Use /model/reload to load a model first.",
        )
    if req.model != loaded:
        raise HTTPException(
            status_code=400,
            detail=f"Requested model '{req.model}' does not match loaded model '{loaded}'.",
        )

    logger.info(
        "Chat completion request — model=%s, messages=%d, max_tokens=%s",
        req.model,
        len(req.messages),
        req.max_tokens,
    )

    try:
        result, elapsed = await engine.generate(
            _to_dict(req.messages),
            enable_thinking=req.enable_thinking,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            **({"top_k": req.top_k} if req.top_k is not None else {}),
        )
    except QueueFullError as exc:
        raise HTTPException(status_code=429, detail="Inference queue is full") from exc
    except InferenceTimeoutError as exc:
        raise HTTPException(status_code=504, detail="Inference timed out") from exc
    except RuntimeError:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail="Model generation failed") from None
    except Exception as exc:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail="Model generation failed") from exc
    logger.info(
        "Chat completion done in %.2fs \u2014 usage: %d in / %d out / %d total",
        elapsed,
        result.prompt_tokens,
        result.completion_tokens,
        result.total_tokens,
    )

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=req.model,
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(role="assistant", content=result.text),
                finish_reason=result.finish_reason,
            )
        ],
        usage=UsageInfo(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
        ),
    )


def build_router(engine: BaseEngine) -> APIRouter:
    """每次调用返回独立 router，避免多次建 app 时重复注册路由。"""
    router = APIRouter()

    @router.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> ChatCompletionResponse:
        return await complete_chat(engine, req)

    return router
