from __future__ import annotations

import logging
import time

from llm_server.config import settings
from llm_server.engines.base import BaseEngine, EngineResult
from llm_server.engines.hf_engine import _count_tokens
from llm_server.progress import (
    STAGE_DEVICE,
    STAGE_WEIGHTS,
    WEIGHTS_START,
    CancelToken,
    ProgressCallback,
)

logger = logging.getLogger("llm_server.engine.vllm")


class LMEvalVLLMEngine(BaseEngine):
    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._model_name_str = settings.model_name
        self._model_path = settings.model_path or settings.model_name

    def load_model(
        self,
        report: ProgressCallback | None = None,
        cancel: CancelToken | None = None,
    ) -> None:
        from lm_eval.models.vllm_causallms import VLLM

        logger.info("Loading model via lm_eval VLLM: %s", self._model_path)
        t0 = time.perf_counter()

        if cancel is not None:
            cancel.raise_if_cancelled()
        if report is not None:
            report(STAGE_WEIGHTS, WEIGHTS_START, "启动 vLLM 引擎并加载权重")

        self._model = VLLM(
            trust_remote_code=settings.lm_eval_trust_remote_code,
            pretrained=self._model_path,
            dtype=settings.vllm_dtype,
            tensor_parallel_size=settings.vllm_tensor_parallel_size,
            gpu_memory_utilization=settings.vllm_gpu_memory_utilization,
            max_model_len=settings.vllm_max_model_len,
            data_parallel_size=settings.vllm_data_parallel_size,
            add_bos_token=settings.lm_eval_add_bos_token,
        )
        self._tokenizer = self._model.tokenizer

        if report is not None:
            report(STAGE_DEVICE, 94.0, "vLLM 引擎就绪")

        elapsed = time.perf_counter() - t0
        logger.info("lm_eval VLLM model loaded in %.2fs", elapsed)

    def build_prompt(
        self, messages: list[dict[str, str]], enable_thinking: bool = True
    ) -> str:
        if self._tokenizer is None:
            raise RuntimeError("Model not loaded")
        return self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> EngineResult:
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Model not loaded")

        max_tokens = max_tokens if max_tokens is not None else settings.max_tokens
        temperature = temperature if temperature is not None else settings.temperature
        top_p = top_p if top_p is not None else settings.top_p

        prompt_tokens = _count_tokens(prompt, self._tokenizer)

        logger.debug("lm_eval VLLM generating (max_tokens=%s, temp=%s)", max_tokens, temperature)
        t0 = time.perf_counter()

        from lm_eval.api.instance import Instance

        gen_kwargs = {
            "max_gen_toks": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": temperature > 0,
            **({"top_k": top_k} if top_k is not None else {}),
        }
        request = Instance("generate_until", {}, (prompt, gen_kwargs), 0)
        result = self._model.generate_until([request])

        elapsed = time.perf_counter() - t0
        text = result[0]
        completion_tokens = _count_tokens(text, self._tokenizer)
        total_tokens = prompt_tokens + completion_tokens

        logger.info(
            "lm_eval VLLM generate done in %.2fs — %d in + %d out tokens",
            elapsed,
            prompt_tokens,
            completion_tokens,
        )

        return EngineResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason="stop" if completion_tokens < max_tokens else "length",
        )

    def unload(self) -> None:
        if self._model is not None:
            logger.info("Unloading lm_eval VLLM model")
            import gc

            del self._model
            self._model = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            gc.collect()

    @property
    def model_name(self) -> str:
        return self._model_name_str

    @property
    def provider(self) -> str:
        return "lm_eval_vllm"

    @property
    def info(self) -> dict:
        return {
            **super().info,
            "engine": "lm_eval VLLM",
            "dtype": settings.vllm_dtype,
            "tensor_parallel_size": settings.vllm_tensor_parallel_size,
            "gpu_memory_utilization": settings.vllm_gpu_memory_utilization,
        }
