from __future__ import annotations

import inspect
import logging
import os
import platform
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase, TextStreamer

from llm_server.config import settings
from llm_server.engines.base import BaseEngine, EngineResult
from llm_server.progress import (
    STAGE_COMPILE,
    STAGE_DEVICE,
    STAGE_WEIGHTS,
    WEIGHTS_START,
    CancelToken,
    ProgressCallback,
    weight_progress,
)

logger = logging.getLogger("llm_server.engine.hf")

CUDA_AVAILABLE = getattr(torch, "cuda", None) is not None and torch.cuda.is_available()


@contextmanager
def windows_weight_reader() -> Iterator[None]:
    """在支持 pread 的 Windows 环境避开大分片 mmap storage 切片崩溃。"""
    if platform.system() != "Windows":
        yield
        return
    import safetensors.torch as safetensors_torch
    import transformers.modeling_utils as modeling_utils

    original = modeling_utils.safe_open
    if "backend" not in inspect.signature(original).parameters:
        yield
        return
    original_torch = safetensors_torch.safe_open

    def safe_open(*args: Any, **kwargs: Any) -> Any:
        kwargs["backend"] = "pread"
        return original(*args, **kwargs)

    modeling_utils.safe_open = safe_open
    safetensors_torch.safe_open = safe_open
    try:
        yield
    finally:
        modeling_utils.safe_open = original
        safetensors_torch.safe_open = original_torch


class CallbackStreamer(TextStreamer):
    def __init__(self, tokenizer: Any, callback: Callable[[str], None]) -> None:
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.callback = callback

    def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
        if text:
            self.callback(text)


def _resolve_dtype() -> torch.dtype:
    mapping: dict[str, torch.dtype] = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "auto": "auto",
    }
    return mapping.get(settings.hf_torch_dtype, "auto")


def _resolve_lm_eval_dtype() -> str | torch.dtype:
    return settings.lm_eval_dtype


def _count_tokens(text: str, tokenizer: PreTrainedTokenizerBase) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def _require_local_path(model_path: str) -> None:
    """拒绝HF repo id，确保只加载本地权重、绝不联网下载。

    ``repo/权重组`` 形式的 id（含单个 ``/``）交给 from_pretrained 会被解释成
    远端仓库并触发下载，这里提前拦截并给出可操作的错误信息。
    """
    if not os.path.isdir(model_path):
        raise ValueError(
            f"模型路径不存在或不是目录：{model_path}。"
            "OpenEval 只加载本地权重，不支持从 HuggingFace Hub 下载；"
            "请先手动下载模型并填写本地绝对路径。"
        )


def _emit(
    report: ProgressCallback | None,
    stage: str,
    percent: float,
    message: str,
) -> None:
    if report is not None:
        report(stage, percent, message)


def _token(
    cancel: CancelToken | None,
    report: ProgressCallback | None,
    stage: str,
    percent: float,
    message: str,
) -> None:
    if cancel is not None:
        cancel.raise_if_cancelled()
    _emit(report, stage, percent, message)


class HFEngine(BaseEngine):
    def __init__(self) -> None:
        self._model: Any = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._model_name_str = settings.model_name
        self._model_path = settings.model_path or settings.model_name

    def load_model(
        self,
        report: ProgressCallback | None = None,
        cancel: CancelToken | None = None,
    ) -> None:
        logger.info("Loading model via HuggingFace Transformers: %s", self._model_path)
        t0 = time.perf_counter()

        _token(cancel, report, STAGE_WEIGHTS, WEIGHTS_START, "校验本地模型路径")
        _require_local_path(self._model_path)

        dtype = _resolve_dtype()
        device_map = settings.hf_device_map

        if not CUDA_AVAILABLE:
            logger.warning("CUDA is not available, falling back to CPU")
            device_map = "cpu"

        _token(cancel, report, STAGE_WEIGHTS, WEIGHTS_START + 1, "加载 Tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(
            self._model_path, local_files_only=True,
            trust_remote_code=settings.lm_eval_trust_remote_code)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs: dict[str, Any] = {
            "device_map": device_map,
            "dtype": dtype,
            # 只允许本地权重：传HF repo id 时直接报错，避免隐式联网下载。
            "local_files_only": True,
            "trust_remote_code": settings.lm_eval_trust_remote_code,
        }
        if CUDA_AVAILABLE:
            model_kwargs["attn_implementation"] = "sdpa"
        if settings.hf_load_in_8bit:
            model_kwargs["load_in_8bit"] = True
        if settings.hf_load_in_4bit:
            model_kwargs["load_in_4bit"] = True

        _emit(report, STAGE_WEIGHTS, WEIGHTS_START + 2, "加载模型权重")
        with windows_weight_reader(), weight_progress(self._model_path, report):
            model = AutoModelForCausalLM.from_pretrained(self._model_path, **model_kwargs)
        model.eval()

        _token(cancel, report, STAGE_DEVICE, 88.0, f"迁移到 {model.device}")
        if CUDA_AVAILABLE and str(model.device) == "cpu":
            logger.warning("Model loaded on CPU despite CUDA being available; forcing to cuda:0")
            model = model.to("cuda:0")

        _token(cancel, report, STAGE_COMPILE, 94.0, "torch.compile 图编译")
        if CUDA_AVAILABLE:
            try:
                model = torch.compile(model, mode="reduce-overhead")
                logger.info("torch.compile enabled (mode=reduce-overhead)")
            except Exception as exc:
                logger.warning("torch.compile failed: %s", exc)

        self._model = model
        self._tokenizer = tokenizer

        elapsed = time.perf_counter() - t0
        logger.info("HF model loaded in %.2fs on %s", elapsed, self._model.device)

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
        on_text: Callable[[str], None] | None = None,
    ) -> EngineResult:
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Model not loaded")

        max_tokens = max_tokens if max_tokens is not None else settings.max_tokens
        temperature = temperature if temperature is not None else settings.temperature
        top_p = top_p if top_p is not None else settings.top_p

        prompt_tokens = _count_tokens(prompt, self._tokenizer)

        logger.debug("HF generating (max_tokens=%s, temp=%s)", max_tokens, temperature)
        t0 = time.perf_counter()

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                **({"top_k": top_k} if top_k is not None else {}),
                **({"streamer": CallbackStreamer(self._tokenizer, on_text)} if on_text else {}),
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        elapsed = time.perf_counter() - t0
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        completion_tokens = len(generated_ids)
        total_tokens = prompt_tokens + completion_tokens

        text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        logger.info(
            "HF generate done in %.2fs — %d in + %d out tokens",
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
            logger.info("Unloading HF model")
            import gc

            del self._model
            self._model = None
            if CUDA_AVAILABLE:
                torch.cuda.empty_cache()
            gc.collect()

    @property
    def model_name(self) -> str:
        return self._model_name_str

    @property
    def provider(self) -> str:
        return "huggingface"

    @property
    def info(self) -> dict:
        device = str(self._model.device) if self._model is not None else "N/A"
        return {
            **super().info,
            "engine": "HuggingFace Transformers",
            "device_map": settings.hf_device_map,
            "dtype": settings.hf_torch_dtype,
            "device": device,
            "load_in_8bit": settings.hf_load_in_8bit,
            "load_in_4bit": settings.hf_load_in_4bit,
        }


class LMEvalHFEngine(BaseEngine):
    def __init__(self) -> None:
        self._model = None
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._model_name_str = settings.model_name
        self._model_path = settings.model_path or settings.model_name

    def load_model(
        self,
        report: ProgressCallback | None = None,
        cancel: CancelToken | None = None,
    ) -> None:
        from lm_eval.models.huggingface import HFLM

        logger.info("Loading model via lm_eval HFLM: %s", self._model_path)
        t0 = time.perf_counter()

        _token(cancel, report, STAGE_WEIGHTS, WEIGHTS_START, "校验本地模型路径")
        _require_local_path(self._model_path)

        dtype = _resolve_lm_eval_dtype()

        hf_kwargs = dict(
            pretrained=self._model_path,
            dtype=dtype,
            device="cuda" if CUDA_AVAILABLE else "cpu",
            batch_size=1,
            max_length=settings.lm_eval_max_model_len,
            trust_remote_code=settings.lm_eval_trust_remote_code,
            use_fast_tokenizer=settings.lm_eval_use_fast_tokenizer,
            add_bos_token=settings.lm_eval_add_bos_token,
        )
        # HFLM 内部封装了 tokenizer + 权重读取，外层只能给出阶段级进度；
        # safetensors 包裹仍然生效，因此权重分片级别的百分比可见。
        with windows_weight_reader(), weight_progress(self._model_path, report):
            self._model = HFLM(**hf_kwargs)
        self._tokenizer = self._model.tokenizer

        elapsed = time.perf_counter() - t0
        device = str(self._model.device)
        logger.info("lm_eval HFLM model loaded in %.2fs on %s", elapsed, device)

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
        on_text: Callable[[str], None] | None = None,
    ) -> EngineResult:
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Model not loaded")

        max_tokens = max_tokens if max_tokens is not None else settings.max_tokens
        temperature = temperature if temperature is not None else settings.temperature
        top_p = top_p if top_p is not None else settings.top_p

        prompt_tokens = _count_tokens(prompt, self._tokenizer)

        logger.debug("lm_eval generating (max_tokens=%s, temp=%s)", max_tokens, temperature)
        t0 = time.perf_counter()

        if on_text is not None:
            adapter = HFEngine()
            adapter._model = self._model.model
            adapter._tokenizer = self._tokenizer
            return adapter.generate(prompt, max_tokens, temperature, top_p, top_k, on_text)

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
            "lm_eval generate done in %.2fs — %d in + %d out tokens",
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
            logger.info("Unloading lm_eval HFLM model")
            import gc

            del self._model
            self._model = None
            if CUDA_AVAILABLE:
                torch.cuda.empty_cache()
            gc.collect()

    @property
    def model_name(self) -> str:
        return self._model_name_str

    @property
    def provider(self) -> str:
        return "lm_eval_hf"

    @property
    def info(self) -> dict:
        device = str(self._model.device) if self._model is not None else "N/A"
        return {
            **super().info,
            "engine": "lm_eval HFLM",
            "dtype": settings.lm_eval_dtype,
            "device": device,
        }
