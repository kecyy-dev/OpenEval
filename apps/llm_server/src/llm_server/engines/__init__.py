from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any

from llm_server.config import (
    KEY_MODEL_DIR,
    apply_persisted_model_dir,
    default_model_dir,
    is_default_model_dir,
    model_dir_is_pinned,
    settings,
    state_store,
)
from llm_server.engines.base import BaseEngine, EngineResult, NoopEngine
from llm_server.progress import (
    STAGE_DISCOVER,
    STAGE_ENGINE,
    CancelToken,
    LoadCancelledError,
    ProgressCallback,
)

logger = logging.getLogger(__name__)

_available_models: list[dict] = []
_current_backend: str | None = None

WEIGHT_SUFFIX = ".safetensors"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


class ModelDirError(ValueError):
    """模型目录不可用（不存在 / 不是目录）。"""


def _noop_progress(stage: str, percent: float, message: str) -> None:
    """默认进度回调：只落日志，供不关心进度的调用方使用。"""

    logger.info("[%s] %3.0f%% %s", stage, percent, message)


def get_available_models() -> list[dict]:
    return _available_models


def _has_safetensors(dir_path: str, max_depth: int = 3) -> bool:
    try:
        with os.scandir(dir_path) as entries:
            for e in entries:
                if e.is_file() and e.name.endswith(WEIGHT_SUFFIX):
                    return True
                if e.is_dir() and max_depth > 1:
                    if _has_safetensors(e.path, max_depth - 1):
                        return True
        return False
    except PermissionError:
        return False


def _read_config(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _describe(entry_path: str, name: str) -> dict[str, Any]:
    """富化单个模型目录，供 UI 直接展示，无需二次请求。"""
    has_config = os.path.isfile(os.path.join(entry_path, "config.json"))
    config = _read_config(os.path.join(entry_path, "config.json")) if has_config else {}
    architectures = config.get("architectures") or []
    has_tokenizer = any(
        os.path.isfile(os.path.join(entry_path, token)) for token in TOKENIZER_FILES
    )
    formats: list[str] = ["HuggingFace"] if has_config else []
    formats.append("Safetensors")
    return {
        "name": name,
        "path": entry_path,
        "valid": True,
        "model_type": config.get("model_type", ""),
        "architectures": architectures if isinstance(architectures, list) else [],
        "has_tokenizer": has_tokenizer,
        "formats": formats,
    }


def discover_models(model_dir: str) -> list[dict]:
    """列出 ``model_dir`` 下所有含 safetensors 权重的子目录。"""
    if not model_dir or not os.path.isdir(model_dir):
        return []
    models: list[dict] = []
    with os.scandir(model_dir) as entries:
        for entry in sorted(entries, key=lambda e: e.name):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            if _has_safetensors(entry.path):
                models.append(_describe(entry.path, entry.name))
    return models


def get_model_dir() -> str:
    """当前生效的模型目录（绝对路径）。"""
    return os.path.abspath(settings.model_dir)


def _is_default_dir(directory: str) -> bool:
    return is_default_model_dir(directory)


def model_dir_state() -> dict[str, Any]:
    """模型目录的对外快照：当前值、默认值、来源与发现结果。"""
    directory = get_model_dir()
    return {
        "directory": directory,
        "default": os.path.abspath(default_model_dir()),
        "is_default": _is_default_dir(directory),
        "pinned": model_dir_is_pinned(),
        "persisted": state_store().get(KEY_MODEL_DIR),
        "count": len(_available_models),
        "models": list(_available_models),
    }


def _normalize_dir(directory: str) -> str:
    """规整模型目录输入。空串必须拒绝——``abspath("")`` 会退化成当前工作目录。"""
    cleaned = directory.strip()
    if not cleaned:
        raise ModelDirError("模型目录不能为空")
    return os.path.abspath(os.path.expanduser(cleaned))


def preview_model_dir(directory: str) -> dict[str, Any]:
    """只扫描不落盘，用于 UI 预览尚未应用的目录。"""
    path = _normalize_dir(directory)
    if not os.path.isdir(path):
        raise ModelDirError(f"模型目录不存在或不是目录：{path}")
    models = discover_models(path)
    return {"directory": path, "count": len(models), "models": models}


def set_model_dir(directory: str, *, persist: bool = True) -> dict[str, Any]:
    """切换模型目录；``persist=True`` 时落盘，下次启动自动沿用。"""
    path = _normalize_dir(directory)
    if not os.path.isdir(path):
        raise ModelDirError(f"模型目录不存在或不是目录：{path}")
    settings.model_dir = path
    if persist:
        state_store().set(KEY_MODEL_DIR, path)
        logger.info("Model directory changed to %s (persisted)", path)
    init_model_registry()
    return model_dir_state()


def init_model_registry() -> None:
    global _available_models
    apply_persisted_model_dir()
    model_dir = get_model_dir()
    _available_models = discover_models(model_dir)
    if _available_models:
        logger.info(
            "Discovered %d model(s) in %s: %s",
            len(_available_models),
            model_dir,
            [m["name"] for m in _available_models],
        )
    else:
        logger.warning("No valid models found in %s", model_dir)


VLLM_WINDOWS_ERROR = (
    "vLLM 不支持原生 Windows，请将后端改为 hf。"
    "如需使用 vLLM，请在 Linux 环境安装 llm_server[vllm]。"
)


def _vllm_available() -> bool:
    """Return whether vLLM can be imported in the current platform."""
    if sys.platform == "win32":
        return False
    try:
        import vllm  # noqa: F401

        return True
    except Exception as exc:
        logger.warning("vLLM is unavailable: %s", exc)
        return False


def backend_capabilities() -> dict[str, object]:
    """Return backend capabilities for API and UI consumers."""
    global _current_backend
    vllm_available = _vllm_available()
    supported_backends = ["auto", "hf", "lm_eval"]
    if vllm_available:
        supported_backends.insert(1, "vllm")
    return {
        "platform": sys.platform,
        "vllm_available": vllm_available,
        "supported_backends": supported_backends,
        "active_backend": _current_backend,
    }


def _resolve_model(model_dir: str) -> dict | None:
    """按 ``settings.model_name`` 命中目录，缺失时回退到首个。"""
    if not _available_models:
        return None
    target = settings.model_name or _available_models[0]["name"]
    match = next((m for m in _available_models if m["name"] == target), None)
    if not match:
        logger.warning(
            "Requested model '%s' not found in %s; available: %s. Using first: %s",
            target,
            model_dir,
            [m["name"] for m in _available_models],
            _available_models[0]["name"],
        )
        match = _available_models[0]
    if settings.model_name != match["name"]:
        settings.model_name = match["name"]
    if not settings.model_path:
        settings.model_path = match["path"]
    return match


def create_engine(
    backend: str = "auto",
    *,
    report: ProgressCallback | None = None,
    cancel: CancelToken | None = None,
) -> BaseEngine:
    """构建并加载一个引擎，全程回报进度、在可控环节响应取消。"""
    global _available_models, _current_backend

    emit = report or _noop_progress
    token = cancel or CancelToken()
    token.raise_if_cancelled()

    model_dir = get_model_dir()
    emit(STAGE_DISCOVER, 5.0, f"扫描模型目录 {model_dir}")
    _available_models = discover_models(model_dir)
    token.raise_if_cancelled()

    match = _resolve_model(model_dir)
    if match is None:
        logger.warning("No valid models found in %s", model_dir)
        return NoopEngine()

    # ── resolve "auto" to a concrete backend ──
    if backend == "auto":
        if _current_backend:
            backend = _current_backend
            logger.info("Auto backend: reusing previous backend '%s'", backend)
        else:
            backend = "lm_eval"
            logger.info("Auto backend: defaulting to lm_eval HFLM")

    label = f"{match['name']}（{backend}）"
    emit(STAGE_ENGINE, 25.0, f"初始化推理引擎 {label}")
    token.raise_if_cancelled()

    if backend == "vllm":
        if sys.platform == "win32":
            raise RuntimeError(VLLM_WINDOWS_ERROR)
        if not _vllm_available():
            raise RuntimeError(
                "vLLM 未安装或无法加载，请在 Linux 环境执行 "
                "uv sync --package llm_server --extra vllm 后重试。"
            )
        logger.info("Backend forced to lm_eval VLLM")
        from llm_server.engines.vllm_engine import LMEvalVLLMEngine

        engine: BaseEngine = LMEvalVLLMEngine()
    elif backend == "hf":
        logger.info("Backend forced to HuggingFace Transformers (fallback)")
        from llm_server.engines.hf_engine import HFEngine

        engine = HFEngine()
    elif backend == "lm_eval":
        logger.info("Backend forced to lm_eval HFLM")
        from llm_server.engines.hf_engine import LMEvalHFEngine

        engine = LMEvalHFEngine()
    else:
        raise ValueError(f"Unknown backend: {backend}")

    try:
        engine.load_model(report=emit, cancel=token)
    except LoadCancelledError:
        # 权重可能已经读进显存（引擎在阶段检查点之间自抛取消）。显式卸载再上抛，
        # 否则只能指望引用计数回收，显存释放时机不确定。
        try:
            engine.unload()
        except Exception as exc:
            logger.warning("Cleanup after cancelled load failed: %s", exc)
        raise

    _current_backend = backend
    return engine


__all__ = [
    "BaseEngine",
    "EngineResult",
    "ModelDirError",
    "NoopEngine",
    "create_engine",
    "get_available_models",
    "get_model_dir",
    "init_model_registry",
    "model_dir_state",
    "preview_model_dir",
    "set_model_dir",
    "_has_safetensors",
    "discover_models",
    "backend_capabilities",
    "VLLM_WINDOWS_ERROR",
    "_current_backend",
]
