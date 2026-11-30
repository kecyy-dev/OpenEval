from __future__ import annotations

import os
from pathlib import Path

from common.registry import SERVICES, repo_root
from common.state import StateStore
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

KEY_MODEL_DIR = "model_dir"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OPE_LLM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = SERVICES["llm"].port

    # 独立对外 API 的配置、密钥哈希与用量数据库；空值时位于 state_file 旁。
    public_api_db: str = ""

    model_name: str = ""
    model_path: str | None = None
    # 仓库内的 models/，跨平台；用 uv run python scripts/hf_download.py 预先下载
    model_dir: str = str(repo_root() / "models")

    # lm_eval HFLM 引擎配置
    lm_eval_dtype: str = "auto"
    lm_eval_trust_remote_code: bool = False
    lm_eval_use_fast_tokenizer: bool = True
    lm_eval_add_bos_token: bool | None = None
    lm_eval_max_model_len: int | None = None

    # vLLM 引擎配置（经 lm_eval VLLM）
    vllm_tensor_parallel_size: int = 1
    vllm_gpu_memory_utilization: float = 0.9
    vllm_max_model_len: int | None = None
    vllm_dtype: str = "auto"
    vllm_data_parallel_size: int = 1

    # HF fallback 引擎配置
    hf_device_map: str = "auto"
    hf_torch_dtype: str = "float16"
    hf_load_in_8bit: bool = False
    hf_load_in_4bit: bool = False

    inference_max_concurrency: int = Field(default=1, ge=1)
    inference_queue_size: int = Field(default=8, ge=0)
    inference_timeout_seconds: float = Field(default=300.0, gt=0)
    max_allowed_tokens: int = Field(default=32768, ge=1)

    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95
    enable_thinking: bool = True

    log_level: str = "INFO"
    log_file: str = str(Path.cwd() / "logs" / "llm_server.log")

    # 运行期设置的落盘位置（模型目录等 UI 可调项）
    state_file: str = str(repo_root() / "data" / "llm_server.json")


settings = Settings()

# 仅记录真正来自环境变量 / .env 的字段，用于判定持久化值能否覆盖默认值。
_env_fields = frozenset(settings.model_fields_set)


def default_model_dir() -> str:
    """项目内置的模型目录（仓库根 ``models/``）。"""
    return str(repo_root() / "models")


def state_store() -> StateStore:
    return StateStore(settings.state_file)


def model_dir_is_pinned() -> bool:
    """``OPE_LLM_MODEL_DIR`` 显式设置时，环境变量优先于持久化值。"""
    return "model_dir" in _env_fields


def is_default_model_dir(directory: str) -> bool:
    return os.path.normcase(os.path.abspath(directory)) == os.path.normcase(
        os.path.abspath(default_model_dir())
    )


_persisted_applied = False


def apply_persisted_model_dir(force: bool = False) -> str | None:
    """启动时回填上次在 UI 里保存的模型目录。

    三重约束：只生效一次；环境变量已指定时让位；``model_dir`` 被调用方显式
    改过时保留调用方的值（持久化值只用来替换代码默认值）。返回生效的目录，
    未生效时返回 ``None``。
    """
    global _persisted_applied
    if _persisted_applied and not force:
        return None
    _persisted_applied = True
    if model_dir_is_pinned() or not is_default_model_dir(settings.model_dir):
        return None
    persisted = state_store().get(KEY_MODEL_DIR)
    if not isinstance(persisted, str) or not persisted.strip():
        return None
    directory = os.path.abspath(persisted)
    if not os.path.isdir(directory):
        return None
    settings.model_dir = directory
    return directory


__all__ = [
    "KEY_MODEL_DIR",
    "Settings",
    "apply_persisted_model_dir",
    "default_model_dir",
    "is_default_model_dir",
    "model_dir_is_pinned",
    "settings",
    "state_store",
]
