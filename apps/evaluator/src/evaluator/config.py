from __future__ import annotations

from typing import Literal

from common.registry import SERVICES
from pydantic import SecretStr
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    host: str = "127.0.0.1"
    port: int = SERVICES["evaluator"].port
    log_level: str = "info"
    reload: bool = False

    sqlite_path: str = "data/eval.db"
    log_file: str = "./logs/evaluator.log"

    #: 数据集目录。与下载服务的 dataset_dir 默认同值，但两者独立配置。
    dataset_dir: str = "data/datasets"

    #: llm_server 地址。只走 HTTP，不 import 对方代码。
    llm_base_url: str = SERVICES["llm"].base_url
    llm_api_mode: Literal["openeval", "openai", "openai_chat"] = "openeval"
    llm_model_id: str = ""
    llm_api_key: SecretStr = SecretStr("")
    embedding_base_url: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_api_key: SecretStr = SecretStr("")
    embedding_timeout: float = 60.0
    embedding_retries: int = 2
    mapfin_source_dir: str = "reference/MapFinBen/data"
    mapping_source_dirs: list[str] = []
    downloader_endpoint: str = SERVICES["downloader"].base_url

    #: 单次推理请求超时（秒）。
    inference_timeout: float = 600.0

    #: 单任务最长运行时长（秒）。0 表示不限 —— 样本之间的看门狗。
    task_max_seconds: float = 0.0

    #: 排队等待的任务上限。
    runner_queue_size: int = 8
    plugins: list[str] = []

    model_config = {"env_prefix": "OPE_EVALUATOR_", "env_file": ".env"}


settings = Settings()
