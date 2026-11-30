from __future__ import annotations

from common.registry import SERVICES
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    host: str = "127.0.0.1"
    port: int = SERVICES["webui"].port
    log_level: str = "info"
    reload: bool = True

    evaluator_endpoint: str = SERVICES["evaluator"].base_url
    llm_server_endpoint: str = SERVICES["llm"].base_url
    downloader_endpoint: str = SERVICES["downloader"].base_url

    sqlite_path: str = "data/eval.db"
    task_center_path: str = "data/task-center.db"
    auth_db: str = ""  # Empty: webui-auth.sqlite alongside task_center_path.

    frontend_dist: str = ""

    model_config = {"env_prefix": "OPE_", "env_file": ".env"}


settings = Settings()
