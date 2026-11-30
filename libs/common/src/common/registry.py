"""OpenEval 子系统的静态注册表。

守护进程与CLI 都从这里读取服务名、端口和健康检查路径，避免两处各维护一份。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from common.ports import load_ports

_PORTS = load_ports()
# 对外 API 由模型服务按开关动态监听，不属于守护进程的独立子系统。
DEFAULT_PUBLIC_API_PORT = 20004


@dataclass(frozen=True)
class ServiceSpec:
    """一个可被守护进程管理的子系统。"""

    key: str
    label: str
    package: str
    module: str
    port: int
    health_path: str
    flag: str

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}{self.health_path}"


SERVICES: dict[str, ServiceSpec] = {
    "webui": ServiceSpec(
        key="webui",
        label="WebUI",
        package="webui",
        module="webui.main",
        port=_PORTS["webui"],
        health_path="/api/health",
        flag="--webui",
    ),
    "llm": ServiceSpec(
        key="llm",
        label="模型服务",
        package="llm_server",
        module="llm_server.main",
        port=_PORTS["llm"],
        health_path="/health",
        flag="--llm",
    ),
    "evaluator": ServiceSpec(
        key="evaluator",
        label="评测服务",
        package="evaluator",
        module="evaluator.main",
        port=_PORTS["evaluator"],
        health_path="/health",
        flag="--eval",
    ),
    "downloader": ServiceSpec(
        key="downloader",
        label="下载服务",
        package="downloader",
        module="downloader.main",
        port=_PORTS["downloader"],
        health_path="/health",
        flag="--dl",
    ),
}

SERVICE_KEYS: tuple[str, ...] = tuple(SERVICES)

LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_LOG_DIR = "logs"

LOG_FILE_NAMES: dict[str, str] = {
    "webui": "webui.log",
    "llm": "llm_server.log",
    "evaluator": "evaluator.log",
}

CORS_ORIGINS: list[str] = [
    SERVICES["webui"].base_url,
    f"http://localhost:{SERVICES['webui'].port}",
    "http://127.0.0.1:25173",
    "http://localhost:25173",
]


def repo_root() -> Path:
    """定位仓库根目录（libs/common/src/common/registry.py 向上四层）。"""
    return Path(__file__).resolve().parents[4]


def log_path_for(key: str) -> Path:
    """返回某服务约定的日志文件路径。"""
    name = LOG_FILE_NAMES.get(key, f"{key}.log")
    return repo_root() / DEFAULT_LOG_DIR / name


__all__ = [
    "CORS_ORIGINS",
    "DEFAULT_PUBLIC_API_PORT",
    "DEFAULT_LOG_DIR",
    "LOG_BACKUP_COUNT",
    "LOG_DATE_FORMAT",
    "LOG_FILE_NAMES",
    "LOG_FORMAT",
    "LOG_MAX_BYTES",
    "SERVICES",
    "SERVICE_KEYS",
    "ServiceSpec",
    "log_path_for",
    "repo_root",
]
