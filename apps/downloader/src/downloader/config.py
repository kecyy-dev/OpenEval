"""下载服务配置：落盘目录、下载源、访问令牌。

优先级（与模型服务一致）：代码默认值 < 持久化文件 < 环境变量。

**下载源是三选一的预设**，不是自由文本：

* ``official`` —— huggingface.co（``HF_ENDPOINT`` 置空）
* ``mirror``   —— ``https://hf-mirror.com``
* ``custom``   —— 用户填的任意 http(s) 地址

只有选 ``custom`` 时 ``endpoint`` 才有意义；切换预设不会丢失已填的地址，
方便来回切换。环境变量（``HF_ENDPOINT`` / ``OPE_DOWNLOADER_ENDPOINT``）会锁定
下载源，此时 UI 的选择不生效。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from common.registry import SERVICES, repo_root
from common.secrets import PREFIX, SecretBox
from common.state import StateStore
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

KEY_MODEL_DIR = "model_dir"
KEY_DATASET_DIR = "dataset_dir"
KEY_SOURCE = "source"
KEY_ENDPOINT = "endpoint"
KEY_TOKEN = "token"
KEY_MODELSCOPE_TOKEN = "modelscope_token"
KEY_MIRROR_FALLBACK = "mirror_fallback_enabled"

DEFAULT_MIRROR = "https://hf-mirror.com"
OFFICIAL_HOST = "huggingface.co"

SOURCE_OFFICIAL = "official"
SOURCE_MIRROR = "mirror"
SOURCE_CUSTOM = "custom"
# 环境变量锁定时对外呈现的模式（不是用户能选的）
SOURCE_ENV = "env"

SOURCE_PRESETS: dict[str, str] = {
    SOURCE_OFFICIAL: "",
    SOURCE_MIRROR: DEFAULT_MIRROR,
}

SOURCE_LABELS: dict[str, str] = {
    SOURCE_OFFICIAL: "官方源 huggingface.co",
    SOURCE_MIRROR: "镜像 hf-mirror.com",
    SOURCE_CUSTOM: "自定义地址",
    SOURCE_ENV: "由环境变量指定",
}

_PERSISTED_KEYS = (KEY_MODEL_DIR, KEY_DATASET_DIR, KEY_SOURCE, KEY_ENDPOINT, KEY_TOKEN,
                   KEY_MODELSCOPE_TOKEN, KEY_MIRROR_FALLBACK)


def normalize_source(value: object) -> str:
    """校验下载源模式；非法值退回官方源。"""
    text = str(value or "").strip().lower()
    return text if text in (SOURCE_OFFICIAL, SOURCE_MIRROR, SOURCE_CUSTOM) else SOURCE_OFFICIAL


def validate_endpoint(value: str) -> str:
    """校验自定义下载源地址。空串允许（等价于官方源）。"""
    url = (value or "").strip().rstrip("/")
    if not url:
        return ""
    if not url.startswith(("http://", "https://")):
        raise ValueError("下载源需以 http:// 或 https:// 开头")
    if len(url) > 300:
        raise ValueError("下载源地址过长")
    return url


@dataclass(frozen=True)
class ResolvedSource:
    """当前生效的下载源。

    ``url`` 为空表示官方源（hub 会用内置默认值）。``locked`` 为真表示被环境变量
    接管，UI 不应允许修改。
    """

    mode: str
    url: str
    locked: bool = False

    @property
    def display(self) -> str:
        return self.url or OFFICIAL_HOST

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.mode,
            "source_label": SOURCE_LABELS.get(self.mode, self.mode),
            "source_url": self.url,
            "source_display": self.display,
            "source_locked": self.locked,
        }


def env_endpoint() -> str:
    """环境变量指定的下载源（hub 原生变量优先）。"""
    for key in ("HF_ENDPOINT", "OPE_DOWNLOADER_ENDPOINT"):
        value = os.environ.get(key, "").strip().rstrip("/")
        if value:
            return value
    return ""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OPE_DOWNLOADER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = SERVICES["downloader"].port

    # 下载根目录。模型与数据集分开，与仓库既有目录约定一致。
    model_dir: str = str(repo_root() / "models")
    dataset_dir: str = str(repo_root() / "data" / "datasets")

    # 下载源预设（official / mirror / custom）与自定义地址
    source: str = SOURCE_OFFICIAL
    endpoint: str = ""
    # HuggingFace 访问令牌（私有 / gated 仓库）。持久化后不回显明文。
    token: str = ""
    modelscope_token: str = ""
    mirror_fallback_enabled: bool = False

    # huggingface_hub 的共享缓存根目录
    cache_dir: str = str(repo_root() / ".hf-cache")

    # 同时进行的下载任务数上限
    max_concurrent: int = Field(default=2, ge=1, le=8)
    # 单个文件下载停滞多少秒后判定失败（0 表示不限制）
    stall_timeout: int = Field(default=0, ge=0)
    # 单个仓库允许的体积上限（GB，0 表示不限制），挡住"手滑填错 ID"
    max_repo_gb: int = Field(default=0, ge=0)
    # 内存中保留的历史任务条数
    max_history: int = Field(default=50, ge=1)

    log_level: str = "INFO"
    log_file: str = str(Path.cwd() / "logs" / "downloader.log")

    # 运行期设置的落盘位置
    state_file: str = str(repo_root() / "data" / "downloader.json")


settings = Settings()

_env_fields = frozenset(settings.model_fields_set)


def default_model_dir() -> str:
    return str(repo_root() / "models")


def default_dataset_dir() -> str:
    return str(repo_root() / "data" / "datasets")


def default_cache_dir() -> str:
    return str(repo_root() / ".hf-cache")


def source_is_pinned() -> bool:
    """环境变量已指定下载源时，UI 保存不生效。"""
    return bool(env_endpoint()) or "endpoint" in _env_fields or "source" in _env_fields


def resolve_source() -> ResolvedSource:
    """算出当前生效的下载源：环境变量 > 持久化/设置 > 官方源。"""
    override = env_endpoint()
    if override:
        return ResolvedSource(mode=SOURCE_ENV, url=override, locked=True)

    mode = normalize_source(settings.source)
    if mode == SOURCE_CUSTOM:
        try:
            url = validate_endpoint(settings.endpoint)
        except ValueError:
            # 自定义地址非法时退回官方源，而不是拿一个坏地址去请求
            return ResolvedSource(mode=SOURCE_OFFICIAL, url="")
        return ResolvedSource(mode=SOURCE_CUSTOM, url=url)
    return ResolvedSource(mode=mode, url=SOURCE_PRESETS[mode])


_persisted_applied = False


def apply_persisted(force: bool = False) -> list[str]:
    """启动时回填上次在 UI 里保存的设置。

    与模型服务同一套约束：只生效一次；环境变量优先；持久化值只替换**代码
    默认值**，不覆盖调用方显式设过的值。返回实际生效的字段名。
    """
    global _persisted_applied
    if _persisted_applied and not force:
        return []
    _persisted_applied = True

    store = state_store()
    box = SecretBox(Path(settings.state_file).with_suffix(".secrets.key"))
    for credential in (KEY_TOKEN, KEY_MODELSCOPE_TOKEN):
        raw = store.get(credential)
        if isinstance(raw, str) and raw.startswith(PREFIX):
            box.decrypt(raw)
    for credential in (KEY_TOKEN, KEY_MODELSCOPE_TOKEN):
        raw = store.get(credential)
        if isinstance(raw, str) and raw and not raw.startswith(PREFIX):
            store.set(credential, box.encrypt(raw))
    applied: list[str] = []
    for key, fallback in (
        (KEY_MODEL_DIR, default_model_dir()),
        (KEY_DATASET_DIR, default_dataset_dir()),
    ):
        if key in _env_fields or not _same_path(getattr(settings, key), fallback):
            continue
        target = store.get(key)
        if not isinstance(target, str) or not target.strip():
            continue
        resolved = os.path.abspath(target)
        if os.path.isdir(resolved):
            setattr(settings, key, resolved)
            applied.append(key)

    applied.extend(_restore_source(store))
    if "token" not in _env_fields and isinstance(store.get(KEY_TOKEN), str):
        settings.token = box.decrypt(store.get(KEY_TOKEN) or "")
        applied.append(KEY_TOKEN)
    if "modelscope_token" not in _env_fields and isinstance(store.get(KEY_MODELSCOPE_TOKEN), str):
        settings.modelscope_token = box.decrypt(store.get(KEY_MODELSCOPE_TOKEN) or "")
        applied.append(KEY_MODELSCOPE_TOKEN)
    saved_fallback = store.get(KEY_MIRROR_FALLBACK)
    if KEY_MIRROR_FALLBACK not in _env_fields and isinstance(saved_fallback, bool):
        settings.mirror_fallback_enabled = saved_fallback
        applied.append(KEY_MIRROR_FALLBACK)
    return applied


def _restore_source(store: StateStore) -> list[str]:
    """回填下载源。环境变量已指定时整段跳过。

    先校验地址再提交模式：否则会留下 ``source=custom`` + 空地址的自相矛盾
    状态，UI 上表现为"选了自定义却没地址"，再次保存必然报错。
    """
    if source_is_pinned():
        return []

    saved_url = store.get(KEY_ENDPOINT)
    endpoint = ""
    if isinstance(saved_url, str) and saved_url.strip():
        try:
            endpoint = validate_endpoint(saved_url)
        except ValueError:
            endpoint = ""

    saved_mode = store.get(KEY_SOURCE)
    mode = normalize_source(saved_mode) if isinstance(saved_mode, str) else SOURCE_OFFICIAL
    if mode == SOURCE_CUSTOM and not endpoint:
        # 自定义模式但地址缺失或非法：整体放弃，保留当前设置
        return []

    applied: list[str] = []
    # 只在仍是代码默认值（官方源）时才回填模式，不覆盖调用方显式设过的值
    if settings.source == SOURCE_OFFICIAL and mode != SOURCE_OFFICIAL:
        settings.source = mode
        applied.append(KEY_SOURCE)
    if endpoint and not settings.endpoint:
        settings.endpoint = endpoint
        applied.append(KEY_ENDPOINT)
    return applied


def _same_path(left: str, right: str) -> bool:
    if not left and not right:
        return True
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def state_store() -> StateStore:
    return StateStore(settings.state_file)


def is_pinned(field: str) -> bool:
    """对应环境变量显式设置时，UI 保存不生效。"""
    return field in _env_fields


def persist(key: str, value: str | bool) -> None:
    """把一个设置项写入状态文件。"""
    if key in (KEY_TOKEN, KEY_MODELSCOPE_TOKEN) and isinstance(value, str):
        value = SecretBox(Path(settings.state_file).with_suffix(".secrets.key")).encrypt(value)
    state_store().set(key, value)


__all__ = [
    "DEFAULT_MIRROR",
    "KEY_DATASET_DIR",
    "KEY_ENDPOINT",
    "KEY_MODEL_DIR",
    "KEY_SOURCE",
    "KEY_TOKEN",
    "OFFICIAL_HOST",
    "SOURCE_CUSTOM",
    "SOURCE_ENV",
    "SOURCE_LABELS",
    "SOURCE_MIRROR",
    "SOURCE_OFFICIAL",
    "SOURCE_PRESETS",
    "ResolvedSource",
    "Settings",
    "apply_persisted",
    "default_cache_dir",
    "default_dataset_dir",
    "default_model_dir",
    "env_endpoint",
    "is_pinned",
    "normalize_source",
    "persist",
    "resolve_source",
    "settings",
    "source_is_pinned",
    "state_store",
    "validate_endpoint",
]
