"""按级别切分服务日志，供各服务的 ``/logs`` 端点复用。"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

from common.registry import LOG_BACKUP_COUNT, LOG_DATE_FORMAT, LOG_FORMAT, LOG_MAX_BYTES

LOG_LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

_LOG_LINE_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| )?(" + "|".join(LOG_LEVELS) + r")"
)


def configure_file_logging(
    logger_name: str,
    log_file: Path | str,
    level: str = "INFO",
) -> logging.Logger:
    """给指定 logger 挂上轮转文件处理器与标准流处理器。

    文件处理器始终收 DEBUG 全量日志，标准流按 ``level`` 过滤；重复调用不会
    叠加处理器，因此多次 ``create_app()`` 是安全的。
    """
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    file_handler = RotatingFileHandler(
        str(path),
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(getattr(logging, level.upper(), logging.INFO))

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
    return logger


def normalize_level(level: str | None) -> str:
    """把用户输入的级别规范为大写名称，非法值返回空串（表示不过滤）。"""
    value = (level or "").strip().upper()
    return value if value in LOG_LEVELS else ""


def filter_by_level(lines: list[str], level: str | None) -> list[str]:
    """保留指定级别的日志记录及其续行（traceback 等）。

    级别名出现在行首的记录开启一个新的分组，随后的续行归属该记录；
    遇到下一个记录时重新判定是否保留。
    """
    wanted = normalize_level(level)
    if not wanted:
        return list(lines)

    kept: list[str] = []
    keep = False
    for line in lines:
        match = _LOG_LINE_RE.match(line)
        if match:
            keep = match.group(1) == wanted
        if keep:
            kept.append(line)
    return kept


@dataclass(frozen=True)
class LogSlice:
    """一次日志切片的结果。"""

    lines: list[str]
    total: int
    scanned: int

    @property
    def truncated(self) -> bool:
        return self.total > len(self.lines)


def read_log_tail(
    path: Path | str,
    tail: int,
    level: str | None = None,
    *,
    window_multiplier: int = 4,
) -> LogSlice:
    """读取日志文件末尾 ``tail`` 行，并按 ``level`` 过滤。

    只扫描文件末尾 ``tail * window_multiplier`` 行，避免每次请求都遍历整个
    日志文件；因此 ``total`` 表示"扫描窗口内命中过滤的行数"，当它大于
    ``len(lines)`` 时说明响应被截断，调用方应把 ``truncated`` 透传给前端。
    """
    file_path = Path(path)
    if not file_path.is_file():
        return LogSlice(lines=[], total=0, scanned=0)

    window = max(tail, tail * window_multiplier)
    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        scanned = [line.rstrip("\n") for line in handle.readlines()[-window:]]

    matched = filter_by_level(scanned, level)
    return LogSlice(lines=matched[-tail:], total=len(matched), scanned=len(scanned))
