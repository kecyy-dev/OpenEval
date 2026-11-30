"""源数据读取：把文件读成原始记录列表。

只做「读进来」，不做任何字段语义判断 —— 那是 :mod:`~.mapping` 与
:mod:`~.choices` 的事。分清这两件事才能让新增源格式只改本模块。

支持三种容器：

- ``.jsonl`` / ``.ndjson`` —— 每行一个 JSON 对象
- ``.json`` 顶层数组
- ``.json`` 顶层对象 —— 依次尝试 ``data``、``train`` / ``valid`` /
  ``validation`` / ``test`` 键，取第一个列表值（MapFinBen 的
  ``LocalJsonTask.download`` 就是这个约定）
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..datasets import DatasetError

#: 顶层对象里可能承载样本数组的键，按尝试顺序排列。
SPLIT_KEYS: tuple[str, ...] = ("data", "train", "valid", "validation", "test")

#: 逐行读取时认可的扩展名。
LINE_SUFFIXES: frozenset[str] = frozenset({".jsonl", ".ndjson"})

#: 整体解析 JSON 时认可的扩展名。
DOCUMENT_SUFFIXES: frozenset[str] = frozenset({".json"})

#: 源文件体积上限。解析整个 JSON 会带来数倍于文件大小的内存占用，
#: 因此这个上限刻意比 :data:`evaluator.datasets.MAX_DATASET_BYTES` 宽松得多，
#: 但仍要挡住"误传了一个 2 GB 的模型权重"这类事故。
MAX_SOURCE_BYTES = 512 * 1024 * 1024


class SourceError(DatasetError):
    """源文件读不了，或内容形状不是预期的那几种。"""


@dataclass(frozen=True)
class SourceRecord:
    """一条原始记录。``index`` 是它在源文件里的序号，用于错误定位。"""

    index: int
    data: dict[str, Any]


@dataclass(frozen=True)
class SourceFile:
    """一个源文件的读取结果。"""

    path: Path
    records: list[SourceRecord]
    #: 因 ``limit`` 被截断时为 True。截断后的数据**不可**用于正式评测。
    truncated: bool

    def __len__(self) -> int:
        return len(self.records)


def _as_records(payload: Any, path: Path) -> list[Any]:
    """把解析出的 JSON 收敛成「记录数组」，不接受其他形状。"""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in SPLIT_KEYS:
            value = payload.get(key)
            if isinstance(value, list):
                return value
        raise SourceError(
            f"{path.name} 顶层是对象，但 {', '.join(SPLIT_KEYS)} 里都没有样本数组。"
            f"实际键：{sorted(payload)[:10]}"
        )
    raise SourceError(
        f"{path.name} 顶层是 {type(payload).__name__}，"
        f"期望数组或含样本数组的对象（{', '.join(SPLIT_KEYS)}）"
    )


def _check_objects(rows: list[Any], path: Path) -> list[SourceRecord]:
    """逐条确认是对象。数组元素里混进字符串/数字是很常见的手滑。"""
    records: list[SourceRecord] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise SourceError(
                f"{path.name} 第 {index + 1} 条不是 JSON 对象，"
                f"实际是 {type(row).__name__}"
            )
        records.append(SourceRecord(index=index, data=row))
    return records


def _read_lines(path: Path) -> list[Any]:
    rows: list[Any] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SourceError(f"{path.name} 第 {line_no} 行：非法 JSON（{exc.msg}）") from None
    return rows


def _read_document(path: Path) -> list[Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise SourceError(f"{path.name} 不是合法 JSON（{exc.msg}）") from None
    return _as_records(payload, path)


def read_source(path: str | Path, *, limit: int = 0) -> SourceFile:
    """读取源文件。

    ``limit`` 大于 0 时只保留前 N 条并把 ``truncated`` 置 True —— 用于在几十 MB
    的数据集上先试跑一遍，而不是默认就全量读。
    """
    target = Path(path)
    if not target.is_file():
        raise SourceError(f"源文件不存在：{target}")
    size = target.stat().st_size
    if size > MAX_SOURCE_BYTES:
        mib = size / 1024 / 1024
        raise SourceError(
            f"源文件 {target.name} 有 {mib:.1f} MB，超过 "
            f"{MAX_SOURCE_BYTES // 1024 // 1024} MB 上限。"
            "请先自行拆分或转换为 jsonl 后再规范化。"
        )

    suffix = target.suffix.lower()
    if suffix in LINE_SUFFIXES:
        rows = _read_lines(target)
    elif suffix in DOCUMENT_SUFFIXES:
        rows = _read_document(target)
    else:
        raise SourceError(
            f"不支持的源文件类型 {suffix or '（无扩展名）'}，"
            f"可用：{', '.join(sorted(LINE_SUFFIXES | DOCUMENT_SUFFIXES))}"
        )

    records = _check_objects(rows, target)
    truncated = False
    if limit > 0 and len(records) > limit:
        records = records[:limit]
        truncated = True
    return SourceFile(path=target, records=records, truncated=truncated)


__all__ = [
    "DOCUMENT_SUFFIXES",
    "LINE_SUFFIXES",
    "MAX_SOURCE_BYTES",
    "SPLIT_KEYS",
    "SourceError",
    "SourceFile",
    "SourceRecord",
    "read_source",
]
