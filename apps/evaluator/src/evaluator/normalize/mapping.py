"""通用「源字段 → 目标字段」映射器。

规范化不写死任何一种源格式：字段名写成**候选键序列**，按顺序取第一个命中且非
``None`` 的值。因此接一个新数据集通常只是换一组候选键，不必改代码。

候选键支持两种取值语法，用来表达嵌套结构：

- ``a.b.c`` —— 逐层取字典键
- ``turns[human].value`` —— 在数组里找第一条 ``role`` 字段等于 ``human`` 的
  元素，再取它的 ``value``

第二种是为 ShareGPT 格式准备的（MapFinBen/CroFinBen 的 train 集就是
``conversations: [{"from": "human", ...}, {"from": "agent", ...}]``）。

:func:`default_mapping` 返回的候选键与运行时解析契约
（:data:`evaluator.datasets.INPUT_KEYS` / ``REFERENCE_KEYS``）严格对齐 ——
这保证「规范化输出一定能被 ``load_dataset`` 读回来」，而不是靠人工核对。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..datasets import INPUT_KEYS, REFERENCE_KEYS, DatasetError

#: 数组扫描语法，如 ``turns[user].content``。
_SCAN_RE = re.compile(r"^([^\[\]]+)\[([^\[\]]+)\](.*)$")

#: 取值失败时的哨兵。不能用 ``None``：``None`` 是一个合法的字段值
#: （``"answer": null``），而 ``_pick`` 的语义是「存在且非 None 才算命中」。
MISSING: Any = object()


class MappingError(DatasetError):
    """字段映射失败，通常意味着选错了预设或源数据集形态不符。"""


def dig(record: dict[str, Any], path: str) -> Any:
    """按候选键取值，取不到返回 :data:`MISSING`。

    只处理一层数组扫描，够用且不会为了通用性引入一套查询语言。
    """
    match = _SCAN_RE.match(path)
    if match is not None:
        container_key, wanted, rest = match.groups()
        container = record.get(container_key, MISSING)
        if not isinstance(container, list):
            return MISSING
        for item in container:
            if not isinstance(item, dict) or item.get("from") != wanted:
                continue
            if not rest:
                return item
            return _walk(item, rest)
        return MISSING
    return _walk(record, path)


def _walk(container: Any, path: str) -> Any:
    """逐段点号取键。"""
    value = container
    for step in path.split("."):
        if not step:
            continue
        if not isinstance(value, dict):
            return MISSING
        value = value.get(step, MISSING)
        if value is MISSING:
            return MISSING
    return value


@dataclass(frozen=True)
class FieldMapping:
    """源字段到目标字段的候选键序列。

    每个字段独立按序尝试；``query`` 与 ``answer`` 必填，其余可选。
    """

    query: tuple[str, ...] = INPUT_KEYS
    answer: tuple[str, ...] = REFERENCE_KEYS
    text: tuple[str, ...] = ("text",)
    id: tuple[str, ...] = ("id",)
    #: 命中后从 ``extra`` 里剔除的字段名。ShareGPT 的 ``conversations`` 必须
    #: 剔掉 —— 它是 ``query`` 的超集，留着会让输出文件凭空翻倍。
    drop: tuple[str, ...] = ()

    def describe(self) -> dict[str, list[str]]:
        """给 ``GET /dataset-profiles`` 用的可序列化描述。"""
        return {
            "id": list(self.id),
            "query": list(self.query),
            "answer": list(self.answer),
            "text": list(self.text),
            "drop": list(self.drop),
        }


def default_mapping() -> FieldMapping:
    """与运行时解析契约对齐的默认映射。

    候选键与 :data:`evaluator.datasets.INPUT_KEYS` / ``REFERENCE_KEYS`` 逐项相同，
    只把 ShareGPT 的 ``conversations`` 插在 ``text`` **之前**。顺序在这里很要紧：
    MapFinBen 的 train 集同时有 ``text``（裸金融文本）和 ``conversations``
    （含完整指令），``text`` 排在前面就会把指令丢掉、把裸文本当问题送进模型 ——
    而且不报任何错，只是分数变得毫无意义。
    """
    return FieldMapping(
        id=("id",),
        query=("query", "question", "prompt", "input", "conversations[human].value", "text"),
        answer=(*REFERENCE_KEYS, "conversations[agent].value"),
        text=("text",),
        drop=("conversations",),
    )


@dataclass(frozen=True)
class MappedRecord:
    """映射后的中间产物。还不是最终输出 —— 还缺 ``choices`` / ``gold``。"""

    index: int
    id: str
    query: str
    answer: str
    text: str
    extra: dict[str, Any] = field(default_factory=dict)


def _pick(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = dig(record, key)
        if value is not MISSING and value is not None:
            return value
    return MISSING


def _as_text(value: Any) -> str | None:
    """转字符串。数字与布尔允许；容器类型返回 ``None``（视为未命中）。"""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return str(value)
    return None


def _root(path: str) -> str:
    """取候选键路径的最外层键名。"""
    match = _SCAN_RE.match(path)
    return match.group(1) if match else path


def apply_mapping(
    record: dict[str, Any],
    mapping: FieldMapping,
    *,
    index: int,
    id_prefix: str,
    location: str,
) -> MappedRecord:
    """映射一条记录。

    字段缺失一律抛 :class:`MappingError` —— 那通常意味着预设选错了，
    静默跳过只会得到一个空数据集。容器型字段（列表/对象）无法降级成文本，
    也走同一条路径。
    """
    query = _as_text(_pick(record, mapping.query))
    if query is None:
        raise MappingError(
            f"{location} 第 {index + 1} 条缺少输入字段。"
            f"已尝试 {list(mapping.query)}，实际字段：{sorted(record)}"
        )
    answer = _as_text(_pick(record, mapping.answer))
    if answer is None:
        raise MappingError(
            f"{location} 第 {index + 1} 条缺少参考答案字段。"
            f"已尝试 {list(mapping.answer)}，实际字段：{sorted(record)}"
        )

    raw_id = _as_text(_pick(record, mapping.id))
    record_id = raw_id.strip() if raw_id and raw_id.strip() else f"{id_prefix}-{index}"
    text = _as_text(_pick(record, mapping.text)) or ""

    # extra 里不能留下已被消费的字段：候选键写的是 ``a.b`` 或 ``turns[x].v``
    # 这种嵌套路径，真正的顶层键是路径的第一段，不剔掉就会把整个外层容器
    # （往往是 query 的超集）原样带进输出，凭空撑大文件。
    consumed = {*mapping.drop, *(_root(key) for key in mapping.id)}
    consumed.update(_root(key) for key in mapping.query)
    consumed.update(_root(key) for key in mapping.answer)
    consumed.update(_root(key) for key in mapping.text)

    extra: dict[str, Any] = {}
    for key, value in record.items():
        if key in consumed or value is None:
            continue
        extra[key] = value

    return MappedRecord(
        index=index,
        id=record_id,
        query=query,
        answer=answer,
        text=text,
        extra=extra,
    )


__all__ = [
    "MISSING",
    "FieldMapping",
    "MappedRecord",
    "MappingError",
    "apply_mapping",
    "default_mapping",
    "dig",
]
