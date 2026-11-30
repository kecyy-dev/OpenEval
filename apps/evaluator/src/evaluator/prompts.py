"""Prompt 模板。

任务创建时会把模板字符串冻结进 ``task.prompt_template``，因此这里只负责两件事：
把模板渲染成 messages，以及**在渲染前校验占位符** —— 让用户在建任务时就得到
422 而不是跑到一半才炸。

只有 ``{question}`` 一个占位符。少开放占位符是有意的：数据集里的参考答案一旦
能进prompt，评测就变成了自问自答。
"""

from __future__ import annotations

import logging
import string
from typing import Any

from .datasets import Sample

logger = logging.getLogger("evaluator.prompts")

#: 模板里允许的占位符。
ALLOWED_FIELDS: frozenset[str] = frozenset({"question"})

#: 内置模板。``cot`` 要求模型末行输出「答案：X」，``number_match`` 才好抽取。
BUILTIN_TEMPLATES: dict[str, str] = {
    "plain": "{question}",
    "qa": "问题：{question}\n\n请直接给出最终答案，不要解释推理过程。",
    "cot": "问题：{question}\n\n请一步步推理，最后一行用「答案：X」给出结论。",
}

#: 空模板等价于 plain，避免出现"没填模板"的隐式行为差异。
DEFAULT_TEMPLATE = BUILTIN_TEMPLATES["plain"]

_USER_ROLE = "user"


class PromptTemplateError(ValueError):
    """模板非法。"""


def placeholders(template: str) -> set[str]:
    """提取模板里用到的全部占位符名。

    取字段名的**原文**而不是根字段，故 ``{question.upper}`` 会得到
    ``"question.upper"`` 并被 :func:`validate_template` 拒掉 —— 模板契约只
    暴露 ``{question}`` 一个值，不把 ``Sample`` 的内部结构泄漏给模板作者。
    转换说明符（``{question!r}``）是独立语法，不影响字段名。
    """
    found: set[str] = set()
    for _literal, field_name, _spec, _conv in string.Formatter().parse(template):
        if field_name is None:
            continue
        name = field_name.strip()
        if name:
            found.add(name)
    return found


def validate_template(template: str) -> str:
    """校验模板并返回归一化后的模板（空串补成 plain）。

    在 ``POST /tasks`` 阶段调用，把格式错误挡在落库之前。
    """
    normalized = template.strip() or DEFAULT_TEMPLATE
    try:
        used = placeholders(normalized)
    except ValueError as exc:
        raise PromptTemplateError(f"模板格式非法：{exc}") from None

    unknown = used - ALLOWED_FIELDS
    if unknown:
        raise PromptTemplateError(
            f"模板含未知占位符 {sorted(unknown)}，只允许 {sorted(ALLOWED_FIELDS)}"
        )
    return normalized


def validate_template_is_complete(template: str) -> str:
    """要求模板真的用上了 ``{question}``。

    不带占位符的模板会让所有样本收到完全相同的 prompt，评测结果没有意义，
    所以这里直接拒绝，而不是放行一个"看起来能跑"的配置。
    """
    normalized = validate_template(template)
    if not placeholders(normalized):
        raise PromptTemplateError(
            f"模板必须包含 {sorted(ALLOWED_FIELDS)} 占位符，否则所有样本的 prompt 完全相同"
        )
    return normalized


def render(template: str, sample: Sample) -> list[dict[str, str]]:
    """把模板渲染成单条 user 消息。"""
    normalized = validate_template_is_complete(template)
    content = normalized.format_map({field: sample.question for field in ALLOWED_FIELDS})
    return [{"role": _USER_ROLE, "content": content}]


def builtin_catalog() -> list[dict[str, Any]]:
    """内置模板清单，供 WebUI 下拉框展示。"""
    return [{"id": name, "template": body} for name, body in BUILTIN_TEMPLATES.items()]


__all__ = [
    "ALLOWED_FIELDS",
    "BUILTIN_TEMPLATES",
    "DEFAULT_TEMPLATE",
    "PromptTemplateError",
    "builtin_catalog",
    "placeholders",
    "render",
    "validate_template",
    "validate_template_is_complete",
]
