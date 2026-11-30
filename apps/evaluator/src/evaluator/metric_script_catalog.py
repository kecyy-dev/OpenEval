"""把现有纯 Python 指标导出为可独立运行、可编辑的脚本。"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from functools import lru_cache
from typing import Any

HEADER = """from __future__ import annotations
import json
import math
import re
import unicodedata
from collections import Counter
from types import SimpleNamespace

class Extracted:
    def __init__(self, label, matched, gold_label=None):
        self.label, self.matched, self.gold_label = label, matched, gold_label

"""


class _Names(ast.NodeVisitor):
    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.names.add(node.id)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for item in [*node.decorator_list, *node.args.defaults, *node.body]:
            self.visit(item)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value:
            self.visit(node.value)


def _source(fn: Any, collected: dict[str, str]) -> None:
    if fn.__name__ in collected:
        return
    source = ast.unparse(ast.parse(textwrap.dedent(inspect.getsource(fn))))
    collected[fn.__name__] = source
    names = _Names()
    names.visit(ast.parse(source))
    for name in sorted(names.names):
        value = fn.__globals__.get(name)
        if name == "Extracted":
            continue  # 上方提供只含评分需要属性的简单对象。
        if inspect.isfunction(value) and value.__module__.startswith("evaluator."):
            _source(value, collected)
        elif inspect.isclass(value) and value.__module__ == "evaluator.scoring":
            collected.setdefault(name, textwrap.dedent(inspect.getsource(value)).strip())
        elif isinstance(value, re.Pattern):
            collected[name] = f"{name} = re.compile({value.pattern!r}, {value.flags})"
        elif isinstance(value, (str, int, float)):
            collected[name] = f"{name} = {value!r}"


def script_catalog() -> dict[str, dict[str, Any]]:
    from .metrics import METRICS
    identity = tuple((name, id(metric.fn), metric.scope.value, metric.execution)
                     for name, metric in METRICS.items())
    return _script_catalog(identity)


@lru_cache(maxsize=8)
def _script_catalog(identity: tuple[Any, ...]) -> dict[str, dict[str, Any]]:
    """默认脚本含实际计算源码，无应用导入，也无计算函数引用配置。"""
    from .mapfin_protocol import strict_mcc
    from .metrics import METRICS

    catalog = {}
    for name, metric in METRICS.items():
        scope = metric.scope.value
        embedding = metric.execution == "embedding"
        lower = -1.0 if name in {"mcc", "cosine_sim"} else 0.0
        declaration = (
            f'SCOPE = "{scope}"\nREQUIRES_EMBEDDINGS = {embedding}\n'
            f"MIN_SCORE = {lower}\nMAX_SCORE = 1.0\n\n"
        )
        parts: dict[str, str] = {}
        if embedding:
            body = """def score(prediction, reference, sample):
    if not reference[:4000].strip() or not prediction[:4000].strip():
        return 0.0
    left, right = sample["embedding_vectors"]
    if not left or len(left) != len(right):
        raise ValueError("嵌入向量为空或维度不一致")
    denominator = math.sqrt(sum(x*x for x in left)) * math.sqrt(sum(x*x for x in right))
    if not denominator or not math.isfinite(denominator):
        raise ValueError("嵌入向量范数无效")
    return max(-1.0, min(1.0, sum(x*y for x,y in zip(left,right)) / denominator))
"""
        else:
            _source(metric.fn, parts)
            if name == "mcc":
                _source(strict_mcc, parts)
            if scope == "corpus":
                expression = (
                    "strict_mcc(pairs) if sample.get('scoring_protocol') == "
                    "'mapfinben-v1' else mcc(pairs)"
                    if name == "mcc"
                    else f"{metric.fn.__name__}(pairs)"
                )
                body = (
                    "def score(prediction, reference, sample):\n"
                    "    pairs = list(zip(prediction, reference))\n"
                    f"    return {expression}\n"
                )
            else:
                body = (
                    "def score(prediction, reference, sample):\n"
                    "    sample = SimpleNamespace(**sample)\n"
                    f"    return {metric.fn.__name__}(prediction, reference, sample)\n"
                )
        code = HEADER + declaration + "\n\n".join(parts.values()) + "\n\n" + body
        catalog[name] = {
            **metric.to_json(),
            "code": code,
            "requires_embeddings": embedding,
            "min_score": lower,
            "max_score": 1.0,
        }
    return catalog


def original_definitions(definitions: dict[str, dict[str, str]]) -> bool:
    """只有未修改的同名默认脚本可继续标记原版评分协议。"""
    catalog = script_catalog()
    return all(
        name in catalog
        and (definition == {"function": name} or definition == {"code": catalog[name]["code"]})
        for name, definition in definitions.items()
    )


@lru_cache(maxsize=32)
def canonical_callable(code: str) -> Any:
    """未修改的已审阅默认源码直接编译；用户修改的脚本仍在隔离子进程执行。"""
    if not any(item["code"] == code for item in script_catalog().values()):
        return None
    namespace: dict[str, Any] = {}
    exec(compile(code, "<catalog-metric>", "exec"), namespace)
    return namespace["score"]
