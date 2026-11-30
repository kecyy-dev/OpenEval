"""用户显式提供的逐样本 Python 指标：独立进程、有时限、冻结源码。"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .metrics import MetricError


def validate_scripts(scripts: Any) -> dict[str, str]:
    """仅检查语法与入口，不在保存任务时执行用户代码。"""
    if not isinstance(scripts, dict) or len(scripts) > 8:
        raise MetricError("自定义 Python 指标须为至多 8 个名称与源码的映射")
    from .metrics import METRICS

    for name, code in scripts.items():
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name)
            or name in METRICS
        ):
            raise MetricError("自定义指标名称须为英文标识符，且不能覆盖内置指标")
        if not isinstance(code, str) or not code.strip() or len(code.encode()) > 32000:
            raise MetricError("每个 Python 指标的源码须为 1～32000 字节")
        try:
            tree = ast.parse(code)
            compile(tree, "<user-metric>", "exec")
        except (SyntaxError, ValueError) as exc:
            raise MetricError(f"指标 {name} 语法错误：{exc}") from exc
        if not any(
            isinstance(node, ast.FunctionDef) and node.name == "score" and len(node.args.args) == 3
            for node in tree.body
        ):
            raise MetricError(f"指标 {name} 需要 score(prediction, reference, sample) 函数")
        script_metadata(code)
    return dict(scripts)


def script_metadata(code: str) -> dict[str, Any]:
    """从脚本常量读取求值范围及嵌入需求，不执行代码。"""
    result: dict[str, Any] = {"scope": "sample", "requires_embeddings": False,
                              "min_score": 0.0, "max_score": 1.0}
    names = {"SCOPE": "scope", "REQUIRES_EMBEDDINGS": "requires_embeddings",
             "MIN_SCORE": "min_score", "MAX_SCORE": "max_score", "CONFIG_SCHEMA": "config_schema"}
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    try:
                        result[names[target.id]] = ast.literal_eval(node.value)
                    except (ValueError, TypeError) as exc:
                        raise MetricError("脚本元信息须为常量") from exc
    if result["scope"] not in {"sample", "corpus"}:
        raise MetricError("SCOPE 须为 sample 或 corpus")
    if type(result["requires_embeddings"]) is not bool:
        raise MetricError("REQUIRES_EMBEDDINGS 须为布尔值")
    if result["requires_embeddings"] and result["scope"] != "sample":
        raise MetricError("嵌入指标须逐样本计算")
    lower, upper = result["min_score"], result["max_score"]
    if (type(lower) not in {int, float} or type(upper) not in {int, float}
            or not math.isfinite(lower) or not math.isfinite(upper)
            or not -1 <= lower <= upper <= 1):
        raise MetricError("指标分数范围须在 -1～1 内")
    schema = result.setdefault("config_schema", {})
    validate_metric_config(schema, {}, require_values=False)
    return result


def validate_metric_config(
    schema: Any, values: Any, *, require_values: bool = True
) -> dict[str, Any]:
    """校验脚本声明的特殊配置，不执行脚本、不传递访问密钥。"""
    if not isinstance(schema, dict) or len(schema) > 20 or not isinstance(values, dict):
        raise MetricError("CONFIG_SCHEMA 须为至多 20 个配置项的对象")
    if set(values) - set(schema):
        raise MetricError("指标含未声明的特殊配置")
    output = {}
    for name, field in schema.items():
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name)
            or not isinstance(field, dict)
            or set(field)
            - {"type", "label", "description", "required", "default", "min", "max", "options"}
        ):
            raise MetricError("指标配置项声明无效")
        kind = field.get("type", "string")
        if kind not in {"string", "number", "integer", "boolean", "select"}:
            raise MetricError("指标配置类型须为 string、number、integer、boolean 或 select")
        if "required" in field and type(field["required"]) is not bool:
            raise MetricError("指标配置 required 须为布尔值")
        for key in ("label", "description"):
            if key in field and not isinstance(field[key], str):
                raise MetricError("指标配置名称和说明须为文本")
        for key in ("min", "max"):
            if key in field and (
                type(field[key]) not in (int, float) or not math.isfinite(field[key])
            ):
                raise MetricError("指标配置边界须为有限数值")
        if field.get("min", -math.inf) > field.get("max", math.inf):
            raise MetricError("指标配置最小值不能大于最大值")
        if kind == "select" and (not isinstance(field.get("options"), list)
                                  or not field["options"] or len(field["options"]) > 100
                                  or not all(isinstance(v, str) for v in field["options"])):
            raise MetricError("select 配置须提供文本选项列表")
        value = values.get(name, field.get("default"))
        if value is None:
            if require_values and field.get("required"):
                raise MetricError(f"请填写指标配置 {field.get('label', name)}")
            continue
        valid = ((kind in {"string", "select"} and isinstance(value, str) and len(value) <= 32000)
                 or (kind == "boolean" and type(value) is bool)
                 or (kind == "integer" and type(value) is int)
                 or (kind == "number" and type(value) in (int, float)))
        if not valid:
            raise MetricError(f"指标配置 {name} 类型不正确")
        if kind in {"number", "integer"} and (not math.isfinite(value)
                or not field.get("min", -math.inf) <= value <= field.get("max", math.inf)):
            raise MetricError(f"指标配置 {name} 超出范围")
        if kind == "select" and value not in field["options"]:
            raise MetricError(f"指标配置 {name} 不在选项中")
        output[name] = value
    return output


def run_script(code: str, prediction: Any, reference: Any, sample: Any) -> float:
    """执行可信用户脚本；这不是阻止文件/网络访问的安全沙箱。"""
    metadata = script_metadata(code)
    from .metric_script_catalog import canonical_callable
    canonical = canonical_callable(code)
    if canonical is not None:
        value = canonical(prediction, reference, asdict(sample) if not isinstance(sample, dict)
                          else sample)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not metadata["min_score"] <= value <= metadata["max_score"]):
            raise MetricError("指标返回值超出声明范围")
        return float(value)
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH"}
    }
    env["PYTHONIOENCODING"] = "utf-8"
    payload = {
        "code": code,
        "prediction": prediction,
        "reference": reference,
        "sample": asdict(sample) if not isinstance(sample, dict) else sample,
    }
    try:
        result = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).with_name("script_worker.py"))],
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=3,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        data = json.loads(result.stdout)
        if result.returncode or data.get("error"):
            raise MetricError(f"Python 指标执行失败：{data.get('error', '子进程异常')}")
        value = data.get("score")
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise MetricError("Python 指标必须返回数值")
        if (not math.isfinite(value)
                or not metadata["min_score"] <= value <= metadata["max_score"]):
            raise MetricError("Python 指标须返回脚本声明范围内的有限数值")
        return float(value)
    except subprocess.TimeoutExpired as exc:
        raise MetricError("Python 指标执行超过 3 秒，已停止子进程") from exc
    except (json.JSONDecodeError, OSError) as exc:
        raise MetricError("Python 指标子进程未返回有效结果") from exc


def script_versions(scripts: dict[str, str]) -> dict[str, str]:
    return {name: hashlib.sha256(code.encode()).hexdigest() for name, code in scripts.items()}


def validate_definitions(definitions: Any) -> dict[str, dict[str, str]]:
    """校验指标目录的冻结实现；允许显式编辑同名计算函数。"""
    from .metrics import METRICS

    if not isinstance(definitions, dict) or len(definitions) > 50:
        raise MetricError("指标实现须为至多 50 个名称与配置的映射")
    result = {}
    python_count = 0
    for name, definition in definitions.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name):
            raise MetricError("指标标识须为英文字母、数字、下划线")
        if not isinstance(definition, dict) or set(definition) not in ({"code"}, {"function"}):
            raise MetricError("指标实现须且仅须提供 code 或 function")
        if "function" in definition:
            function = definition["function"]
            if not isinstance(function, str) or function not in METRICS:
                raise MetricError("未知指标计算函数")
            result[name] = {"function": function}
        else:
            code = definition["code"]
            # 复用脚本语法和大小检查，显式实现通过目录的标识进行绑定。
            validate_scripts({"catalog_metric": code})
            result[name] = {"code": code}
            python_count += 1
    if python_count > 50:
        raise MetricError("单次评测至多使用 50 个 Python 指标")
    return result
