"""冻结评测范围、生成选项与数据身份；不改变原始数据。"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from typing import Any

from .metrics import MetricError


def sample_selection(raw: Any, total: int) -> tuple[dict[str, Any], int]:
    raw = raw or {"mode": "all"}
    if not isinstance(raw, dict) or set(raw) - {"mode", "value"}:
        raise MetricError("评测范围配置无效")
    mode = raw.get("mode", "all")
    value = raw.get("value")
    if mode == "all":
        return {"mode": "all"}, total
    if mode == "count":
        if type(value) is not int or value < 1:
            raise MetricError("评测条数须为正整数")
        return {"mode": mode, "value": value}, min(total, value)
    if mode == "percent":
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 100:
            raise MetricError("评测比例须大于 0 且不超过 100%")
        return {"mode": mode, "value": value}, min(total, math.ceil(total * value / 100))
    raise MetricError("未知评测范围")


def dataset_fingerprint(samples: Any) -> str:
    payload = json.dumps([asdict(sample) for sample in samples], sort_keys=True,
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def generation_config(raw: Any, api_mode: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) - {
        "top_k",
        "reasoning_effort",
        "thinking",
        "system_prompt",
    }:
        raise MetricError("不支持的模型生成选项")
    result = dict(raw)
    top_k = result.get("top_k")
    if top_k is not None:
        if type(top_k) is not int or top_k < 0:
            raise MetricError("Top K 须为非负整数，0 表示不限制")
        if api_mode != "openeval":
            raise MetricError("当前外部接口未声明支持 Top K，请使用本地模型或移除此配置")
    effort = result.get("reasoning_effort")
    if effort is not None:
        if effort not in {"none", "minimal", "low", "medium", "high", "xhigh"}:
            raise MetricError("思考强度无效")
        if api_mode == "openeval":
            raise MetricError("本地模型不支持独立的思考强度参数")
    if "thinking" in result and type(result["thinking"]) is not bool:
        raise MetricError("思考开关须为布尔值")
    if "system_prompt" in result and (not isinstance(result["system_prompt"], str)
                                      or len(result["system_prompt"]) > 32000):
        raise MetricError("系统提示词须为不超过 32000 字的文本")
    return {key: value for key, value in result.items() if value is not None}


def input_checkpoint(task: Any, sample: Any, messages: Any) -> tuple[dict[str, Any], str]:
    snapshot = {"sample": asdict(sample), "messages": messages, "model_id": task.model_id,
                "generation": {"temperature": task.temperature, "top_p": task.top_p,
                    "max_tokens": task.max_tokens, "enable_thinking": task.enable_thinking,
                    **task.runtime_config.get("generation_config", {})}}
    return snapshot, checkpoint_hash(snapshot)


def checkpoint_hash(snapshot: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()
