"""保留原始回复，只对最终答案评分；统计模型实际生成成本。"""
from __future__ import annotations

import re
from typing import Any


def split_reasoning(text: str) -> tuple[str, str]:
    thoughts: list[str] = []

    def remove(match: re.Match[str]) -> str:
        thoughts.append(match.group(2).strip())
        return ""

    answer = re.sub(r"<(think|analysis|reasoning)\b[^>]*>(.*?)</\1\s*>", remove,
                    text, flags=re.DOTALL | re.IGNORECASE)
    unfinished = re.search(r"<(?:think|analysis|reasoning)\b[^>]*>(.*)$", answer,
                           flags=re.DOTALL | re.IGNORECASE)
    if unfinished:
        thoughts.append(unfinished.group(1).strip())
        answer = answer[:unfinished.start()]
    # 部分聊天模板已在输入中打开 think，输出只含闭合标签。
    closing = re.search(r"</(?:think|analysis|reasoning)\s*>", answer, re.IGNORECASE)
    if closing:
        thoughts.append(answer[:closing.start()].strip())
        answer = answer[closing.end():]
    return answer.strip(), "\n\n".join(thoughts)


def performance_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"measured_samples": len(records)}
    for key in ("completion_tokens", "prompt_tokens", "total_tokens", "output_characters",
                "answer_characters", "reasoning_characters", "generation_seconds"):
        values = sorted(row[key] for row in records if isinstance(row.get(key), (int, float)))
        result[key] = {"n": len(values), "total": sum(values),
                       "mean": sum(values) / len(values) if values else None}
        if key == "generation_seconds" and values:
            result[key].update(p50=values[(len(values)-1)//2],
                               p95=values[min(len(values)-1, int(len(values)*0.95))])
    timed = [row for row in records if row.get("generation_seconds", 0) > 0
             and isinstance(row.get("completion_tokens"), (int, float))]
    result["tokens_per_second"] = (sum(row["completion_tokens"] for row in timed)
                                    / sum(row["generation_seconds"] for row in timed)
                                    if timed else None)
    return result
