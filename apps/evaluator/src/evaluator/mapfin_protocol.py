"""MapFinBen v1 兼容协议；通用指标保持原有行为。"""

from __future__ import annotations

from collections.abc import Sequence

from .datasets import Sample
from .scoring import Extracted, ScoringError, mcc

PROTOCOL = "mapfinben-v1"
LEGACY_PROTOCOL = "openeval-v1"
PROTOCOLS = (LEGACY_PROTOCOL, PROTOCOL)

# 官方结果键 -> 框架指标键。
METRIC_NAMES = {
    "acc": "mapfin_acc",
    "norm_acc": "norm_exact",
    "token_f1": "token_f1",
    "final_correct": "match_correct",
    "f1": "weighted_f1",
    "macro_f1": "macro_f1",
    "mcc": "mcc",
    "cosine_score": "cosine_sim",
}


def strict_acc(output: str, reference: str, _sample: Sample) -> float:
    """QA process_results 先 strip，再做大小写敏感的完全相等。"""
    return float(output.strip() == reference.strip())


def strict_choice(output: str, sample: Sample) -> Extracted:
    """只 lower，按原始选项顺序取第一个子串，不做 NFKC/casefold。"""
    choices = sample.metadata.get("choices")
    gold = sample.metadata.get("gold")
    if (
        not isinstance(choices, list)
        or not choices
        or not all(isinstance(choice, str) for choice in choices)
        or not isinstance(gold, int)
        or isinstance(gold, bool)
        or not 0 <= gold < len(choices)
    ):
        raise ScoringError(f"样本 {sample.idx} 需要有效的 choices 和 gold")
    predicted = output.strip().lower()
    label = next((choice.lower() for choice in choices if choice.lower() in predicted), "missing")
    return Extracted(label, label != "missing", choices[gold].lower())


def choice_acc(output: str, _reference: str, sample: Sample) -> float:
    """分类 ACC 与官方 gold 索引一致。"""
    extracted = strict_choice(output, sample)
    return float(extracted.label == extracted.gold_label)


def strict_mcc(pairs: Sequence[tuple[str, str]]) -> float:
    """参考实现把所有未出现在 gold 集合中的预测合并为同一个 -1 类。"""
    golds = {gold for _, gold in pairs}
    mapped = {gold: str(index) for index, gold in enumerate(sorted(golds))}
    return mcc([(mapped.get(pred, "-1"), mapped[gold]) for pred, gold in pairs])


def protocol_metrics(profile: str) -> tuple[str, ...]:
    """返回完整官方指标组；兼容任务不允许遗漏任务得分所需指标。"""
    if profile in {"mapfin_AS", "mapfin_SA", "mapfin_TC"}:
        return ("mapfin_choice_match", "weighted_f1", "macro_f1", "mcc")
    if profile == "mapfin_QA":
        return ("mapfin_acc", "norm_exact", "token_f1", "match_correct")
    if profile == "mapfin_TS":
        return ("cosine_sim",)
    raise ScoringError(f"{PROTOCOL} 不支持任务预设 {profile!r}")


def task_score_metrics(profile: str) -> tuple[str, ...]:
    """QA 仅取 MatchCorrect；其余取完整指标均值。"""
    return ("match_correct",) if profile == "mapfin_QA" else protocol_metrics(profile)


def embedding_metric(_output: str, _reference: str, _sample: Sample) -> float:
    """该指标由 runner 异步计算，阻止误当成本地同步指标。"""
    raise ScoringError("cosine_sim 需要配置嵌入服务并通过任务执行器运行")
