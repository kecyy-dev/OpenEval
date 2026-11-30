"""指标注册表、分数聚合与报告汇总。

五层职责：

- **注册表**：``name -> callable``，按求值范围分两类。``scope=sample`` 的
  ``(prediction, reference, sample) -> float`` 逐样本算完取均值；``scope=corpus``
  的 ``[(pred_label, gold_label)] -> float`` 要等全部样本跑完（weighted-F1、
  MCC 需要完整混淆矩阵）。见 :mod:`evaluator.scoring`。
- **聚合**（``combine``）：把一个样本的多个指标分数按指定方式压成一个最终分，
  存在 ``task_result.score``。
- **汇总**（``summarize``）：把整个任务的逐样本分数聚成报告，存 ``report.metrics``。
- **任务得分**（``task_score``）：MapFinBen 口径下「任务得分 = 该任务全部指标的
  平均值」。它与 ``final`` 不是一回事 —— ``final`` 是 ``score_aggregation``
  的产物，供排序与筛选用；``task_score`` 是对外汇报的数字。

分两层而不是只留一个分，是因为"多指标同时看"和"要有单一排序依据"是两个
真实且并存的需求。
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .datasets import Sample

logger = logging.getLogger("evaluator.metrics")

#: 逐样本指标函数签名：预测、参考答案、样本 -> 0.0~1.0 的分。
MetricFn = Callable[[str, str, Sample], float]

#: 语料级指标函数签名：``(预测标签, 正确标签)`` 列表 -> 0.0~1.0（可为负，MCC）。
CorpusMetricFn = Callable[[Sequence[tuple[str, str]]], float]

_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?|-?\.\d+")


class MetricError(ValueError):
    """指标相关失败。"""


class UnknownMetricError(MetricError):
    def __init__(self, name: str, known: Iterable[str]) -> None:
        super().__init__(f"未知指标 {name!r}，可用指标：{sorted(known)}")
        self.name = name


class MetricScope(StrEnum):
    """指标的求值范围。"""

    #: 逐样本算完取均值。
    SAMPLE = "sample"
    #: 需要全部样本的标签对才能算，只在报告阶段出现一次。
    CORPUS = "corpus"


def normalize(text: str) -> str:
    """规范化文本：压缩空白 + 折叠大小写。

    刻意不做全角/小写语言转换之类的"聪明"处理 —— 那会让指标的判定变得不可预测。
    """
    return " ".join(text.split()).casefold()


def exact_match(prediction: str, reference: str, _sample: Sample) -> float:
    """规范化后完全相等。"""
    return 1.0 if normalize(prediction) == normalize(reference) else 0.0


def contains(prediction: str, reference: str, _sample: Sample) -> float:
    """规范化后参考答案被预测包含。

    预测末尾多一句解释不影响判定，这是 ``exact_match`` 覆盖不到的场景。
    """
    reference_norm = normalize(reference)
    if not reference_norm:
        return 0.0
    return 1.0 if reference_norm in normalize(prediction) else 0.0


def extract_number(text: str) -> str | None:
    """抽取首个数字，忽略千分位逗号。找不到返回 ``None``。"""
    match = _NUMBER_RE.search(text.replace("\u00a0", " "))
    if match is None:
        return None
    raw = match.group(0).replace(",", "")
    try:
        # 用 Decimal 归一化，避免 2.0 与 2 被判为不等
        return str(_canonical_number(raw))
    except (ValueError, ArithmeticError):
        return raw


def _canonical_number(raw: str) -> float | int:
    value = float(raw)
    if value.is_integer():
        return int(value)
    return value


def number_match(prediction: str, reference: str, _sample: Sample) -> float:
    """抽取预测与参考中的首个数字比较，用于数学题。"""
    predicted = extract_number(prediction)
    expected = extract_number(reference)
    if predicted is None or expected is None:
        return 0.0
    return 1.0 if predicted == expected else 0.0


@dataclass(frozen=True)
class Metric:
    """一个指标。

    ``scope`` 决定 ``fn`` 的签名与调用时机：``sample`` 收
    ``(prediction, reference, sample)``，逐样本调用；``corpus`` 收
    ``[(pred_label, gold_label)]``，在报告阶段调用一次。``fn`` 因此是宽松
    类型，真正的类型契约由 ``scope`` 承担 —— 单一事实来源比在两处各写一遍
    签名更不容易出错。
    """

    name: str
    description: str
    fn: Callable[..., float]
    scope: MetricScope = MetricScope.SAMPLE
    execution: str = "sync"
    script_code: str = ""
    higher_is_better: bool = True

    @property
    def is_sample(self) -> bool:
        return self.scope is MetricScope.SAMPLE

    @property
    def is_corpus(self) -> bool:
        return self.scope is MetricScope.CORPUS

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "scope": self.scope.value,
            "higher_is_better": self.higher_is_better,
        }


def _sample_metrics() -> tuple[Metric, ...]:
    from . import scoring
    from .mapfin_protocol import choice_acc, embedding_metric, strict_acc

    return (
        Metric("mapfin_acc", "MapFinBen v1 QA：strip 后严格相等", strict_acc),
        Metric("mapfin_choice_match", "MapFinBen v1：lower 后按原顺序匹配选项", choice_acc),
        Metric("cosine_sim", "MapFinBen 摘要：嵌入余弦相似度（异步）",
               embedding_metric, execution="embedding"),
        Metric("exact_match", "规范化后完全相等（压缩空白、折叠大小写）", exact_match),
        Metric("contains", "规范化后参考答案被预测包含", contains),
        Metric("number_match", "抽取预测与参考中的首个数字比较", number_match),
        Metric("norm_exact", "NFKC 规范化后完全相等（不折叠大小写）", scoring.norm_exact),
        Metric("token_f1", "分词袋 F1，语言无关", scoring.token_f1),
        Metric(
            "match_correct",
            "MatchCorrect：ACC 或 NORM_ACC 命中，或 Token-F1 ≥ 0.9",
            scoring.match_correct,
        ),
        Metric(
            "choice_match",
            "分类任务 ACC：抽取出的标签是否等于正确项",
            scoring.choice_match,
        ),
    )


def _corpus_metrics() -> tuple[Metric, ...]:
    from . import scoring

    return (
        Metric(
            "weighted_f1",
            "按支持度加权的 F1，需要完整混淆矩阵",
            scoring.weighted_f1,
            scope=MetricScope.CORPUS,
        ),
        Metric(
            "macro_f1",
            "各类别 F1 的算术平均，需要完整混淆矩阵",
            scoring.macro_f1,
            scope=MetricScope.CORPUS,
        ),
        Metric(
            "mcc",
            "多分类 Matthews 相关系数，可为负",
            scoring.mcc,
            scope=MetricScope.CORPUS,
        ),
    )


#: 指标注册表。新增指标只需在此登记，HTTP 层会自动暴露。
#:
#: 语料级指标不在这里求值 —— runner 只对 ``scope=sample`` 的调用 ``fn``，
#: 语料级的由 :func:`aggregate_corpus` 在报告阶段统一算。这样 ``task_result``
#: 里不会出现一个「全体样本共享的分数」被当成逐样本分存下来。
METRICS: dict[str, Metric] = {
    metric.name: metric for metric in (*_sample_metrics(), *_corpus_metrics())
}

#: 默认启用的指标。
DEFAULT_METRICS: tuple[str, ...] = ("exact_match",)

#: 聚合方式。``weighted`` 需要额外给 ``weights``。
AGGREGATION_METHODS: frozenset[str] = frozenset({"mean", "first", "weighted"})


def resolve(
    names: Sequence[str], scripts: dict[str, str] | None = None,
    definitions: dict[str, dict[str, str]] | None = None,
) -> list[Metric]:
    """按名字取指标，重复的自动去重并保持首次出现的顺序。"""
    if not names:
        raise MetricError("至少要启用一个指标")
    custom = {}
    if scripts:
        from .script_metrics import run_script, validate_scripts
        for name, code in validate_scripts(scripts).items():
            custom[name] = Metric(
                name, "自定义 Python 指标", lambda p, r, s, code=code: run_script(code, p, r, s),
            )
    if definitions:
        from .script_metrics import run_script, validate_definitions
        for name, definition in validate_definitions(definitions).items():
            if "function" in definition:
                base = METRICS[definition["function"]]
                custom[name] = Metric(name, base.description, base.fn, base.scope, base.execution)
            else:
                from .script_metrics import script_metadata
                code = definition["code"]
                metadata = script_metadata(code)
                if metadata["scope"] == "corpus":
                    fn = lambda pairs, context=None, code=code: run_script(  # noqa: E731
                        code, [p for p, _ in pairs], [r for _, r in pairs], context or {}
                    )
                else:
                    fn = lambda p, r, sample, code=code: run_script(code, p, r, sample)  # noqa: E731
                custom[name] = Metric(
                    name, "Python 指标", fn, MetricScope(metadata["scope"]),
                    "embedding_script" if metadata["requires_embeddings"] else "sync", code,
                )
    resolved: list[Metric] = []
    seen: set[str] = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        metric = custom.get(name) or METRICS.get(name)
        if metric is None:
            raise UnknownMetricError(name, METRICS)
        resolved.append(metric)
    return resolved


def split_by_scope(metrics: Sequence[Metric]) -> tuple[list[Metric], list[Metric]]:
    """拆成 (逐样本, 语料级)。两者的调用时机不同，runner 需要分开处理。"""
    return (
        [metric for metric in metrics if metric.is_sample],
        [metric for metric in metrics if metric.is_corpus],
    )


def require_sample_metrics(metrics: Sequence[Metric]) -> list[Metric]:
    """要求至少启用一个逐样本指标，否则任务的 ``score`` 永远是 NULL。

    语料级指标要等全部样本跑完才有值，而 ``task_result.score`` 是逐样本的 ——
    一个只启用 weighted-F1 的任务，跑完每个样本的分数都是空，排序、筛选、
    断点续评的进度统计全都无从谈起。这不是「跑不出来」，是「跑出来也没用」。
    """
    sample_metrics, _corpus = split_by_scope(metrics)
    if not sample_metrics:
        raise MetricError(
            f"至少要启用一个逐样本指标（scope=sample），"
            f"否则样本分数与最终分都算不出来。已启用："
            f"{[metric.name for metric in metrics] or '无'}"
        )
    return list(metrics)


@dataclass(frozen=True)
class ScoreAggregation:
    """把多个指标分数压成一个最终分的规则。"""

    method: str = "mean"
    weights: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"method": self.method}
        if self.method == "weighted":
            payload["weights"] = dict(self.weights)
        return payload


def parse_aggregation(
    payload: dict[str, Any] | None, scripts: dict[str, str] | None = None,
    definitions: dict[str, dict[str, str]] | None = None,
) -> ScoreAggregation:
    """从 JSON 配置构造聚合规则，并校验权重。"""
    if not payload:
        return ScoreAggregation(method="mean", weights={})
    method = str(payload.get("method") or "mean")
    if method not in AGGREGATION_METHODS:
        raise MetricError(
            f"未知聚合方式 {method!r}，可用：{sorted(AGGREGATION_METHODS)}"
        )
    raw_weights = payload.get("weights") or {}
    if not isinstance(raw_weights, dict):
        raise MetricError("weights 必须是 {指标名: 权重} 的对象")

    weights = {str(k): float(v) for k, v in raw_weights.items()}
    if method == "weighted":
        unknown = set(weights) - set(METRICS) - set(scripts or {}) - set(definitions or {})
        if unknown:
            raise MetricError(f"weights 含未知指标：{sorted(unknown)}")
        if not weights:
            raise MetricError("method=weighted 时必须给出非空 weights")
        if any(not math.isfinite(w) or w < 0 for w in weights.values()):
            raise MetricError("权重不能为负")
        if sum(weights.values()) <= 0:
            raise MetricError("权重之和必须大于 0")
    elif weights:
        raise MetricError(f"method={method} 时不接受 weights")
    return ScoreAggregation(method=method, weights=weights)


def combine(scores: dict[str, float], aggregation: ScoreAggregation) -> float | None:
    """把一个样本的逐指标分数合成最终分。全部指标都缺分时返回 ``None``。"""
    available = {k: v for k, v in scores.items() if v is not None}
    if not available:
        return None

    if aggregation.method == "first":
        for name in scores:
            if scores[name] is not None:
                return float(scores[name])
        return None

    if aggregation.method == "weighted":
        weight_map = aggregation.weights
        total_weight = sum(weight_map.get(name, 0.0) for name in available)
        if total_weight <= 0:
            raise MetricError(f"可用指标 {sorted(available)} 在 weights 里权重之和为 0")
        weighted = sum(
            value * weight_map.get(name, 0.0) for name, value in available.items()
        )
        return weighted / total_weight

    return sum(available.values()) / len(available)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def stderr(values: Sequence[float]) -> float | None:
    """均值的标准误。样本数不足 2 时返回 ``None`` —— 不编造数字。"""
    n = len(values)
    if n < 2:
        return None
    avg = mean(values)
    variance = sum((v - avg) ** 2 for v in values) / (n - 1)
    return math.sqrt(variance / n)


def summarize(
    results: Sequence[Any],
    metrics: Sequence[str],
    aggregation: ScoreAggregation,
    *,
    task_score_metrics: Sequence[str] = (),
    corpus_values: Mapping[str, float] | None = None,
    track_missing: bool = False,
    scripts: dict[str, str] | None = None,
    definitions: dict[str, dict[str, str]] | None = None,
    metric_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """汇总整个任务的结果。

    ``results`` 是 ``task_result`` 行（含 ``status`` / ``score`` / ``scores`` /
    ``extracted`` 列）。只有 ``done`` 的行参与计分；``failed`` / ``skipped``
    计入计数但拉低不了分子。

    ``task_score_metrics`` 非空时额外算任务得分 —— MapFinBen 的口径：任务得分
    = 该任务全部指标的平均值。语料级指标在这里求值（它们只需要标签对），
    需要异步后端的指标由调用方算好经 ``corpus_values`` 传入。

    ``track_missing`` 打开时报告里会带 ``missing_rate``（抽取失败率）。只在
    分类任务上打开 —— 问答与摘要任务的抽取器永远「命中」，报一个恒为 0 的数字
    只会让报告噪声变大，也会改变没开这个选项的报告形状。
    """
    from . import scoring

    resolved = resolve(metrics, scripts, definitions)
    # 逐样本与语料级分开处理：语料级指标永远没有「逐样本分数」，混进同一个
    # 列表会让每一条结果行都走「部分缺分」分支，把语义搅浑。
    sample_names = [metric.name for metric in resolved if metric.is_sample]
    corpus_names = [metric.name for metric in resolved if metric.is_corpus]
    all_names = [metric.name for metric in resolved]

    counts: dict[str, int] = {}
    per_metric: dict[str, list[float]] = {name: [] for name in sample_names}
    finals: list[float] = []
    scored = 0

    for row in results:
        status = _row_value(row, "status")
        counts[status] = counts.get(status, 0) + 1
        if status != "done":
            continue
        row_score = _row_value(row, "score")
        scores = _row_scores(row)
        values = [scores.get(name) for name in sample_names]
        if any(v is None for v in values):
            # 某个指标没算出分，就不计入该指标的统计，但样本仍算已评分
            for name in sample_names:
                value = scores.get(name)
                if value is not None:
                    per_metric[name].append(value)
            if row_score is not None:
                finals.append(float(row_score))
                scored += 1
            continue
        for name, value in zip(sample_names, values, strict=True):
            per_metric[name].append(float(value))
        if row_score is not None:
            finals.append(float(row_score))
        scored += 1

    extractions = scoring.collect_extractions(results)
    per_corpus = _corpus_section(
        corpus_names, extractions, corpus_values or {}, track_missing, definitions, metric_context
    )

    report: dict[str, Any] = {
        "n_total": sum(counts.values()),
        "n_scored": scored,
        "n_failed": counts.get("failed", 0),
        "n_skipped": counts.get("skipped", 0),
        "final": {"score": mean(finals), "stderr": stderr(finals), "n": len(finals)},
        "per_metric": {
            name: {"mean": mean(values), "stderr": stderr(values), "n": len(values)}
            for name, values in per_metric.items()
        },
        "aggregation": aggregation.to_json(),
        "metrics": all_names,
    }
    if per_corpus:
        report["per_corpus_metric"] = per_corpus
    task_score = _task_score(task_score_metrics, report, per_corpus)
    if task_score is not None:
        report["task_score"] = task_score
    return report


#: 抽取失败率在报告里的键名。是诊断数字（越高越差），不参与任务得分。
MISSING_RATE_KEY = "missing_rate"


def _corpus_section(
    corpus_names: Sequence[str],
    extractions: Sequence[Any],
    corpus_values: Mapping[str, float],
    track_missing: bool,
    definitions: dict[str, dict[str, str]] | None = None,
    metric_context: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """组装 ``per_corpus_metric``。

    每项只给 ``value`` 与 ``n``，不给 ``stderr``：语料级指标依赖整个标签分布，
    对它做自助重采样得到的置信区间并不比原值更有信息量，反而容易被当成
    「± 这么宽也就这样了」的精度承诺。
    """
    from . import scoring

    section: dict[str, dict[str, float]] = {}
    pairs = scoring.collect_pairs(extractions)
    for metric in resolve(corpus_names, definitions=definitions) if corpus_names else []:
        if not metric.is_corpus:
            raise MetricError(f"{metric.name} 不是语料级指标")
        value = (
            metric.fn(
                pairs,
                {
                    **(metric_context or {}),
                    "metric_config": (metric_context or {})
                    .get("metric_configs", {})
                    .get(metric.name, {}),
                },
            )
            if metric.script_code
            else metric.fn(pairs)
        )
        section[metric.name] = {"value": float(value), "n": len(pairs)}
    for name, value in corpus_values.items():
        section[name] = {"value": float(value), "n": len(extractions)}
    if track_missing and extractions:
        section[MISSING_RATE_KEY] = {
            "value": scoring.missing_rate(extractions),
            "n": len(extractions),
        }
    return section


def _task_score(
    task_score_metrics: Sequence[str],
    report: dict[str, Any],
    per_corpus: Mapping[str, dict[str, float]],
) -> dict[str, Any] | None:
    """按 MapFinBen 口径算任务得分：全部指标的均值。

    逐样本指标取聚合后的均值，语料级指标本身就是单个标量。任何一项缺分就整体
    返回 ``None`` —— 少一项还报一个数，会让人以为那就是完整口径下的分数。
    """
    if not task_score_metrics:
        return None
    components: dict[str, float] = {}
    for name in task_score_metrics:
        if name in per_corpus:
            components[name] = float(per_corpus[name]["value"])
            continue
        entry = report["per_metric"].get(name)
        if entry is None or entry["n"] == 0:
            return None
        components[name] = float(entry["mean"])
    if not components:
        return None
    return {
        "score": sum(components.values()) / len(components),
        "metrics": list(task_score_metrics),
        "components": components,
    }


def _row_value(row: Any, key: str, default: Any = None) -> Any:
    """同时兼容 ``sqlite3.Row`` 与 ``dict`` 两种行表示。"""
    if isinstance(row, dict):
        return row.get(key, default)
    try:
        if key not in row.keys():
            return default
    except AttributeError:
        return default
    return row[key]


def _row_scores(row: Any) -> dict[str, float]:
    """从 ``task_result`` 行里取出逐指标分数。

    ``scores`` 是 JSON 文本列。列缺失或非法时回退到 ``score``，保证 v1 的历史
    数据也能出报告（此时所有指标都拿不到分，``summarize`` 会把 n 统计为 0）。
    """
    raw = _row_value(row, "scores")
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return {str(k): float(v) for k, v in parsed.items()}
        except (TypeError, ValueError):
            logger.warning("scores 列内容非法，已忽略：%r", raw)
    score = _row_value(row, "score")
    return {} if score is None else {"_single": float(score)}


__all__ = [
    "AGGREGATION_METHODS",
    "DEFAULT_METRICS",
    "METRICS",
    "MISSING_RATE_KEY",
    "CorpusMetricFn",
    "Metric",
    "MetricError",
    "MetricFn",
    "MetricScope",
    "ScoreAggregation",
    "UnknownMetricError",
    "combine",
    "contains",
    "exact_match",
    "extract_number",
    "mean",
    "normalize",
    "number_match",
    "parse_aggregation",
    "resolve",
    "require_sample_metrics",
    "split_by_scope",
    "stderr",
    "summarize",
]
