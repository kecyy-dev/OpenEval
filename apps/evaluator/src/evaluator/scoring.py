"""打分语义：抽取器、逐样本指标、语料级指标。

分三层，因为这三件事的**求值时机**不同：

``ExtractorFn`` —— 逐样本
    把模型的自由文本变成一个可比较的标签。MapFinBen 的分类任务不是拿预测和
    答案比相等，而是取「第一个作为子串出现在预测里的选项」当预测标签，
    一个都匹配不上记 ``missing``。这一步不是指标，是指标的输入。

``MetricFn``（``scope=sample``）—— 逐样本
    ``(prediction, reference, sample) -> 0~1``。ACC、MatchCorrect、token-F1
    属于这一层。

``CorpusMetricFn``（``scope=corpus``）—— 全部样本跑完后
    ``[(pred_label, gold_label)] -> float``。weighted-F1 / macro-F1 / MCC 需要
    完整混淆矩阵，逐样本算不出来。

**为什么不用 sklearn。** 三个语料级指标都能从混淆矩阵手算（各二十来行），
而 evaluator 现在零科学计算依赖；为一个包拉进 sklearn + scipy 不划算，
天池的评测环境反倒把它列成了基础包。实现严格对齐 sklearn 的语义，包括
「预测标签不在 gold 标签集里」时算作额外类别的行为 —— 那是 ``missing``
率能被算进 MCC 的关键。
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .datasets import Sample

#: ``(预测标签, 正确标签)``。语料级指标的输入。
LabelPair = tuple[str, str]

#: 语料级指标函数签名：标签对列表 -> 分数。MCC 可为负，不限于 0~1。
CorpusMetricFn = Callable[[Sequence[LabelPair]], float]

#: ``missing`` 哨兵。与 MapFinBen 一致：预测里一个选项都匹配不上时的标签。
MISSING_LABEL = "missing"

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class ScoringError(ValueError):
    """打分语义相关失败。"""


# ── 文本规范化 ────────────────────────────────────────────────


def nfkc(text: str) -> str:
    """NFKC 规范化 + 去首尾空白。

    与 MapFinBen 的 ``metrics/qa.py`` 一致。注意它**不做小写折叠** ——
    README §4.1 声称 NORM_ACC 会转小写，代码里并没有，代码是权威的。
    """
    return unicodedata.normalize("NFKC", text).strip()


def fold_label(text: str) -> str:
    """标签比对用的折叠：NFKC + 去空白 + 小写。

    MapFinBen 对选项与预测都做 ``.lower()``（``tasks/mapfin.py`` 的
    ``process_results``），标签比对必须同样折叠，否则 ``Positive`` 与
    ``positive`` 会被判成两个不同的标签，MCC 直接失真。
    """
    return nfkc(text).casefold()


def tokenize(text: str) -> list[str]:
    """按 ``\\w+`` 切词，语言无关（``re.UNICODE`` 下中文也算一个词）。"""
    return _TOKEN_RE.findall(nfkc(text))


# ── 抽取器 ────────────────────────────────────────────────────


@dataclass(frozen=True)
class Extracted:
    """一条样本的抽取结果。

    ``gold_label`` 为 ``None`` 表示这条样本没有选项集（规范化时没推导出
    choices），此时它不参与任何语料级指标。
    """

    label: str
    matched: bool
    gold_label: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {"label": self.label, "matched": self.matched, "gold": self.gold_label}

    @classmethod
    def from_json(cls, payload: Any) -> Extracted | None:
        """从 ``task_result.extracted`` 列还原。列缺失或损坏时返回 ``None``。

        同时接受已解析的 dict 与 JSON 文本 —— 数据库里存的是 TEXT，而调用方
        （测试、内存里的行）可能已经解过一遍。
        """
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                return None
        if not isinstance(payload, dict):
            return None
        label = payload.get("label")
        gold = payload.get("gold")
        if not isinstance(label, str):
            return None
        return cls(
            label=label,
            matched=bool(payload.get("matched")),
            gold_label=gold if isinstance(gold, str) else None,
        )


#: ``(模型输出, 样本) -> Extracted``
ExtractorFn = Callable[[str, Sample], Extracted]

def verbatim(output: str, sample: Sample) -> Extracted:
    """问答 / 摘要任务：预测就是归一化后的全文。

    gold 存参考答案的同样归一化形式 —— 分类指标的输入是「标签对」，
    问答任务用它算 token 级指标。
    """
    label = fold_label(output)
    return Extracted(label=label, matched=True, gold_label=fold_label(sample.reference))


def match_choice(output: str, sample: Sample) -> Extracted:
    """分类任务：取第一个作为子串出现在预测里的选项。

    严格复刻 MapFinBen ``Classification.process_results`` 的规则：

    - 预测与选项都做 :func:`fold_label`
    - **按 ``choices`` 的数组顺序**取第一个命中的 —— 顺序敏感，
      ``["positive", "negative"]`` 遇到 "not positive" 会判成 positive，
      这是官方口径，不改
    - 一个都没命中记 ``missing``（``matched=False``）

    空选项会匹配任何字符串，必须跳过 —— 否则第一个空选项会让所有样本都
    「命中」它。
    """
    choices = sample.metadata.get("choices")
    gold_index = sample.metadata.get("gold")
    if not isinstance(choices, list) or not choices:
        raise ScoringError(
            f"样本 {sample.idx} 没有 choices，无法按选项匹配打分。"
            "该数据集可能未经 evaluator.normalize 规范化。"
        )

    folded = fold_label(output)
    label = MISSING_LABEL
    matched = False
    for choice in choices:
        if not isinstance(choice, str) or not choice:
            continue
        candidate = fold_label(choice)
        if candidate in folded:
            label = candidate
            matched = True
            break

    gold_label: str | None = None
    if isinstance(gold_index, int) and not isinstance(gold_index, bool):
        if 0 <= gold_index < len(choices):
            gold_label = fold_label(str(choices[gold_index]))
    return Extracted(label=label, matched=matched, gold_label=gold_label)


#: 抽取器注册表。新增只需在此登记。
EXTRACTORS: dict[str, ExtractorFn] = {
    "verbatim": verbatim,
    "choice_matcher": match_choice,
}


def get_extractor(name: str) -> ExtractorFn:
    extractor = EXTRACTORS.get(name)
    if extractor is None:
        raise ScoringError(f"未知抽取器 {name!r}，可用：{sorted(EXTRACTORS)}")
    return extractor


# ── 逐样本指标 ────────────────────────────────────────────────


def choice_match(output: str, _reference: str, sample: Sample) -> float:
    """分类任务的 ACC：抽出的标签是否等于正确项。

    自己调一次 :func:`match_choice` 而不是接收 runner 抽好的结果 —— 指标函数
    的签名是 ``(prediction, reference, sample)``，为了塞一个额外参数而改签名，
    会连带把已有指标和它们的测试一起改掉。多跑一次子串匹配的成本可以忽略，
    换来的是指标函数无状态、可单独调用与断言。
    """
    extracted = match_choice(output, sample)
    if extracted.gold_label is None:
        return 0.0
    return 1.0 if extracted.label == extracted.gold_label else 0.0


def _exact(output: str, reference: str) -> float:
    return 1.0 if output.strip() == reference.strip() else 0.0


def norm_exact(output: str, reference: str, _sample: Sample) -> float:
    """NFKC 规范化后完全相等。"""
    return 1.0 if nfkc(output) == nfkc(reference) else 0.0


def token_f1(output: str, reference: str, _sample: Sample) -> float:
    """分词袋 F1。语言无关，与 MapFinBen ``token_f1`` 逐行一致。"""
    predicted = Counter(tokenize(output))
    expected = Counter(tokenize(reference))
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    overlap = sum((predicted & expected).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return 2 * precision * recall / (precision + recall)


def match_correct(output: str, reference: str, sample: Sample) -> float:
    """MapFinBen 的 MatchCorrect：ACC、NORM_ACC 任一为 1，或 Token-F1 ≥ 0.9。

    阈值 0.9 而不是 1.0：多一个冠词、漏一个标点不该判错，但整体跑题必须判错。
    """
    if _exact(output, reference) == 1.0:
        return 1.0
    if norm_exact(output, reference, sample) == 1.0:
        return 1.0
    return 1.0 if token_f1(output, reference, sample) >= 0.9 else 0.0


# ── 语料级指标 ────────────────────────────────────────────────


def _per_label_f1(
    pairs: Sequence[LabelPair], labels: Sequence[str]
) -> dict[str, tuple[float, int]]:
    """按标签算 ``(f1, support)``，单趟扫描。

    ``labels`` 之外的预测（典型是 ``missing``）只会让真实标签多一个 FN，
    自己不进任何 F1 —— 这正是 sklearn ``f1_score(labels=...)`` 的行为，
    也是 ``missing`` 率能同时体现在 ACC 与 MCC 里的原因。
    """
    gold_counts: Counter[str] = Counter()
    pred_counts: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    for pred, gold in pairs:
        gold_counts[gold] += 1
        pred_counts[pred] += 1
        if pred == gold:
            hits[gold] += 1

    stats: dict[str, tuple[float, int]] = {}
    for label in labels:
        support = gold_counts.get(label, 0)
        if support == 0:
            stats[label] = (0.0, 0)
            continue
        predicted = pred_counts.get(label, 0)
        true_positive = hits.get(label, 0)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support
        stats[label] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            support,
        )
    return stats


def weighted_f1(pairs: Sequence[LabelPair]) -> float:
    """按各类别支持度加权的 F1（``average="weighted"``）。"""
    if not pairs:
        return 0.0
    labels = sorted({gold for _pred, gold in pairs})
    stats = _per_label_f1(pairs, labels)
    total_support = sum(support for _f1, support in stats.values())
    if total_support == 0:
        return 0.0
    return sum(f1 * support for f1, support in stats.values()) / total_support


def macro_f1(pairs: Sequence[LabelPair]) -> float:
    """各类别 F1 的算术平均（``average="macro"``）。"""
    if not pairs:
        return 0.0
    labels = sorted({gold for _pred, gold in pairs})
    stats = _per_label_f1(pairs, labels)
    return sum(f1 for f1, _support in stats.values()) / len(stats)


def mcc(pairs: Sequence[LabelPair]) -> float:
    """多分类 Matthews 相关系数，逐位对齐 ``sklearn.metrics.matthews_corrcoef``。

    实现照抄 sklearn 的三段式（见其 ``matthews_corrcoef`` 源码）::

        cov_ytyp = n_correct * n - dot(row_sums, col_sums)
        cov_ypyp = n² - dot(col_sums, col_sums)
        cov_ytyt = n² - dot(row_sums, row_sums)
        mcc = cov_ytyp / sqrt(cov_ypyp * cov_ytyt)

    注意两个容易写错的地方：``cov_ytyp`` 是 ``n_correct * n - dot(...)``
    而不是反过来（差一个负号）；分母是 ``sqrt(cov_ypyp * cov_ytyt)`` 而不是
    两个因子开方后相乘 —— 后者差一个 ``n`` 的因子。

    标签集取 ``unique(gold) ∪ unique(pred)``，所以落在 gold 标签集之外的预测
    （``missing``）自成一个类别，而不是被当成「全错」—— 这与 MapFinBen 把
    ``preds`` 里查不到的标签映到 ``-1`` 再交给 sklearn 的效果相同。

    分母为 0（全部预测同一类，或只有一个类）时无定义，返回 0.0，与 sklearn 一致。
    """
    if not pairs:
        return 0.0
    categories = sorted({gold for _pred, gold in pairs} | {pred for pred, _gold in pairs})
    size = len(categories)
    index = {label: position for position, label in enumerate(categories)}

    matrix = [[0] * size for _ in range(size)]
    for pred, gold in pairs:
        matrix[index[gold]][index[pred]] += 1

    row_sums = [float(sum(row)) for row in matrix]
    column_sums = [float(sum(matrix[r][c] for r in range(size))) for c in range(size)]
    total = sum(column_sums)
    n_correct = float(sum(matrix[i][i] for i in range(size)))

    cov_ytyp = n_correct * total - sum(
        row_sums[i] * column_sums[i] for i in range(size)
    )
    cov_ypyp = total * total - sum(value * value for value in column_sums)
    cov_ytyt = total * total - sum(value * value for value in row_sums)
    denominator = cov_ypyp * cov_ytyt
    if denominator <= 0:
        return 0.0
    return cov_ytyp / math.sqrt(denominator)


#: 语料级指标注册表。输入是 :func:`collect_pairs` 的输出。
#: ``evaluator.metrics`` 从这里取表，好让「有哪些语料级指标」只有一处定义。
CORPUS_METRICS: dict[str, CorpusMetricFn] = {
    "weighted_f1": weighted_f1,
    "macro_f1": macro_f1,
    "mcc": mcc,
}


def collect_extractions(results: Sequence[Any]) -> list[Extracted]:
    """从 ``task_result`` 行里取出全部抽取结果（只取 ``done`` 行）。

    列缺失或损坏的行直接跳过 —— 那是没跑过的样本，或是 v2 之前的历史数据。
    """
    found: list[Extracted] = []
    for row in results:
        if _row_value(row, "status") != "done":
            continue
        extracted = Extracted.from_json(_row_value(row, "extracted"))
        if extracted is not None:
            found.append(extracted)
    return found


def collect_pairs(extractions: Sequence[Extracted]) -> list[LabelPair]:
    """从抽取结果里收集 ``(预测标签, 正确标签)``。

    缺 gold 的样本无法进入混淆矩阵，直接剔除 —— 硬凑一个会让指标失真。
    报告里的 ``n`` 就是这里的条数，看得出剔掉了多少。
    """
    return [
        (item.label, item.gold_label)
        for item in extractions
        if item.gold_label is not None
    ]


def missing_rate(extractions: Sequence[Extracted]) -> float:
    """抽取失败的样本比例。越高越差，**不计入**任务得分。

    与 MapFinBen 的 ``missing`` 指标同义：预测里一个选项都没匹配上。它是个
    诊断数字而非质量指标 —— 一个把所有题都答成 "unknown" 的模型 missing 率
    是 1.0，但它并没有因此更差，只是没法用了。
    """
    if not extractions:
        return 0.0
    return sum(0.0 if item.matched else 1.0 for item in extractions) / len(extractions)


def aggregate_corpus(
    names: Sequence[str], extractions: Sequence[Extracted]
) -> dict[str, float]:
    """按名字求值本模块的语料级指标。

    需要异步后端（如 CosineSim 的嵌入调用）的指标不在这里算，由调用方算好后
    通过 :func:`evaluator.metrics.summarize` 的 ``corpus_values`` 传进来。
    """
    pairs = collect_pairs(extractions)
    return {
        name: fn(pairs) for name, fn in CORPUS_METRICS.items() if name in set(names)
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


__all__ = [
    "CORPUS_METRICS",
    "EXTRACTORS",
    "MISSING_LABEL",
    "CorpusMetricFn",
    "Extracted",
    "ExtractorFn",
    "LabelPair",
    "ScoringError",
    "aggregate_corpus",
    "collect_extractions",
    "collect_pairs",
    "choice_match",
    "fold_label",
    "get_extractor",
    "macro_f1",
    "match_choice",
    "match_correct",
    "mcc",
    "missing_rate",
    "nfkc",
    "norm_exact",
    "token_f1",
    "tokenize",
    "verbatim",
    "weighted_f1",
]
