"""scoring.py 测试：抽取器、逐样本指标、语料级指标。

语料级指标的期望值手算而非抄 sklearn —— 抄来的数字只能证明"和 sklearn
一样"，手算的能证明"公式对"。同时保留几个 sklearn 的边界行为用例
（``missing`` 自成一类、退化为单类时 MCC 为 0）。
"""

from __future__ import annotations

import math

import pytest
from evaluator.datasets import Sample
from evaluator.scoring import (
    CORPUS_METRICS,
    EXTRACTORS,
    MISSING_LABEL,
    Extracted,
    ScoringError,
    aggregate_corpus,
    choice_match,
    collect_extractions,
    collect_pairs,
    fold_label,
    get_extractor,
    macro_f1,
    match_choice,
    match_correct,
    mcc,
    missing_rate,
    nfkc,
    norm_exact,
    token_f1,
    tokenize,
    verbatim,
    weighted_f1,
)


def choice_sample(
    idx: int = 0, choices: list[str] | None = None, gold: int | None = 0, question: str = "问"
) -> Sample:
    metadata: dict = {}
    if choices is not None:
        metadata["choices"] = choices
    if gold is not None:
        metadata["gold"] = gold
    return Sample(idx=idx, question=question, reference="", metadata=metadata)


def text_sample(idx: int = 0, reference: str = "参考答案") -> Sample:
    return Sample(idx=idx, question="问", reference=reference, metadata={})


def result_row(status: str = "done", **columns) -> dict:
    return {"status": status, **columns}


# ── 规范化 ────────────────────────────────────────────────────


class TestNormalization:
    def test_nfkc_folds_compatibility_and_strips(self) -> None:
        assert nfkc("  ＡＢＣ  ") == "ABC"
        assert nfkc("  ①  ") == "1"

    def test_nfkc_does_not_lowercase(self) -> None:
        """MapFinBen 的 NORM_ACC 只做 NFKC + strip，不转小写。"""
        assert nfkc("Beijing") != nfkc("beijing")

    def test_fold_label_lowercases(self) -> None:
        assert fold_label(" Positive ") == "positive"

    def test_tokenize_is_language_agnostic(self) -> None:
        assert tokenize("Hello, world!") == ["Hello", "world"]
        assert tokenize("中文分词") == ["中文分词"]
        assert tokenize("北京 2024") == ["北京", "2024"]


# ── 抽取器 ────────────────────────────────────────────────────


class TestVerbatim:
    def test_folds_both_sides(self) -> None:
        result = verbatim("  Beijing ", text_sample(reference=" BEIJING "))
        assert result.label == "beijing"
        assert result.gold_label == "beijing"
        assert result.matched is True


class TestMatchChoice:
    def test_exact_label(self) -> None:
        sample = choice_sample(choices=["A", "B", "C"], gold=1)
        assert match_choice("B", sample) == Extracted("b", True, "b")

    def test_case_insensitive(self) -> None:
        sample = choice_sample(choices=["Positive", "Negative"], gold=0)
        assert match_choice("POSITIVE", sample).label == "positive"

    def test_surrounding_text_still_matches(self) -> None:
        """MapFinBen 的口径就是子串匹配 —— 模型答「答案是 B」也算对。"""
        sample = choice_sample(choices=["A", "B"], gold=1)
        assert match_choice("我认为答案是 B。", sample).label == "b"

    def test_first_matching_choice_in_array_order_wins(self) -> None:
        """顺序敏感是官方口径：choices 顺序决定谁先被匹配到。"""
        sample = choice_sample(choices=["positive", "negative"], gold=1)
        assert match_choice("not positive", sample).label == "positive"

    def test_no_match_is_missing(self) -> None:
        sample = choice_sample(choices=["A", "B"], gold=0)
        result = match_choice("我不知道", sample)
        assert result.label == MISSING_LABEL
        assert result.matched is False

    def test_empty_choice_is_skipped(self) -> None:
        """空选项是任何字符串的子串，不跳过会让所有样本都命中它。"""
        sample = choice_sample(choices=["", "B"], gold=1)
        result = match_choice("B", sample)
        assert result.label == "b"

    def test_gold_out_of_range_leaves_gold_none(self) -> None:
        sample = choice_sample(choices=["A"], gold=5)
        assert match_choice("A", sample).gold_label is None

    def test_bool_gold_is_not_treated_as_index(self) -> None:
        sample = choice_sample(choices=["A", "B"], gold=1)
        sample.metadata["gold"] = True
        assert match_choice("A", sample).gold_label is None

    def test_missing_choices_raises(self) -> None:
        with pytest.raises(ScoringError, match="没有 choices"):
            match_choice("A", text_sample())

    def test_empty_choices_raises(self) -> None:
        with pytest.raises(ScoringError, match="没有 choices"):
            match_choice("A", choice_sample(choices=[]))


class TestExtractedSerialization:
    def test_roundtrip(self) -> None:
        original = Extracted("b", True, "b")
        assert Extracted.from_json(original.to_json()) == original

    def test_from_json_rejects_non_dict(self) -> None:
        assert Extracted.from_json(None) is None
        assert Extracted.from_json("text") is None

    def test_from_json_requires_string_label(self) -> None:
        assert Extracted.from_json({"matched": True}) is None

    def test_from_json_tolerates_missing_gold(self) -> None:
        assert Extracted.from_json({"label": "x", "matched": False}) == Extracted(
            "x", False, None
        )


class TestExtractorRegistry:
    def test_both_extractors_registered(self) -> None:
        assert set(EXTRACTORS) == {"verbatim", "choice_matcher"}

    def test_get_extractor_returns_callable(self) -> None:
        assert get_extractor("verbatim") is verbatim
        assert get_extractor("choice_matcher") is match_choice

    def test_unknown_extractor(self) -> None:
        with pytest.raises(ScoringError, match="未知抽取器"):
            get_extractor("nope")


# ── 逐样本指标 ────────────────────────────────────────────────


class TestSampleMetrics:
    def test_norm_exact(self) -> None:
        sample = text_sample()
        assert norm_exact("ＡＢＣ", "ABC", sample) == 1.0
        assert norm_exact("ABC", "abc", sample) == 0.0

    def test_token_f1_perfect_and_disjoint(self) -> None:
        sample = text_sample()
        assert token_f1("北京 上海", "北京 上海", sample) == 1.0
        assert token_f1("北京", "上海", sample) == 0.0

    def test_token_f1_empty_handling(self) -> None:
        sample = text_sample()
        assert token_f1("", "", sample) == 1.0
        assert token_f1("有内容", "", sample) == 0.0

    def test_token_f1_ignores_punctuation(self) -> None:
        assert token_f1("hello, world!", "hello world", text_sample()) == 1.0

    def test_token_f1_treats_cjk_punctuation_as_separator(self) -> None:
        """中文没有空格，不加标点的整句只算一个 token。

        所以「答案是北京」与「答案：北京」在 token 级完全不重叠 —— 这是
        ``\\w+`` 分词的语言无关性的代价，也是 MapFinBen 官方口径。
        """
        assert tokenize("答案是北京") == ["答案是北京"]
        assert tokenize("答案：北京") == ["答案", "北京"]
        assert token_f1("答案是北京", "答案：北京", text_sample()) == 0.0

    def test_token_f1_cjk_overlap(self) -> None:
        """3 个词里对 2 个：P=2/3, R=1 → F1 = 0.8。"""
        assert token_f1("北京 上海 广州", "北京 上海", text_sample()) == pytest.approx(0.8)

    def test_token_f1_partial_overlap(self) -> None:
        """3 个 token 里对 2 个：P=2/3, R=2/2 → F1 = 0.8。"""
        score = token_f1("a b c", "a b", text_sample())
        assert score == pytest.approx(0.8)

    def test_match_correct_exact(self) -> None:
        assert match_correct("北京", "北京", text_sample()) == 1.0

    def test_match_correct_via_token_f1_threshold(self) -> None:
        """多一个词但 token-F1 ≥ 0.9 仍算对 —— 这是 0.9 阈值的意义。"""
        text = " ".join(f"w{i}" for i in range(10))
        assert match_correct(text + " extra", text, text_sample()) == 1.0

    def test_match_correct_below_threshold(self) -> None:
        assert match_correct("完全不同的答案", "北京", text_sample()) == 0.0

    def test_match_correct_rejects_wrong_short_answer(self) -> None:
        """短答案的 F1 天然偏高 —— 1 个词对 5 个词只有 0.33，不会误判。"""
        assert match_correct("a", "a b c d e", text_sample()) == 0.0

    def test_choice_match_hit_and_miss(self) -> None:
        assert choice_match("B", "", choice_sample(choices=["A", "B"], gold=1)) == 1.0
        assert choice_match("A", "", choice_sample(choices=["A", "B"], gold=1)) == 0.0

    def test_choice_match_counts_missing_as_wrong(self) -> None:
        sample = choice_sample(choices=["A", "B"], gold=0)
        assert choice_match("不知道", "", sample) == 0.0

    def test_choice_match_without_usable_gold_is_zero(self) -> None:
        sample = choice_sample(choices=["A"], gold=5)
        assert choice_match("A", "", sample) == 0.0


# ── 语料级指标 ────────────────────────────────────────────────


class TestWeightedF1:
    def test_perfect_prediction(self) -> None:
        pairs = [("a", "a")] * 5 + [("b", "b")] * 5
        assert weighted_f1(pairs) == pytest.approx(1.0)

    def test_single_label_all_correct(self) -> None:
        assert weighted_f1([("a", "a")] * 5) == pytest.approx(1.0)

    def test_weighted_by_support(self) -> None:
        """3 条 a 全对、1 条 b 被判成 a：

        a 类 support=3, predicted=4, tp=3 → P=0.75, R=1.0 → F1=6/7
        b 类 support=1, predicted=0 → F1=0
        weighted = (6/7 * 3 + 0 * 1) / 4 = 9/14 ≈ 0.642857

        注意 a 类的 precision 也被拖低了 —— 那一条错判同时是 a 的假阳性。
        """
        pairs = [("a", "a")] * 3 + [("a", "b")]
        assert weighted_f1(pairs) == pytest.approx(9 / 14)

    def test_empty_is_zero(self) -> None:
        assert weighted_f1([]) == 0.0

    def test_missing_prediction_only_hurts_the_true_label(self) -> None:
        """missing 不在 gold 标签集里，不产生自己的 F1，只让真实标签少一个 TP。"""
        pairs = [("a", "a"), (MISSING_LABEL, "b")]
        # a: P=1, R=1 → F1=1；b: P=0, R=0 → F1=0 → (1*1 + 0*1)/2 = 0.5
        assert weighted_f1(pairs) == pytest.approx(0.5)


class TestMacroF1:
    def test_perfect_prediction(self) -> None:
        pairs = [("a", "a")] * 5 + [("b", "b")] * 5
        assert macro_f1(pairs) == pytest.approx(1.0)

    def test_unweighted_average(self) -> None:
        """同样 3 条 a 全对、1 条 b 判错：macro = (6/7 + 0)/2 = 3/7 ≈ 0.428571。

        与 weighted 的 0.642857 形成对照 —— 这正是两个指标要同时看的原因：
        少数类被完全忽略时 weighted 仍然看起来不错。
        """
        pairs = [("a", "a")] * 3 + [("a", "b")]
        assert macro_f1(pairs) == pytest.approx(3 / 7)

    def test_empty_is_zero(self) -> None:
        assert macro_f1([]) == 0.0


class TestMcc:
    def test_perfect_prediction(self) -> None:
        """每类至少 3 条 —— 各类只有 1 条时分母为 0，MCC 无定义。"""
        pairs = [("a", "a")] * 3 + [("b", "b")] * 3
        assert mcc(pairs) == pytest.approx(1.0)

    def test_all_wrong_gives_minus_one(self) -> None:
        pairs = [("b", "a"), ("a", "b")] * 3
        assert mcc(pairs) == pytest.approx(-1.0)

    def test_single_class_degenerate_is_zero(self) -> None:
        """所有预测都是同一类时 MCC 无定义，sklearn 返回 0.0。"""
        assert mcc([("a", "a")] * 4) == 0.0

    def test_one_sample_per_class_is_still_defined(self) -> None:
        """2×2 单位矩阵有非零边际，cov_ypyp = 4-2 = 2，MCC = 1.0。"""
        assert mcc([("a", "a"), ("b", "b")]) == pytest.approx(1.0)

    def test_empty_is_zero(self) -> None:
        assert mcc([]) == 0.0

    def test_missing_forms_its_own_category(self) -> None:
        """missing 自成一类参与相关系数，而不是被当作「全错」。"""
        perfect = mcc([("a", "a")] * 3 + [("b", "b")] * 3)
        with_missing = mcc([("a", "a")] * 3 + [(MISSING_LABEL, "b")] * 3)
        assert perfect == pytest.approx(1.0)
        assert 0.0 < with_missing < 1.0

    def test_known_value(self) -> None:
        """手算校验 2×2 混淆矩阵 [[3,1],[2,2]]（行=真实，列=预测）。

        row_sums=[4,4]  col_sums=[5,3]  total=8  n_correct=5
        cov_ytyp = 5*8 - (4*5 + 4*3) = 40 - 32 = 8
        cov_ypyp = 64 - (25 + 9) = 30
        cov_ytyt = 64 - (16 + 16) = 32
        mcc = 8 / sqrt(30 * 32)
        """
        pairs = [("a", "a")] * 3 + [("b", "a")] + [("a", "b")] * 2 + [("b", "b")] * 2
        assert mcc(pairs) == pytest.approx(8 / math.sqrt(960))


class TestCorpusMetricRegistry:
    def test_all_three_registered(self) -> None:
        assert set(CORPUS_METRICS) == {"weighted_f1", "macro_f1", "mcc"}

    def test_aggregate_only_named(self) -> None:
        values = aggregate_corpus(["mcc"], [Extracted("a", True, "a")])
        assert set(values) == {"mcc"}

    def test_aggregate_ignores_unknown_name(self) -> None:
        assert aggregate_corpus(["bleu"], []) == {}

    def test_all_return_zero_on_empty(self) -> None:
        for name, fn in CORPUS_METRICS.items():
            assert fn([]) == 0.0, name


# ── 从结果行收集 ──────────────────────────────────────────────


class TestCollect:
    def test_only_done_rows(self) -> None:
        rows = [
            result_row(extracted={"label": "a", "matched": True, "gold": "a"}),
            result_row("failed", extracted={"label": "b", "matched": True, "gold": "b"}),
        ]
        assert collect_pairs(collect_extractions(rows)) == [("a", "a")]

    def test_missing_extracted_column_is_skipped(self) -> None:
        rows = [result_row(), result_row(extracted="garbage")]
        assert collect_extractions(rows) == []

    def test_pairs_exclude_rows_without_gold(self) -> None:
        rows = [
            result_row(extracted={"label": "a", "matched": True, "gold": "a"}),
            result_row(extracted={"label": "b", "matched": False}),
        ]
        assert collect_pairs(collect_extractions(rows)) == [("a", "a")]

    def test_missing_rate(self) -> None:
        extractions = [
            Extracted("a", True, "a"),
            Extracted(MISSING_LABEL, False, "b"),
            Extracted("a", True, "a"),
            Extracted(MISSING_LABEL, False, "b"),
        ]
        assert missing_rate(extractions) == pytest.approx(0.5)

    def test_missing_rate_of_empty_is_zero(self) -> None:
        assert missing_rate([]) == 0.0

    def test_reads_json_text_column(self) -> None:
        """数据库里存的是 TEXT，不是 dict —— 这一条路径不通语料级指标就永远是空的。"""
        rows = [result_row(extracted='{"label": "a", "matched": true, "gold": "a"}')]
        assert collect_pairs(collect_extractions(rows)) == [("a", "a")]

    def test_reads_aiosqlite_style_rows(self) -> None:
        class Row(dict):
            def keys(self):  # noqa: D102
                return super().keys()

        rows = [Row(status="done", extracted='{"label": "a", "matched": true, "gold": "a"}')]
        assert collect_pairs(collect_extractions(rows)) == [("a", "a")]

    def test_corrupt_json_text_is_skipped(self) -> None:
        rows = [result_row(extracted="{不是 json")]
        assert collect_extractions(rows) == []
