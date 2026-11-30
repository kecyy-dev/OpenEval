"""metrics.py 测试：注册表、聚合方式与报告汇总。"""

from __future__ import annotations

import json

import pytest
from evaluator.datasets import Sample
from evaluator.metrics import (
    AGGREGATION_METHODS,
    DEFAULT_METRICS,
    METRICS,
    MetricError,
    ScoreAggregation,
    UnknownMetricError,
    combine,
    contains,
    exact_match,
    extract_number,
    normalize,
    number_match,
    parse_aggregation,
    resolve,
    split_by_scope,
    stderr,
    summarize,
)


def sample() -> Sample:
    return Sample(idx=0, question="1+1=?", reference="2", metadata={})


# ── 归一化 ───────────────────────────────────────────────


class TestNormalize:
    def test_collapses_whitespace(self) -> None:
        assert normalize("  a \n\t b  ") == "a b"

    def test_case_folds(self) -> None:
        assert normalize("Beijing") == "beijing"

    def test_keeps_inner_content(self) -> None:
        assert normalize("a  b") == "a b"


# ── 三个内置指标 ──────────────────────────────────────────


class TestExactMatch:
    @pytest.mark.parametrize(
        ("prediction", "reference", "expected"),
        [
            ("2", "2", 1.0),
            ("  2  ", "2", 1.0),
            ("2\n", "2", 1.0),
            ("BEIJING", "beijing", 1.0),
            ("a  b", "a b", 1.0),
            ("3", "2", 0.0),
            ("2x", "2", 0.0),
            ("", "2", 0.0),
        ],
    )
    def test_cases(self, prediction: str, reference: str, expected: float) -> None:
        assert exact_match(prediction, reference, sample()) == expected

    def test_both_empty_is_a_match(self) -> None:
        assert exact_match("", "", sample()) == 1.0


class TestContains:
    @pytest.mark.parametrize(
        ("prediction", "reference", "expected"),
        [
            ("答案是北京", "北京", 1.0),
            ("BEIJING 是中国首都", "beijing", 1.0),
            ("北京\n北京市", "北京", 1.0),
            ("上海", "北京", 0.0),
            ("北", "北京", 0.0),
        ],
    )
    def test_cases(self, prediction: str, reference: str, expected: float) -> None:
        assert contains(prediction, reference, sample()) == expected

    def test_empty_reference_never_matches(self) -> None:
        """空参考答案被任何输出包含，判1.0 会让"模型啥都没说"得满分。"""
        assert contains("随便什么", "", sample()) == 0.0


class TestExtractNumber:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("答案是 42", "42"),
            ("1,234 个", "1234"),
            ("-7", "-7"),
            ("3.50", "3.5"),
            (".5", "0.5"),
            ("答案：2.0", "2"),
            ("没有数字", None),
            ("", None),
        ],
    )
    def test_cases(self, text: str, expected: str | None) -> None:
        assert extract_number(text) == expected

    def test_takes_the_first_number(self) -> None:
        assert extract_number("3 加 4 等于 7") == "3"

    def test_narrow_no_break_space_is_a_separator_not_a_digit(self) -> None:
        """NBSP 归一成空格而非删除：删掉会把"1 220"拼成"1220"，凭空造出数字。"""
        assert extract_number("共 1\u00a0220") == "1"

    def test_number_after_narrow_no_break_space(self) -> None:
        assert extract_number("答案：\u00a042") == "42"


class TestNumberMatch:
    @pytest.mark.parametrize(
        ("prediction", "reference", "expected"),
        [
            ("答案是 42", "42", 1.0),
            ("答案：2", "2.0", 1.0),
            ("1,234", "1234", 1.0),
            ("共 5 个苹果", "5 个", 1.0),
            ("答案是 41", "42", 0.0),
            ("不知道", "42", 0.0),
            ("42", "没有数字", 0.0),
        ],
    )
    def test_cases(self, prediction: str, reference: str, expected: float) -> None:
        assert number_match(prediction, reference, sample()) == expected


# ── 注册表 ───────────────────────────────────────────────


class TestRegistry:
    def test_builtin_names_match_documentation(self) -> None:
        assert set(METRICS) == {
            "mapfin_acc",
            "mapfin_choice_match",
            "cosine_sim",
            "exact_match",
            "contains",
            "number_match",
            "norm_exact",
            "token_f1",
            "match_correct",
            "choice_match",
            "weighted_f1",
            "macro_f1",
            "mcc",
        }

    def test_scope_split(self) -> None:
        sample_names, corpus_names = split_by_scope(list(METRICS.values()))
        assert {metric.name for metric in sample_names} == {
            "mapfin_acc",
            "mapfin_choice_match",
            "cosine_sim",
            "exact_match",
            "contains",
            "number_match",
            "norm_exact",
            "token_f1",
            "match_correct",
            "choice_match",
        }
        assert {metric.name for metric in corpus_names} == {
            "weighted_f1",
            "macro_f1",
            "mcc",
        }

    def test_corpus_metrics_need_a_full_confusion_matrix(self) -> None:
        """语料级指标不能被当成逐样本指标调用 —— 两者的签名不同。"""
        for name in ("weighted_f1", "macro_f1", "mcc"):
            assert METRICS[name].is_corpus

    def test_default_metric_is_registered(self) -> None:
        assert set(DEFAULT_METRICS) <= set(METRICS)

    def test_resolve_preserves_order_and_dedupes(self) -> None:
        names = [metric.name for metric in resolve(["contains", "exact_match", "contains"])]
        assert names == ["contains", "exact_match"]

    def test_resolve_rejects_unknown(self) -> None:
        with pytest.raises(UnknownMetricError, match="bleu"):
            resolve(["bleu"])

    def test_resolve_rejects_empty(self) -> None:
        with pytest.raises(MetricError, match="至少"):
            resolve([])

    def test_every_metric_has_description(self) -> None:
        assert all(metric.description for metric in METRICS.values())

    def test_every_metric_serializes(self) -> None:
        for metric in METRICS.values():
            payload = metric.to_json()
            assert set(payload) == {"name", "description", "scope", "higher_is_better"}


# ── 聚合方式 ──────────────────────────────────────────────


class TestParseAggregation:
    def test_default(self) -> None:
        assert parse_aggregation(None) == ScoreAggregation(method="mean", weights={})

    def test_mean(self) -> None:
        assert parse_aggregation({"method": "mean"}).method == "mean"

    def test_weighted(self) -> None:
        spec = parse_aggregation({"method": "weighted", "weights": {"exact_match": 0.7}})
        assert spec.weights == {"exact_match": 0.7}

    def test_unknown_method_rejected(self) -> None:
        with pytest.raises(MetricError, match="未知聚合方式"):
            parse_aggregation({"method": "median"})

    def test_weighted_requires_weights(self) -> None:
        with pytest.raises(MetricError, match="非空 weights"):
            parse_aggregation({"method": "weighted"})

    def test_weighted_rejects_unknown_metric(self) -> None:
        with pytest.raises(MetricError, match="未知指标"):
            parse_aggregation({"method": "weighted", "weights": {"bleu": 1.0}})

    def test_negative_weight_rejected(self) -> None:
        with pytest.raises(MetricError, match="不能为负"):
            parse_aggregation({"method": "weighted", "weights": {"exact_match": -1.0}})

    def test_zero_total_weight_rejected(self) -> None:
        with pytest.raises(MetricError, match="权重之和"):
            parse_aggregation({"method": "weighted", "weights": {"exact_match": 0.0}})

    def test_weights_rejected_for_mean(self) -> None:
        with pytest.raises(MetricError, match="不接受 weights"):
            parse_aggregation({"method": "mean", "weights": {"exact_match": 1.0}})

    def test_non_dict_weights_rejected(self) -> None:
        with pytest.raises(MetricError, match="必须是"):
            parse_aggregation({"method": "weighted", "weights": [1.0]})

    def test_all_methods_are_documented(self) -> None:
        assert AGGREGATION_METHODS == {"mean", "first", "weighted"}


class TestCombine:
    def test_mean(self) -> None:
        spec = parse_aggregation({"method": "mean"})
        assert combine({"exact_match": 1.0, "contains": 0.0}, spec) == 0.5

    def test_mean_ignores_missing(self) -> None:
        spec = parse_aggregation({"method": "mean"})
        assert combine({"exact_match": 1.0}, spec) == 1.0

    def test_first_takes_first_available_in_order(self) -> None:
        spec = parse_aggregation({"method": "first"})
        assert combine({"exact_match": 1.0, "contains": 0.0}, spec) == 1.0

    def test_first_skips_none(self) -> None:
        spec = ScoreAggregation(method="first")
        assert combine({"exact_match": None, "contains": 0.0}, spec) == 0.0

    def test_weighted(self) -> None:
        spec = parse_aggregation(
            {"method": "weighted", "weights": {"exact_match": 0.75, "contains": 0.25}}
        )
        assert combine({"exact_match": 1.0, "contains": 0.0}, spec) == pytest.approx(0.75)

    def test_weighted_normalises_by_available_weight(self) -> None:
        """某指标没出分时，按剩余指标重新归一，而不是让总分被稀释。"""
        spec = parse_aggregation(
            {"method": "weighted", "weights": {"exact_match": 0.75, "contains": 0.25}}
        )
        assert combine({"exact_match": 1.0, "contains": None}, spec) == 1.0

    def test_weighted_without_overlap_raises(self) -> None:
        spec = parse_aggregation({"method": "weighted", "weights": {"contains": 1.0}})
        with pytest.raises(MetricError, match="权重之和为 0"):
            combine({"exact_match": 1.0}, spec)

    def test_all_none_returns_none(self) -> None:
        spec = parse_aggregation({"method": "mean"})
        assert combine({"exact_match": None}, spec) is None

    def test_empty_scores_returns_none(self) -> None:
        assert combine({}, parse_aggregation(None)) is None


class TestStderr:
    def test_none_for_single_sample(self) -> None:
        assert stderr([1.0]) is None

    def test_none_for_empty(self) -> None:
        assert stderr([]) is None

    def test_zero_for_identical_values(self) -> None:
        assert stderr([0.5, 0.5, 0.5]) == 0.0

    def test_known_value(self) -> None:
        # 样本方差 = 0.5，标准误 = sqrt(0.5 / 2) = 0.5
        assert stderr([0.0, 1.0]) == pytest.approx(0.5)


# ── 报告汇总 ──────────────────────────────────────────────


def row(status: str, score: float | None = None, scores: dict | None = None) -> dict:
    return {
        "status": status,
        "score": score,
        "scores": json.dumps(scores, ensure_ascii=False) if scores is not None else None,
    }


class TestSummarize:
    def test_basic_report(self) -> None:
        report = summarize(
            [
                row("done", 1.0, {"exact_match": 1.0, "contains": 1.0}),
                row("done", 0.0, {"exact_match": 0.0, "contains": 1.0}),
                row("done", 1.0, {"exact_match": 1.0, "contains": 0.0}),
            ],
            ["exact_match", "contains"],
            parse_aggregation({"method": "mean"}),
        )
        assert report["n_total"] == 3
        assert report["n_scored"] == 3
        assert report["per_metric"]["exact_match"]["mean"] == pytest.approx(2 / 3)
        assert report["per_metric"]["contains"]["mean"] == pytest.approx(2 / 3)
        assert report["final"]["score"] == pytest.approx(2 / 3)
        # 样本方差 = 1/3，标准误 = sqrt(1/3 / 3) = 1/3
        assert report["final"]["stderr"] == pytest.approx(1 / 3)
        assert report["metrics"] == ["exact_match", "contains"]

    def test_failed_and_skipped_are_counted_but_not_scored(self) -> None:
        report = summarize(
            [
                row("done", 1.0, {"exact_match": 1.0}),
                row("failed"),
                row("skipped"),
            ],
            ["exact_match"],
            parse_aggregation(None),
        )
        assert report["n_total"] == 3
        assert report["n_scored"] == 1
        assert report["n_failed"] == 1
        assert report["n_skipped"] == 1
        assert report["final"]["score"] == 1.0

    def test_all_failed_yields_zero_score_not_crash(self) -> None:
        report = summarize([row("failed"), row("failed")], ["exact_match"], parse_aggregation(None))
        assert report["n_scored"] == 0
        assert report["final"] == {"score": 0.0, "stderr": None, "n": 0}
        assert report["per_metric"]["exact_match"]["mean"] == 0.0

    def test_empty_results(self) -> None:
        report = summarize([], ["exact_match"], parse_aggregation(None))
        assert report["n_total"] == 0
        assert report["final"]["n"] == 0

    def test_stderr_is_none_for_single_scored_sample(self) -> None:
        report = summarize(
            [row("done", 1.0, {"exact_match": 1.0})], ["exact_match"], parse_aggregation(None)
        )
        assert report["final"]["stderr"] is None

    def test_partial_metric_scores_still_count_final(self) -> None:
        """只算出contains 时，该样本仍算已评分，final 用已存的 score。"""
        report = summarize(
            [row("done", 1.0, {"contains": 1.0})],
            ["exact_match", "contains"],
            parse_aggregation({"method": "first"}),
        )
        assert report["n_scored"] == 1
        assert report["per_metric"]["exact_match"]["n"] == 0
        assert report["per_metric"]["contains"]["mean"] == 1.0

    def test_legacy_row_without_scores_column(self) -> None:
        """v1 的历史结果没有 scores 列，汇总不能因此崩。"""
        report = summarize(
            [{"status": "done", "score": 1.0}],
            ["exact_match"],
            parse_aggregation(None),
        )
        assert report["final"]["score"] == 1.0
        assert report["per_metric"]["exact_match"]["n"] == 0

    def test_corrupt_scores_column_is_ignored(self) -> None:
        report = summarize(
            [{"status": "done", "score": 0.5, "scores": "not json"}],
            ["exact_match"],
            parse_aggregation(None),
        )
        assert report["final"]["score"] == 0.5

    def test_aggregation_is_echoed_for_display(self) -> None:
        spec = parse_aggregation({"method": "weighted", "weights": {"contains": 0.4}})
        report = summarize([row("done", 1.0, {"contains": 1.0})], ["contains"], spec)
        assert report["aggregation"] == {"method": "weighted", "weights": {"contains": 0.4}}

    def test_accepts_aiosqlite_style_rows(self) -> None:
        """汇总同时要能吃 sqlite3.Row（仓储层直接给行）。"""

        class FakeRow(dict):
            def keys(self_inner):  # noqa: N805
                return dict.keys(self_inner)

        report = summarize(
            [FakeRow(status="done", score=1.0, scores='{"exact_match": 1.0}')],
            ["exact_match"],
            parse_aggregation(None),
        )
        assert report["per_metric"]["exact_match"]["mean"] == 1.0

    def test_unknown_metric_name_raises(self) -> None:
        with pytest.raises(UnknownMetricError):
            summarize([row("done", 1.0, {"bleu": 1.0})], ["bleu"], parse_aggregation(None))
