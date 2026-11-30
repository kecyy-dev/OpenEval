"""数据集规范化的测试。

约定（见 docs/testing.md）：全部用 ``tmp_path`` 造数据，不依赖仓库里的真实
数据集。真实 MapFinBen 数据的全量比对是开发期一次性验收，不进测试套件 ——
``reference/`` 不入库，测试依赖它等于依赖一个随时可能不在的目录。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from evaluator.datasets import DatasetError, DatasetTooLargeError, load_dataset
from evaluator.normalize import (
    ChoicesStrategy,
    FieldMapping,
    NormalizeError,
    NormalizeRequest,
    ProfileError,
    apply_mapping,
    default_mapping,
    default_request,
    discover_reference_files,
    get_profile,
    letter_choices,
    load_vocab,
    normalize,
    profile_catalog,
    read_source,
    validate_only,
)
from evaluator.normalize.choices import (
    GREEK_UPPERCASE,
    build_resolver,
    find_gold,
    harvest_table,
    instruction_prefix,
    normalize_letter,
)
from evaluator.normalize.mapping import dig

# ── 造数据辅助 ────────────────────────────────────────────────


def write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def read_output(dataset_dir: Path, dataset_id: str) -> list[dict]:
    text = (dataset_dir / f"{dataset_id}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def sharegpt(identifier: str, question: str, answer: str, text: str = "") -> dict:
    """CroFinBen / MapFinBen train 集的形状。"""
    return {
        "id": identifier,
        "conversations": [
            {"from": "human", "value": question},
            {"from": "agent", "value": answer},
        ],
        "text": text,
        "label": answer,
    }


def classification(
    identifier: str,
    query: str,
    text: str,
    answer: str,
    choices: list[str],
    gold: int | None = None,
) -> dict:
    """MapFinBen valid/test 的形状（已规范化）。"""
    return {
        "id": identifier,
        "query": query,
        "answer": answer,
        "text": text,
        "choices": choices,
        "gold": choices.index(answer) if gold is None and answer in choices else gold,
    }


def request_for(source: Path, dataset_dir: Path, **kwargs) -> NormalizeRequest:
    payload = {
        "source": source,
        "output_name": "out",
        "dataset_dir": dataset_dir,
        "profile_id": "mapfin_AS",
    }
    payload.update(kwargs)
    return NormalizeRequest(**payload)


# ── sources ───────────────────────────────────────────────────


class TestReadSource:
    def test_reads_json_array(self, tmp_path: Path) -> None:
        path = write_json(tmp_path / "a.json", [{"q": 1}, {"q": 2}])
        source = read_source(path)
        assert len(source) == 2
        assert source.records[1].index == 1
        assert source.records[1].data == {"q": 2}

    def test_reads_jsonl_skipping_blank_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "a.jsonl"
        path.write_text('{"q": 1}\n\n  \n{"q": 2}\n', encoding="utf-8")
        assert len(read_source(path)) == 2

    @pytest.mark.parametrize("key", ["data", "train", "valid", "test"])
    def test_reads_object_wrapper(self, tmp_path: Path, key: str) -> None:
        path = write_json(tmp_path / "a.json", {key: [{"q": 1}], "other": "x"})
        assert len(read_source(path)) == 1

    def test_rejects_object_without_samples(self, tmp_path: Path) -> None:
        path = write_json(tmp_path / "a.json", {"foo": 1})
        with pytest.raises(DatasetError, match="都没有样本数组"):
            read_source(path)

    def test_rejects_non_object_row_with_position(self, tmp_path: Path) -> None:
        path = write_json(tmp_path / "a.json", [{"q": 1}, "不是对象"])
        with pytest.raises(DatasetError, match=r"第 2 条不是 JSON 对象"):
            read_source(path)

    def test_reports_line_number_for_bad_json(self, tmp_path: Path) -> None:
        path = tmp_path / "a.jsonl"
        path.write_text('{"q": 1}\n{oops}\n', encoding="utf-8")
        with pytest.raises(DatasetError, match=r"第 2 行：非法 JSON"):
            read_source(path)

    def test_rejects_unsupported_suffix(self, tmp_path: Path) -> None:
        path = write_json(tmp_path / "a.csv", [])
        with pytest.raises(DatasetError, match="不支持的源文件类型"):
            read_source(path)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="源文件不存在"):
            read_source(tmp_path / "nope.json")

    def test_limit_truncates_and_flags(self, tmp_path: Path) -> None:
        path = write_json(tmp_path / "a.json", [{"q": i} for i in range(10)])
        source = read_source(path, limit=3)
        assert len(source) == 3
        assert source.truncated is True

    def test_limit_above_length_does_not_flag(self, tmp_path: Path) -> None:
        path = write_json(tmp_path / "a.json", [{"q": 1}])
        source = read_source(path, limit=50)
        assert source.truncated is False


# ── mapping ───────────────────────────────────────────────────


class TestDig:
    def test_plain_and_missing(self) -> None:
        assert dig({"a": 1}, "a") == 1
        assert dig({"a": 1}, "b") is not None  # MISSING 哨兵，不是 None

    def test_nested_path(self) -> None:
        assert dig({"a": {"b": {"c": 7}}}, "a.b.c") == 7

    def test_array_scan_by_role(self) -> None:
        record = {"turns": [{"from": "human", "value": "问"}, {"from": "agent", "value": "答"}]}
        assert dig(record, "turns[human].value") == "问"
        assert dig(record, "turns[agent].value") == "答"
        assert dig(record, "turns[system].value") is not None  # MISSING

    def test_array_scan_without_tail_returns_element(self) -> None:
        record = {"turns": [{"from": "human", "value": "问"}]}
        assert dig(record, "turns[human]") == {"from": "human", "value": "问"}


class TestDefaultMapping:
    def test_prefers_conversation_over_bare_text(self) -> None:
        """MapFinBen train 同时有 text 与 conversations —— 必须取后者，否则丢指令。"""
        record = sharegpt("x", "指令 + 问题", "答案", text="裸文本")
        mapped = apply_mapping(
            record, default_mapping(), index=0, id_prefix="p", location="t.json"
        )
        assert mapped.query == "指令 + 问题"
        assert mapped.text == "裸文本"

    def test_drops_conversations_from_extra(self) -> None:
        record = sharegpt("x", "问", "答")
        mapped = apply_mapping(
            record, default_mapping(), index=0, id_prefix="p", location="t.json"
        )
        assert "conversations" not in mapped.extra
        assert mapped.extra == {}

    def test_reads_query_first_when_both_present(self) -> None:
        record = classification("x", "指令+问题", "裸文本", "B", ["A", "B"])
        mapped = apply_mapping(
            record, default_mapping(), index=0, id_prefix="p", location="t.json"
        )
        assert mapped.query == "指令+问题"
        assert mapped.text == "裸文本"

    def test_missing_query_names_attempted_keys(self) -> None:
        with pytest.raises(DatasetError, match="缺少输入字段"):
            apply_mapping(
                {"foo": 1}, default_mapping(), index=3, id_prefix="p", location="t.json"
            )

    def test_missing_answer_names_attempted_keys(self) -> None:
        with pytest.raises(DatasetError, match="缺少参考答案字段"):
            apply_mapping(
                {"question": "问"},
                default_mapping(),
                index=0,
                id_prefix="p",
                location="t.json",
            )

    def test_synthesizes_id_when_absent(self) -> None:
        mapped = apply_mapping(
            {"question": "问", "answer": "答"},
            default_mapping(),
            index=7,
            id_prefix="ds",
            location="t.json",
        )
        assert mapped.id == "ds-7"

    def test_coerces_numeric_answer(self) -> None:
        mapped = apply_mapping(
            {"question": "问", "answer": 42},
            default_mapping(),
            index=0,
            id_prefix="p",
            location="t.json",
        )
        assert mapped.answer == "42"

    def test_container_field_counts_as_missing(self) -> None:
        with pytest.raises(DatasetError, match="缺少输入字段"):
            apply_mapping(
                {"question": ["列表不是文本"], "answer": "答"},
                default_mapping(),
                index=0,
                id_prefix="p",
                location="t.json",
            )

    def test_custom_mapping_overrides(self) -> None:
        mapping = FieldMapping(query=("instruction",), answer=("output",), text=("passage",))
        mapped = apply_mapping(
            {"instruction": "问", "output": "答", "passage": "材料"},
            mapping,
            index=0,
            id_prefix="p",
            location="t.json",
        )
        assert (mapped.query, mapped.answer, mapped.text) == ("问", "答", "材料")


# ── choices ───────────────────────────────────────────────────


class TestInstructionPrefix:
    def test_splits_at_text_position(self) -> None:
        assert instruction_prefix("指令： 问题？", "问题？") == "指令： "

    def test_falls_back_when_text_absent(self) -> None:
        prefix = instruction_prefix("x" * 500, "")
        assert len(prefix) == 120

    def test_falls_back_when_text_not_in_query(self) -> None:
        prefix = instruction_prefix("abc", "完全不同的文本")
        assert prefix == "abc"


class TestLetterChoices:
    def test_plain_letters(self) -> None:
        assert letter_choices("Q:问题?,CHOICES: A: 甲,B: 乙,C: 丙") == ("A", "B", "C")

    def test_parenthesis_markers(self) -> None:
        assert letter_choices("Πιθανές απαντήσεις:A) 一 B) 二") == ("A", "B")

    def test_greek_lookalike_is_normalized(self) -> None:
        """MapFinAS 的希腊语样本把第 5 个选项写成希腊 Epsilon（U+0395）。"""
        epsilon = "Ε"
        text = f"A: 一 B: 二 C: 三 D: 四 {epsilon}: 五"
        assert letter_choices(text) == ("A", "B", "C", "D", "E")

    def test_greek_option_letters_accepted_by_position(self) -> None:
        """纯希腊字母当选项标签时，按希腊表序号认。"""
        letters = "ΑΒΓΔΕ"
        text = "Πιθανές απαντήσεις:" + " ".join(
            f"{letter}) 选项{index}" for index, letter in enumerate(letters, start=1)
        )
        assert letter_choices(text) == ("A", "B", "C", "D", "E")

    def test_greek_gap_stops_the_walk(self) -> None:
        """缺了一个序号就该停，而不是猜。"""
        text = "Α) 一 Β) 二 Ε) 五"
        assert letter_choices(text) == ("A", "B")

    def test_greek_digraph_numbering_stops_the_walk(self) -> None:
        """希腊语第 26 项写作两个字母（ΣΤ），连续性检查必须在那里停下。"""
        text = "Α) 一 Β) 二 Γ) 三 Δ) 四 Ε) 五 ΣΤ) 二十六"
        assert letter_choices(text) == ("A", "B", "C", "D", "E")

    def test_question_marker_does_not_start_the_walk(self) -> None:
        assert letter_choices("Q:问题?,A: 甲,B: 乙") == ("A", "B")

    def test_abbreviation_before_first_marker_ignored(self) -> None:
        assert letter_choices("Z.Z. 与 S.A. 的问题 A: 甲 B: 乙") == ("A", "B")

    def test_stops_at_gap(self) -> None:
        """中间缺一个字母就停 —— 宁可短，不可猜。"""
        assert letter_choices("A: 甲 B: 乙 D: 丁") == ("A", "B")

    def test_requires_at_least_two_letters(self) -> None:
        """只认出一个 A，多半是把 ``S.A.`` 缩写当成了选项。"""
        assert letter_choices("S.A. de C.V.") == ()
        assert letter_choices("A: 甲 C: 丙") == ()

    def test_empty_without_markers(self) -> None:
        assert letter_choices("没有任何标记的文本") == ()

    def test_normalize_letter_folds_by_greek_position(self) -> None:
        assert normalize_letter("Α") == "A"  # Α
        assert normalize_letter("Ε") == "E"  # Ε
        assert normalize_letter("Ω") == "X"  # Ω 希腊表第 24 位
        assert normalize_letter("A") == "A"
        # 非希腊字符原样返回
        assert normalize_letter("中") == "中"
        # 希腊表里的每个字母都折到对应的拉丁序号上
        for index, letter in enumerate(GREEK_UPPERCASE):
            assert normalize_letter(letter) == chr(ord("A") + index)


class TestFindGold:
    def test_exact(self) -> None:
        assert find_gold(("A", "B"), "B") == (1, False)

    def test_case_insensitive_fallback(self) -> None:
        assert find_gold(("Positive", "Negative"), "positive") == (0, False)

    def test_reports_answer_outside(self) -> None:
        assert find_gold(("A", "B"), "C") == (None, True)

    def test_ambiguous_case_match_is_not_guessed(self) -> None:
        """两个选项只差大小写时，映射到哪个都会算错 —— 报出来而不是猜。"""
        assert find_gold(("pos", "POS"), "Pos") == (None, True)


class TestHarvestTable:
    def test_builds_prefix_table(self) -> None:
        table, conflicts, count = harvest_table(
            [
                ("指令 甲\n问题一", "问题一", ("A", "B")),
                ("指令 甲\n问题二", "问题二", ("A", "B")),
            ]
        )
        assert table == {"指令 甲\n": ("A", "B")}
        assert conflicts == []
        assert count == 1

    def test_conflicting_prefix_is_dropped_not_voted(self) -> None:
        """前缀不再能当键时就整个排除，而不是取众数。"""
        table, conflicts, _count = harvest_table(
            [
                ("同一指令\n问题一", "问题一", ("A", "B", "C", "D")),
                ("同一指令\n问题一", "问题一", ("A", "B", "C", "D")),
                ("同一指令\n问题二", "问题二", ("A", "B")),
            ]
        )
        assert table == {}
        assert len(conflicts) == 1
        variants = conflicts[0]["variants"]
        assert [v["count"] for v in variants] == [2, 1]


class TestResolver:
    def test_strategy_precedence(self) -> None:
        resolver = build_resolver(
            harvest_from=[("指令\n甲\n问题", "问题", ("A", "B"))],
            vocab={"*": ("X", "Y", "Z")},
            letters=True,
        )
        # 前缀命中统计表，词表通配与字母推断都不该插手
        result = resolver.resolve("指令\n甲\n问题", "问题", "B")
        assert result.choices == ("A", "B")
        assert result.strategy is ChoicesStrategy.HARVEST
        # 前缀不命中时退到词表通配
        assert resolver.resolve("别的指令\n问题", "问题", "Y").choices == ("X", "Y", "Z")

    def test_vocab_beats_harvest_for_same_prefix(self) -> None:
        """人工给的词表优先于从数据里统计出来的。"""
        resolver = build_resolver(
            harvest_from=[("指令\n问题", "问题", ("A", "B"))],
            vocab={"指令\n": ("P", "Q")},
        )
        result = resolver.resolve("指令\n问题", "问题", "Q")
        assert result.choices == ("P", "Q")
        assert result.strategy is ChoicesStrategy.VOCAB

    def test_exact_vocab_beats_wildcard(self) -> None:
        resolver = build_resolver(vocab={"指令\n": ("P", "Q"), "*": ("X", "Y")})
        result = resolver.resolve("指令\n问题", "问题", "Q")
        assert result.choices == ("P", "Q")
        assert result.strategy is ChoicesStrategy.VOCAB

    def test_falls_back_to_letters_on_query_then_text(self) -> None:
        resolver = build_resolver(letters=True)
        result = resolver.resolve("问题?,A: 甲,B: 乙", "", "B")
        assert result.choices == ("A", "B")
        assert result.strategy is ChoicesStrategy.LETTERS
        assert resolver.resolve("无标记", "题面 A: 甲,B: 乙", "B").choices == ("A", "B")

    def test_empty_resolver_yields_nothing(self) -> None:
        result = build_resolver().resolve("q", "t", "a")
        assert result.choices is None and result.gold is None and result.strategy is None

    def test_answer_outside_choices_is_flagged(self) -> None:
        resolver = build_resolver(vocab={"*": ("A", "B")})
        result = resolver.resolve("q", "t", "Z")
        assert result.gold is None
        assert result.answer_outside_choices is True


class TestLoadVocab:
    def test_accepts_list_and_csv(self) -> None:
        table = load_vocab({"a": ["x", "y"], "b": "p, q"}, origin="v.json")
        assert table == {"a": ("x", "y"), "b": ("p", "q")}

    def test_rejects_non_dict(self) -> None:
        with pytest.raises(DatasetError, match="顶层必须是对象"):
            load_vocab([], origin="v.json")

    def test_rejects_empty_options(self) -> None:
        with pytest.raises(DatasetError, match="选项集为空"):
            load_vocab({"a": []}, origin="v.json")

    def test_rejects_bad_value_type(self) -> None:
        with pytest.raises(DatasetError, match="必须是字符串数组"):
            load_vocab({"a": [1, 2]}, origin="v.json")


# ── profiles ──────────────────────────────────────────────────


class TestProfiles:
    def test_all_five_mapfinben_tasks_present(self) -> None:
        assert set(profile_catalog_ids()) == {
            "mapfin_AS",
            "mapfin_SA",
            "mapfin_TC",
            "mapfin_QA",
            "mapfin_TS",
        }

    def test_unknown_profile(self) -> None:
        with pytest.raises(ProfileError, match="未知任务预设"):
            get_profile("mapfin_XX")

    def test_classification_task_score_is_four_metrics(self) -> None:
        profile = get_profile("mapfin_AS")
        assert profile.task_score_metrics == (
            "choice_match",
            "weighted_f1",
            "macro_f1",
            "mcc",
        )

    def test_qa_task_score_is_match_correct(self) -> None:
        assert get_profile("mapfin_QA").task_score_metrics == ("match_correct",)

    def test_ts_task_score_is_cosine(self) -> None:
        assert get_profile("mapfin_TS").task_score_metrics == ("cosine_sim",)

    def test_catalog_is_serializable(self) -> None:
        json.dumps(profile_catalog())


def profile_catalog_ids() -> list[str]:
    return [item["id"] for item in profile_catalog()]


# ── discover_reference_files ───────────────────────────────────


class TestDiscoverReference:
    def test_finds_sibling_splits(self, tmp_path: Path) -> None:
        write_json(tmp_path / "MapFinSA_train.json", [])
        write_json(tmp_path / "MapFinSA_valid.json", [])
        write_json(tmp_path / "MapFinSA_test.json", [])
        write_json(tmp_path / "Other_train.json", [])
        found = {p.name for p in discover_reference_files(tmp_path / "MapFinSA_train.json")}
        assert found == {"MapFinSA_valid.json", "MapFinSA_test.json"}

    def test_excludes_the_source_itself(self, tmp_path: Path) -> None:
        write_json(tmp_path / "d_valid.json", [])
        found = discover_reference_files(tmp_path / "d_valid.json")
        assert found == []


# ── 端到端 normalize ──────────────────────────────────────────


class TestNormalizeEndToEnd:
    def test_sharegpt_train_gets_choices_from_sibling(self, tmp_path: Path) -> None:
        source_dir = tmp_path / "src" / "MapFinSA"
        write_json(
            source_dir / "MapFinSA_valid.json",
            [
                classification("v0", "指令 甲\n文一", "文一", "甲", ["甲", "乙"]),
                classification("v1", "指令 甲\n文二", "文二", "乙", ["甲", "乙"]),
            ],
        )
        write_json(
            source_dir / "MapFinSA_train.json",
            [
                sharegpt("t0", "指令 甲\n文一", "甲", text="文一"),
                sharegpt("t1", "指令 甲\n文二", "乙", text="文二"),
            ],
        )
        out = tmp_path / "datasets"
        report = normalize(
            request_for(source_dir / "MapFinSA_train.json", out, profile_id="mapfin_SA")
        )

        assert report.ok is True
        assert report.n_written == 2
        assert report.choices.uncovered == 0
        assert report.choices.by_strategy == {"harvest": 2}
        rows = read_output(out, "out")
        assert [row["choices"] for row in rows] == [["甲", "乙"], ["甲", "乙"]]
        assert [row["gold"] for row in rows] == [0, 1]
        assert rows[0]["mapfin_task"] == "mapfin_SA"

    def test_output_is_loadable_by_runtime(self, tmp_path: Path) -> None:
        """产物必须能被 load_dataset 直接读回 —— 这是整套工具的硬契约。"""
        source = write_json(
            tmp_path / "src.json",
            [sharegpt("t0", "问题？", "答案"), sharegpt("t1", "问题二？", "答案二")],
        )
        out = tmp_path / "datasets"
        report = normalize(request_for(source, out))
        dataset = load_dataset(out, report.dataset_id)
        assert dataset.total == 2
        assert dataset.sample(0).question == "问题？"
        assert dataset.sample(0).reference == "答案"
        assert dataset.sample(0).metadata["mapfin_task"] == "mapfin_AS"

    def test_managed_columns_never_leak_from_source(self, tmp_path: Path) -> None:
        """没推导出来就不能沿用源数据自带的 choices —— 否则报告会说谎。

        源文件里只有部分记录带可用的 ``choices``（这里是类型不对的字符串），
        这些记录既进不了自采集表、也推导不出选项集，产物里就不该有这一列。
        """
        source = write_json(
            tmp_path / "src.json",
            [
                classification("ok", "指令甲\n问题一", "问题一", "A", ["A", "B"]),
                {
                    "id": "bad",
                    "query": "指令乙\n问题二",
                    "answer": "丙",
                    "text": "问题二",
                    "choices": "丙丁戊",  # 类型不对，推导不出来
                    "gold": 0,
                },
            ],
        )
        out = tmp_path / "datasets"
        report = normalize(
            request_for(source, out, auto_reference=False, profile_id="mapfin_TS")
        )
        rows = read_output(out, report.dataset_id)
        assert rows[0]["choices"] == ["A", "B"]
        assert "choices" not in rows[1]
        assert "gold" not in rows[1]

    def test_own_choices_win_over_siblings(self, tmp_path: Path) -> None:
        """源文件自带 choices 时只认自己：让同级文件投票会稀释掉准确数据。"""
        source_dir = tmp_path / "src"
        write_json(
            source_dir / "MapFinAS_test.json",
            [classification("t0", "指令\n问题", "问题", "A", ["A", "B", "C", "D"])],
        )
        source = write_json(
            source_dir / "MapFinAS_valid.json",
            [classification("v0", "指令\n问题", "问题", "A", ["A", "B"])],
        )
        out = tmp_path / "datasets"
        report = normalize(request_for(source, out, profile_id="mapfin_AS"))
        assert read_output(out, report.dataset_id)[0]["choices"] == ["A", "B"]

    def test_vocab_file_overrides_harvest(self, tmp_path: Path) -> None:
        source_dir = tmp_path / "src"
        write_json(
            source_dir / "MapFinAS_valid.json",
            [classification("v0", "指令\n问题", "问题", "A", ["A", "B"])],
        )
        source = write_json(
            source_dir / "MapFinAS_train.json",
            [sharegpt("t0", "指令\n问题", "甲", text="问题")],
        )
        vocab = write_json(tmp_path / "vocab.json", {"指令\n": ["甲", "乙", "丙"]})
        out = tmp_path / "datasets"
        report = normalize(
            request_for(
                source, out, profile_id="mapfin_AS", vocab_path=vocab
            )
        )
        rows = read_output(out, report.dataset_id)
        assert rows[0]["choices"] == ["甲", "乙", "丙"]
        assert rows[0]["gold"] == 0

    def test_gold_is_recomputed_and_mismatch_reported(self, tmp_path: Path) -> None:
        record = classification("c0", "指令\n问题", "问题", "C", ["A", "B", "C"])
        record["gold"] = 0  # 源数据自相矛盾
        source = write_json(tmp_path / "src.json", [record])
        out = tmp_path / "datasets"
        report = normalize(request_for(source, out))
        assert read_output(out, report.dataset_id)[0]["gold"] == 2
        assert report.choices.gold_recomputed == 1
        assert report.choices.gold_mismatch == 1
        assert any("源 gold=0" in item for item in report.mismatched_sample_ids)

    def test_answer_outside_choices_is_counted(self, tmp_path: Path) -> None:
        record = classification("c0", "指令\n问题", "问题", "Z", ["A", "B"])
        source = write_json(tmp_path / "src.json", [record])
        out = tmp_path / "datasets"
        report = normalize(request_for(source, out))
        assert report.choices.answer_outside_choices == 1
        assert read_output(out, report.dataset_id)[0].get("gold") is None

    def test_duplicate_ids_are_counted_and_warned(self, tmp_path: Path) -> None:
        source = write_json(
            tmp_path / "src.json",
            [
                classification("dup", "指令\n问题一", "问题一", "A", ["A", "B"]),
                classification("dup", "指令\n问题二", "问题二", "B", ["A", "B"]),
            ],
        )
        out = tmp_path / "datasets"
        report = normalize(request_for(source, out))
        assert report.choices.duplicate_ids == 1
        assert any("id 与前面的重复" in item for item in report.warnings)

    def test_bad_records_are_skipped_with_errors(self, tmp_path: Path) -> None:
        source = write_json(
            tmp_path / "src.json",
            [
                classification("g0", "指令\n问题", "问题", "A", ["A", "B"]),
                {"id": "g1", "nothing": "缺字段"},
            ],
        )
        out = tmp_path / "datasets"
        report = normalize(request_for(source, out))
        assert report.n_written == 1
        assert report.n_skipped == 1
        assert report.ok is False
        assert any("缺少输入字段" in item for item in report.errors)

    def test_all_records_bad_raises(self, tmp_path: Path) -> None:
        source = write_json(tmp_path / "src.json", [{"nothing": 1}])
        with pytest.raises(NormalizeError, match="没有产出任何样本"):
            normalize(request_for(source, tmp_path / "datasets"))

    def test_redundant_text_dropped_but_recoverable(self, tmp_path: Path) -> None:
        source = write_json(
            tmp_path / "src.json", [classification("c0", "指令：问题", "问题", "A", ["A", "B"])]
        )
        out = tmp_path / "datasets"
        normalize(request_for(source, out))
        rows = read_output(out, "out")
        assert "text" not in rows[0]
        assert rows[0]["query"] == "指令：问题"

    def test_text_kept_when_not_in_query(self, tmp_path: Path) -> None:
        source = write_json(
            tmp_path / "src.json", [classification("c0", "问：问题", "独立文本", "A", ["A", "B"])]
        )
        out = tmp_path / "datasets"
        normalize(request_for(source, out))
        assert read_output(out, "out")[0]["text"] == "独立文本"

    def test_keep_text_when_redundancy_drop_disabled(self, tmp_path: Path) -> None:
        source = write_json(
            tmp_path / "src.json", [classification("c0", "指令：问题", "问题", "A", ["A", "B"])]
        )
        out = tmp_path / "datasets"
        normalize(request_for(source, out, drop_redundant_text=False))
        assert read_output(out, "out")[0]["text"] == "问题"

    def test_refuses_overwrite_without_force(self, tmp_path: Path) -> None:
        source = write_json(
            tmp_path / "src.json", [classification("c0", "指令\n问题", "问题", "A", ["A", "B"])]
        )
        out = tmp_path / "datasets"
        normalize(request_for(source, out))
        with pytest.raises(NormalizeError, match="覆盖请显式加 force"):
            normalize(request_for(source, out))
        assert normalize(request_for(source, out, force=True)).n_written == 1

    def test_rejects_traversal_output_name(self, tmp_path: Path) -> None:
        source = write_json(
            tmp_path / "src.json", [classification("c0", "指令\n问题", "问题", "A", ["A", "B"])]
        )
        with pytest.raises(DatasetError, match="非法数据集 id"):
            normalize(request_for(source, tmp_path / "datasets", output_name="../evil"))

    def test_limit_marks_report_not_ok(self, tmp_path: Path) -> None:
        rows = [
            classification(f"c{i}", f"指令\n问题{i}", f"问题{i}", "A", ["A", "B"])
            for i in range(5)
        ]
        source = write_json(tmp_path / "src.json", rows)
        out = tmp_path / "datasets"
        report = normalize(request_for(source, out, limit=2))
        assert report.truncated is True
        assert report.ok is False
        assert any("limit 生效" in item for item in report.warnings)

    def test_oversize_output_is_rejected(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr("evaluator.normalize.build.MAX_DATASET_BYTES", 200)
        source = write_json(
            tmp_path / "src.json",
            [classification("c0", "指令\n" + "长" * 300, "问题", "A", ["A", "B"])],
        )
        out = tmp_path / "datasets"
        with pytest.raises(DatasetTooLargeError):
            normalize(request_for(source, out))
        assert not (out / "out.jsonl").exists()

    def test_qa_profile_skips_reference_scanning(self, tmp_path: Path) -> None:
        source_dir = tmp_path / "src"
        write_json(source_dir / "MapFinQA_valid.json", [{"query": "问", "answer": "答"}])
        source = write_json(source_dir / "MapFinQA_train.json", [{"query": "问", "answer": "答"}])
        out = tmp_path / "datasets"
        report = normalize(
            request_for(source, out, profile_id="mapfin_QA", auto_reference=True)
        )
        assert report.choices.covered == 0
        assert report.reference_files == ()

    def test_validate_only_writes_nothing(self, tmp_path: Path) -> None:
        source = write_json(
            tmp_path / "src.json", [classification("c0", "指令\n问题", "问题", "A", ["A", "B"])]
        )
        out = tmp_path / "datasets"
        report = validate_only(request_for(source, out))
        assert report.dry_run is True
        assert report.n_written == 1
        assert not out.exists()

    def test_no_choices_anywhere_warns_for_classification(self, tmp_path: Path) -> None:
        source = write_json(tmp_path / "src.json", [{"query": "问", "answer": "答"}])
        out = tmp_path / "datasets"
        report = normalize(request_for(source, out, auto_reference=False))
        assert report.choices.uncovered == 1
        assert any("未从任何来源采集到选项集" in item for item in report.warnings)

    def test_temporary_file_is_cleaned_up(self, tmp_path: Path) -> None:
        source = write_json(
            tmp_path / "src.json", [classification("c0", "指令\n问题", "问题", "A", ["A", "B"])]
        )
        out = tmp_path / "datasets"
        normalize(request_for(source, out))
        assert [p.name for p in out.iterdir()] == ["out.jsonl"]


# ── default_request ───────────────────────────────────────────


class TestDefaultRequest:
    @pytest.mark.parametrize(
        ("filename", "expected"),
        [
            ("MapFinAS_train.json", "mapfin_as_train"),
            ("mapfin_SA_test.json", "mapfin_sa_test"),
            ("MapFinTC_valid.json", "mapfin_tc_valid"),
            ("MapFinQA_train.json", "mapfin_qa_train"),
            ("MapFinTS-test.jsonl", "mapfin_ts_test"),
        ],
    )
    def test_guesses_profile_and_name(self, tmp_path: Path, filename: str, expected: str) -> None:
        request = default_request(tmp_path / filename, dataset_dir=tmp_path / "out")
        assert request.output_name == expected

    def test_guesses_profile_id(self, tmp_path: Path) -> None:
        assert (
            default_request(tmp_path / "MapFinTC_valid.json", dataset_dir=tmp_path).profile_id
            == "mapfin_TC"
        )

    def test_does_not_match_substring_accidentally(self, tmp_path: Path) -> None:
        """``dataset`` 里也有 ``as`` —— 不能因此把预设认成 mapfin_AS。"""
        request = default_request(tmp_path / "my_dataset.json", dataset_dir=tmp_path)
        assert request.profile_id == "mapfin_AS"
        assert request.output_name == "mapfin_as_my_dataset"

    def test_explicit_arguments_win(self, tmp_path: Path) -> None:
        request = default_request(
            tmp_path / "MapFinAS_train.json",
            dataset_dir=tmp_path,
            output_name="custom",
            profile_id="mapfin_TS",
        )
        assert (request.output_name, request.profile_id) == ("custom", "mapfin_TS")
