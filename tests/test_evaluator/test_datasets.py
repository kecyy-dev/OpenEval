"""datasets.py 测试。每个用例在 tmp_path 下自建数据集，不碰真实 data/datasets。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from evaluator.datasets import (
    MAX_DATASET_BYTES,
    DatasetError,
    DatasetNotFoundError,
    DatasetParseError,
    DatasetTooLargeError,
    Sample,
    list_datasets,
    load_dataset,
    parse_sample,
    resolve_dataset_path,
    validate_dataset_id,
)


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "datasets"
    directory.mkdir()
    return directory


def write_jsonl(directory: Path, name: str, rows: list[dict]) -> Path:
    path = directory / name
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def write_raw(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


# ── dataset_id 校验 ───────────────────────────────────────


class TestDatasetIdValidation:
    @pytest.mark.parametrize("dataset_id", ["example", "gsm8k", "a.b-c_d", "A1"])
    def test_accepts_plain_ids(self, dataset_id: str) -> None:
        assert validate_dataset_id(dataset_id) == dataset_id

    @pytest.mark.parametrize(
        "dataset_id",
        [
            "",
            "../etc/passwd",
            "..",
            "..\\windows",
            "sub/dir",
            "sub\\dir",
            "/abs/path",
            "C:/abs",
            ".hidden",
            "-lead",
            "with space",
            "a\x00b",
            "trailing.",
        ],
    )
    def test_rejects_path_shapes(self, dataset_id: str) -> None:
        with pytest.raises(DatasetError):
            validate_dataset_id(dataset_id)

    def test_error_message_lists_constraint(self) -> None:
        with pytest.raises(DatasetError, match="不接受绝对路径"):
            validate_dataset_id("../x")

    def test_dotdot_infix_rejected(self) -> None:
        with pytest.raises(DatasetError, match=r"\.\."):
            validate_dataset_id("a..b")

    def test_traversal_via_dataset_id_is_blocked(
        self, dataset_dir: Path, tmp_path: Path
    ) -> None:
        """即使目录里有同名文件，穿越 id也拿不到。"""
        secret = tmp_path / "secret.jsonl"
        secret.write_text('{"question":"q","answer":"a"}\n', encoding="utf-8")
        with pytest.raises(DatasetError):
            resolve_dataset_path(dataset_dir, "../secret")


class TestResolvePath:
    def test_missing_file_raises(self, dataset_dir: Path) -> None:
        with pytest.raises(DatasetNotFoundError, match="nope"):
            resolve_dataset_path(dataset_dir, "nope")

    def test_symlink_escape_is_blocked(self, dataset_dir: Path, tmp_path: Path) -> None:
        """指向目录外的符号链接必须被父目录校验挡住。"""
        outside = tmp_path / "outside.jsonl"
        outside.write_text('{"question":"q","answer":"a"}\n', encoding="utf-8")
        link = dataset_dir / "evil.jsonl"
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip("当前环境不允许创建符号链接")
        with pytest.raises(DatasetError, match="超出了数据集目录"):
            resolve_dataset_path(dataset_dir, "evil")

    def test_returns_real_file(self, dataset_dir: Path) -> None:
        path = write_jsonl(dataset_dir, "ok.jsonl", [{"question": "q", "answer": "a"}])
        assert resolve_dataset_path(dataset_dir, "ok") == path.resolve()


# ── 解析 ─────────────────────────────────────────────────


class TestParseSample:
    def test_canonical_fields(self) -> None:
        sample = parse_sample({"question": "q", "answer": "a"}, 0, 1)
        assert (sample.idx, sample.question, sample.reference) == (0, "q", "a")

    @pytest.mark.parametrize("key", ["question", "prompt", "input", "text"])
    def test_input_field_aliases(self, key: str) -> None:
        sample = parse_sample({key: "q", "answer": "a"}, 0, 1)
        assert sample.question == "q"

    @pytest.mark.parametrize("key", ["answer", "reference", "target", "label", "output"])
    def test_reference_field_aliases(self, key: str) -> None:
        sample = parse_sample({"question": "q", key: "a"}, 0, 1)
        assert sample.reference == "a"

    def test_alias_precedence_is_documented_order(self) -> None:
        sample = parse_sample({"question": "first", "text": "second", "answer": "a"}, 0, 1)
        assert sample.question == "first"

    def test_reference_alias_precedence(self) -> None:
        sample = parse_sample({"question": "q", "answer": "first", "output": "second"}, 0, 1)
        assert sample.reference == "first"

    def test_missing_input_reports_line_and_fields(self) -> None:
        with pytest.raises(DatasetParseError) as exc:
            parse_sample({"answer": "a", "extra": 1}, 0, 7)
        assert exc.value.line_no == 7
        assert "缺少输入字段" in exc.value.message
        assert "extra" in exc.value.message

    def test_missing_reference(self) -> None:
        with pytest.raises(DatasetParseError, match="缺少参考答案字段"):
            parse_sample({"question": "q"}, 0, 1)

    def test_null_value_is_treated_as_missing(self) -> None:
        with pytest.raises(DatasetParseError, match="缺少输入字段"):
            parse_sample({"question": None, "answer": "a"}, 0, 1)

    @pytest.mark.parametrize("value", [1, 1.5, True])
    def test_scalar_values_are_stringified(self, value: object) -> None:
        parsed = parse_sample({"question": value, "answer": value}, 0, 1)
        assert parsed.question == str(value)

    def test_container_value_rejected(self) -> None:
        with pytest.raises(DatasetParseError, match="必须是字符串或数字"):
            parse_sample({"question": {"a": 1}, "answer": "a"}, 0, 1)

    def test_extra_fields_land_in_metadata(self) -> None:
        sample = parse_sample(
            {"question": "q", "answer": "a", "difficulty": 3, "tags": ["x"], "answer2": None},
            0,
            1,
        )
        assert sample.metadata == {"difficulty": 3, "tags": ["x"]}

    def test_consumed_keys_never_leak_into_metadata(self) -> None:
        sample = parse_sample({"question": "q", "answer": "a", "prompt": "p"}, 0, 1)
        assert "prompt" not in sample.metadata


class TestLoadJsonl:
    def test_empty_lines_are_skipped_and_idx_stays_dense(
        self, dataset_dir: Path
    ) -> None:
        write_raw(
            dataset_dir,
            "d.jsonl",
            '{"question":"q1","answer":"a1"}\n\n\n{"question":"q2","answer":"a2"}\n\n',
        )
        dataset = load_dataset(dataset_dir, "d")
        assert [s.idx for s in dataset.samples] == [0, 1]
        assert [s.question for s in dataset.samples] == ["q1", "q2"]

    def test_invalid_json_reports_line_number(self, dataset_dir: Path) -> None:
        write_raw(
            dataset_dir,
            "d.jsonl",
            '{"question":"q1","answer":"a1"}\nnot json\n',
        )
        with pytest.raises(DatasetParseError) as exc:
            load_dataset(dataset_dir, "d")
        assert exc.value.line_no == 2
        assert "非法 JSON" in exc.value.message

    def test_error_message_includes_line(self, dataset_dir: Path) -> None:
        write_raw(dataset_dir, "d.jsonl", "\n{bad}\n")
        with pytest.raises(DatasetParseError, match="第 2 行"):
            load_dataset(dataset_dir, "d")

    @pytest.mark.parametrize("line", ["[1, 2]", '"字符串"', "42", "null"])
    def test_non_object_record_rejected(self, dataset_dir: Path, line: str) -> None:
        """jsonl 每行必须是对象。标量行容易被误当成合法数据，放过去会静默产出空数据集。"""
        write_raw(dataset_dir, "d.jsonl", f"{line}\n")
        with pytest.raises(DatasetParseError, match="必须是 JSON 对象"):
            load_dataset(dataset_dir, "d")

    def test_unicode_is_preserved(self, dataset_dir: Path) -> None:
        write_jsonl(dataset_dir, "d.jsonl", [{"question": "中国的首都是哪里？", "answer": "北京"}])
        dataset = load_dataset(dataset_dir, "d")
        assert dataset.samples[0].reference == "北京"

    def test_empty_file_yields_zero_samples(self, dataset_dir: Path) -> None:
        write_raw(dataset_dir, "empty.jsonl", "")
        dataset = load_dataset(dataset_dir, "empty")
        assert dataset.total == 0
        assert len(dataset) == 0

    def test_sample_index_out_of_range(self, dataset_dir: Path) -> None:
        write_jsonl(dataset_dir, "d.jsonl", [{"question": "q", "answer": "a"}])
        dataset = load_dataset(dataset_dir, "d")
        with pytest.raises(DatasetError, match="越界"):
            dataset.sample(5)


class TestSizeLimit:
    def test_oversize_file_rejected(self, dataset_dir: Path, monkeypatch) -> None:
        write_jsonl(dataset_dir, "big.jsonl", [{"question": "q", "answer": "a"}])
        monkeypatch.setattr("evaluator.datasets.MAX_DATASET_BYTES", 10)
        with pytest.raises(DatasetTooLargeError, match="上限"):
            load_dataset(dataset_dir, "big")

    def test_limit_constant_is_100mb(self) -> None:
        assert MAX_DATASET_BYTES == 100 * 1024 * 1024

    def test_size_check_happens_before_parse(self, dataset_dir: Path, monkeypatch) -> None:
        """超限时不该先报解析错误，size 提示更有用。"""
        write_raw(dataset_dir, "big.jsonl", "garbage\n")
        monkeypatch.setattr("evaluator.datasets.MAX_DATASET_BYTES", 1)
        with pytest.raises(DatasetTooLargeError):
            load_dataset(dataset_dir, "big")


class TestListDatasets:
    def test_lists_sorted_with_counts(self, dataset_dir: Path) -> None:
        write_jsonl(dataset_dir, "b.jsonl", [{"question": "q", "answer": "a"}] * 3)
        write_jsonl(dataset_dir, "a.jsonl", [{"question": "q", "answer": "a"}])
        infos = list_datasets(dataset_dir)
        assert [i.id for i in infos] == ["a", "b"]
        assert [i.sample_count for i in infos] == [1, 3]
        assert infos[0].size_bytes > 0

    def test_missing_directory_returns_empty(self, tmp_path: Path) -> None:
        assert list_datasets(tmp_path / "nope") == []

    def test_broken_dataset_does_not_break_the_list(self, dataset_dir: Path) -> None:
        write_raw(dataset_dir, "good.jsonl", '{"question":"q","answer":"a"}\n')
        write_raw(dataset_dir, "bad.jsonl", "{oops\n")
        infos = list_datasets(dataset_dir)
        assert [i.id for i in infos] == ["good"], "坏文件应被跳过而不是让整个清单失败"

    def test_non_jsonl_files_ignored(self, dataset_dir: Path) -> None:
        write_raw(dataset_dir, "notes.txt", "hello")
        write_jsonl(dataset_dir, "ok.jsonl", [{"question": "q", "answer": "a"}])
        assert [i.id for i in list_datasets(dataset_dir)] == ["ok"]

    def test_empty_files_are_not_listed(self, dataset_dir: Path) -> None:
        """零样本的数据集没有可评测内容，从下拉框里剔除更干净。"""
        write_raw(dataset_dir, "empty.jsonl", "\n\n")
        assert list_datasets(dataset_dir) == []


def test_real_example_dataset_loads() -> None:
    """仓库自带的示例数据集必须始终可读，它是文档里的格式契约。"""
    dataset = load_dataset(Path("data/datasets"), "example")
    assert dataset.total == 3
    assert all(isinstance(s, Sample) for s in dataset.samples)
