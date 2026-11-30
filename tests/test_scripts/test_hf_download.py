"""scripts/hf_download.py 的纯函数测试：全部不触网。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import hf_download as mod  # noqa: E402


class TestValidateRepoId:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Qwen/Qwen3-4B", "Qwen/Qwen3-4B"),
            ("meta-llama/Llama-3-8B", "meta-llama/Llama-3-8B"),
            ("gpt2", "gpt2"),
            ("  Qwen/Qwen3-4B  ", "Qwen/Qwen3-4B"),
            ("Qwen/Qwen3-4B/", "Qwen/Qwen3-4B"),
        ],
    )
    def test_accepts_valid_ids(self, raw: str, expected: str) -> None:
        assert mod.validate_repo_id(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        ["", "   ", "a/b/c", "../etc", "a/../b", "a/b\\c", "a/b:c", "a/b?c", "a/b|c"],
    )
    def test_rejects_invalid_ids(self, raw: str) -> None:
        with pytest.raises(ValueError):
            mod.validate_repo_id(raw)

    def test_rejects_dot_only(self) -> None:
        with pytest.raises(ValueError):
            mod.validate_repo_id(".")


class TestResolveBase:
    """未指定 dest 用项目目录，指定了则用用户目录。"""

    def test_empty_dest_falls_back_to_models_dir(self, tmp_path: Path) -> None:
        assert mod.resolve_base("", tmp_path) == tmp_path.resolve()

    def test_empty_dest_defaults_to_repo_models(self) -> None:
        from common.registry import repo_root

        assert mod.resolve_base("") == (repo_root() / "models").resolve()

    def test_absolute_dest_is_used_as_is(self, tmp_path: Path) -> None:
        assert mod.resolve_base(str(tmp_path)) == tmp_path.resolve()

    def test_relative_dest_resolves_against_cwd(self) -> None:
        result = mod.resolve_base("my-models")
        assert result == (Path.cwd() / "my-models").resolve()
        assert result.is_absolute()

    @pytest.mark.skipif(os.name != "nt", reason="Windows 无盘符的根路径规则")
    @pytest.mark.parametrize("raw", ["/tmp/oe", "\\tmp\\oe"])
    def test_root_relative_windows_paths_resolve_to_a_drive(self, raw: str) -> None:
        result = mod.resolve_base(raw)
        assert result.is_absolute()
        assert result.drive, "应保留盘符"
        assert str(result).lower().endswith("oe")

    @pytest.mark.skipif(os.name == "nt", reason="POSIX 原生绝对路径规则")
    def test_posix_absolute_path_keeps_its_root(self) -> None:
        assert mod.resolve_base("/tmp/oe") == Path("/tmp/oe").resolve()

    def test_tilde_is_expanded(self, monkeypatch) -> None:
        monkeypatch.setenv("USERPROFILE", "C:\\Users\\tester")
        monkeypatch.setenv("HOME", "C:\\Users\\tester")
        result = mod.resolve_base("~/models-out")
        assert result.is_absolute()
        assert "tester" in str(result)


class TestTargetDir:
    def test_without_dest_uses_project_models_dir(self, tmp_path: Path) -> None:
        result = mod.target_dir("Qwen/Qwen3-4B", models_dir=tmp_path)
        assert result == (tmp_path / "Qwen3-4B").resolve()

    def test_with_dest_is_final_directory(self, tmp_path: Path) -> None:
        """指定 dest 后不再追加模型名 —— 该目录就是落点。"""
        result = mod.target_dir("Qwen/Qwen3-4B", dest=str(tmp_path / "out"))
        assert result == (tmp_path / "out").resolve()

    def test_dest_wins_over_models_dir(self, tmp_path: Path) -> None:
        result = mod.target_dir("Qwen/Qwen3-4B", dest=str(tmp_path), models_dir=tmp_path / "unused")
        assert result == tmp_path.resolve()

    def test_trailing_slash_in_repo_id(self, tmp_path: Path) -> None:
        assert mod.target_dir("Qwen/Qwen3-4B/", models_dir=tmp_path).name == "Qwen3-4B"

    def test_bare_name(self, tmp_path: Path) -> None:
        assert mod.target_dir("gpt2", models_dir=tmp_path).name == "gpt2"

    def test_default_models_dir_is_inside_repo(self) -> None:
        from common.registry import repo_root

        assert mod.default_models_dir() == repo_root() / "models"


class TestTargetFile:
    def test_appends_filename_to_default_dir(self, tmp_path: Path) -> None:
        result = mod.target_file("openai/gsm8k", "main/test.jsonl", models_dir=tmp_path)
        assert result == (tmp_path / "gsm8k" / "main" / "test.jsonl").resolve()

    def test_appends_filename_to_user_dir(self, tmp_path: Path) -> None:
        result = mod.target_file("openai/gsm8k", "main/test.jsonl", dest=str(tmp_path))
        assert result == (tmp_path / "main" / "test.jsonl").resolve()

    def test_plain_filename_in_user_dir(self, tmp_path: Path) -> None:
        result = mod.target_file("openai/gsm8k", "data.jsonl", dest=str(tmp_path))
        assert result == (tmp_path / "data.jsonl").resolve()


class TestFindWeights:
    def _make(self, tmp_path: Path, name: str, size: int) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"0" * size)
        return path

    def test_finds_safetensors(self, tmp_path: Path) -> None:
        self._make(tmp_path, "model.safetensors", 2 * 1024 * 1024)
        assert len(mod.find_weights(tmp_path)) == 1

    def test_ignores_small_files(self, tmp_path: Path) -> None:
        self._make(tmp_path, "tiny.safetensors", 1024)
        assert mod.find_weights(tmp_path) == []

    def test_ignores_non_weight_suffixes(self, tmp_path: Path) -> None:
        self._make(tmp_path, "model.json", 2 * 1024 * 1024)
        self._make(tmp_path, "notes.md", 2 * 1024 * 1024)
        assert mod.find_weights(tmp_path) == []

    def test_searches_nested_dirs(self, tmp_path: Path) -> None:
        self._make(tmp_path, "nested/deep/model.safetensors", 2 * 1024 * 1024)
        assert len(mod.find_weights(tmp_path)) == 1

    def test_empty_dir(self, tmp_path: Path) -> None:
        assert mod.find_weights(tmp_path) == []


class TestDirSize:
    def test_sums_nested_files(self, tmp_path: Path) -> None:
        (tmp_path / "a.bin").write_bytes(b"0" * 100)
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "b.bin").write_bytes(b"0" * 250)
        assert mod.dir_size(tmp_path) == 350

    def test_missing_dir_is_zero(self, tmp_path: Path) -> None:
        assert mod.dir_size(tmp_path / "absent") == 0


class TestApplyEnv:
    def test_sets_endpoint_and_token(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
        mod._apply_env("https://example.invalid", "tok", tmp_path, False)
        import os

        assert os.environ["HF_ENDPOINT"] == "https://example.invalid"
        assert os.environ["HUGGINGFACE_HUB_TOKEN"] == "tok"
        assert os.environ["HF_HUB_ENABLE_HF_TRANSFER"] == "0"
        assert tmp_path.is_dir()

    def test_transfer_flag(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        mod._apply_env("", "", tmp_path, True)
        import os

        assert os.environ["HF_HUB_ENABLE_HF_TRANSFER"] == "1"
        assert "HF_ENDPOINT" not in os.environ


class TestStallMonitor:
    def test_disabled_when_timeout_zero(self, tmp_path: Path) -> None:
        with mod.StallMonitor(tmp_path, timeout=0) as monitor:
            assert monitor._thread is None

    def test_starts_thread_when_enabled(self, tmp_path: Path) -> None:
        with mod.StallMonitor(tmp_path, timeout=180, interval=1) as monitor:
            assert monitor._thread is not None
            assert monitor._thread.is_alive()
        assert monitor._done.is_set()


class TestParser:
    def test_defaults(self) -> None:
        args = mod._build_parser().parse_args(["Qwen/Qwen3-4B"])
        assert args.repo_id == "Qwen/Qwen3-4B"
        assert args.dest == ""
        assert args.file == ""
        assert args.mirror == ""
        assert args.stall_timeout == mod.DEFAULT_STALL_TIMEOUT

    def test_all_options(self) -> None:
        args = mod._build_parser().parse_args(
            ["org/model", "--dest", "/tmp/x", "--file", "d.jsonl", "--token", "t"]
        )
        assert args.dest == "/tmp/x"
        assert args.file == "d.jsonl"
        assert args.mirror == ""
        assert args.token == "t"

    def test_bare_mirror_flag_defaults_to_preset(self) -> None:
        assert mod._build_parser().parse_args(["a/b", "-m"]).mirror == mod.DEFAULT_MIRROR

    def test_mirror_accepts_a_url(self) -> None:
        args = mod._build_parser().parse_args(["a/b", "-m", "https://hub.internal"])
        assert args.mirror == "https://hub.internal"

    def test_mirror_does_not_swallow_the_next_option(self) -> None:
        """``-m`` 是可选值参数，不能把后面的选项当成地址吃掉。"""
        args = mod._build_parser().parse_args(["a/b", "-m", "--dest", "/tmp/x"])
        assert args.mirror == mod.DEFAULT_MIRROR
        assert args.dest == "/tmp/x"

    def test_repo_id_is_required(self) -> None:
        with pytest.raises(SystemExit):
            mod._build_parser().parse_args([])


class TestResolveEndpoint:
    def test_default_is_official(self, monkeypatch) -> None:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        assert mod.resolve_endpoint("") == ""

    def test_bare_mirror_uses_preset(self, monkeypatch) -> None:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        assert mod.resolve_endpoint(True) == mod.DEFAULT_MIRROR
        assert mod.resolve_endpoint(mod.DEFAULT_MIRROR) == mod.DEFAULT_MIRROR

    def test_preset_names_are_accepted(self, monkeypatch) -> None:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        assert mod.resolve_endpoint("official") == ""
        assert mod.resolve_endpoint("mirror") == mod.DEFAULT_MIRROR

    def test_custom_url_is_used_as_is(self, monkeypatch) -> None:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        assert mod.resolve_endpoint("https://hub.internal") == "https://hub.internal"

    def test_custom_url_must_be_http(self, monkeypatch) -> None:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        with pytest.raises(ValueError, match="http"):
            mod.resolve_endpoint("hub.internal")

    def test_env_wins_over_mirror(self, monkeypatch) -> None:
        monkeypatch.setenv("HF_ENDPOINT", "https://locked.invalid")
        assert mod.resolve_endpoint(True) == "https://locked.invalid"


class TestDownloadValidation:
    def test_invalid_repo_id_exits_nonzero(self, capsys) -> None:
        with pytest.raises(SystemExit) as exc:
            mod.download("a/b/c")
        assert exc.value.code == mod.EXIT_FAILED

    def test_invalid_repo_id_reports_to_stderr(self, capsys) -> None:
        with pytest.raises(SystemExit):
            mod.download("a/b/c")
        assert "仓库 ID 格式错误" in capsys.readouterr().err


class TestRepositoryLayout:
    """下载目标必须在仓库约定目录内。"""

    def test_models_dir_gitignored(self) -> None:
        ignore = (Path(__file__).resolve().parents[2] / ".gitignore").read_text(encoding="utf-8")
        assert "models/*" in ignore
        assert "!models/README.md" in ignore

    def test_datasets_dir_exists_with_example(self) -> None:
        root = Path(__file__).resolve().parents[2]
        assert (root / "data" / "datasets").is_dir()
        assert (root / "data" / "datasets" / "example.jsonl").is_file()

    def test_example_jsonl_is_valid(self) -> None:
        import json

        root = Path(__file__).resolve().parents[2]
        lines = (root / "data" / "datasets" / "example.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        assert lines
        for line in lines:
            obj = json.loads(line)
            assert "question" in obj
            assert "answer" in obj

    def test_model_dir_default_points_into_repo(self) -> None:
        from common.registry import repo_root
        from llm_server.config import Settings

        resolved = Path(Settings().model_dir).resolve()
        assert resolved == repo_root() / "models"
        assert resolved.is_dir()
