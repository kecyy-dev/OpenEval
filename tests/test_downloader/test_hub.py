"""``downloader.hub``：仓库 ID 校验、落盘路径规划、目录扫描、进度换算。

全部不触网——``snapshot_download`` / ``HfApi`` 在用例里被替换掉。
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest
from downloader.hub import (
    MIN_WEIGHT_BYTES,
    WEIGHT_SUFFIXES,
    DownloadCancelledError,
    DownloadError,
    build_tqdm_class,
    dir_size,
    download_repo,
    expected_download_bytes,
    find_weights,
    hub_env,
    human_bytes,
    inspect_remote,
    normalize_env,
    parse_patterns,
    plan_target,
    repo_display_name,
    scan_root,
    track_download_progress,
    validate_kind,
    validate_repo_id,
)


def _get_progress_bar_context(**kwargs):  # noqa: N802 - 透传 hub 的私有函数
    from huggingface_hub.utils.tqdm import _get_progress_bar_context as factory

    return factory(**kwargs)


class TestValidateRepoId:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Qwen/Qwen3-4B", "Qwen/Qwen3-4B"),
            ("gpt2", "gpt2"),
            ("  Qwen/Qwen3-4B  ", "Qwen/Qwen3-4B"),
            ("Qwen/Qwen3-4B/", "Qwen/Qwen3-4B"),
        ],
    )
    def test_accepts_valid_ids(self, raw: str, expected: str) -> None:
        assert validate_repo_id(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "   ",
            "a/b/c",
            "../etc",
            "a/../b",
            ".",
            "..",
            "a/b\\c",
            "a/b:c",
            "a/b?c",
            "a/b|c",
            "a b",
        ],
    )
    def test_rejects_traversal_and_illegal_chars(self, raw: str) -> None:
        with pytest.raises(ValueError):
            validate_repo_id(raw)

    def test_error_is_a_value_error(self) -> None:
        """CLI 脚本按 ValueError 捕获，入参校验必须保持这个契约。"""
        assert issubclass(type(pytest.raises(ValueError, validate_repo_id, "").value), ValueError)

    def test_rejects_overlong_id(self) -> None:
        with pytest.raises(ValueError, match="过长"):
            validate_repo_id("a" * 300)


class TestValidateKind:
    def test_defaults_to_model(self) -> None:
        assert validate_kind("") == "model"

    @pytest.mark.parametrize("raw", ["model", "dataset", "MODEL", " Dataset "])
    def test_accepts_known_kinds(self, raw: str) -> None:
        assert validate_kind(raw) in {"model", "dataset"}

    def test_rejects_unknown_kind(self) -> None:
        with pytest.raises(ValueError, match="未知资源类型"):
            validate_kind("checkpoint")


class TestRepoDisplayName:
    def test_takes_last_segment(self) -> None:
        assert repo_display_name("Qwen/Qwen3-4B") == "Qwen3-4B"

    def test_single_segment(self) -> None:
        assert repo_display_name("gpt2") == "gpt2"


class TestPlanTarget:
    def test_appends_repo_name_to_root(self, tmp_path: Path) -> None:
        assert plan_target("Qwen/Qwen3-4B", str(tmp_path)) == tmp_path / "Qwen3-4B"

    def test_relative_root_resolves_against_cwd(self, tmp_path: Path) -> None:
        target = plan_target("gpt2", "my-models")
        assert target.is_absolute()
        assert target.parent == (Path.cwd() / "my-models").resolve()

    def test_cannot_escape_root(self, tmp_path: Path) -> None:
        """仓库 ID 里的路径分隔符在第一道防线就被拒。"""
        root = tmp_path / "models"
        root.mkdir()
        with pytest.raises(ValueError, match="非法字符"):
            plan_target("../evil", str(root))

    def test_containment_guard_is_defense_in_depth(self, tmp_path: Path, monkeypatch) -> None:
        """即便 ID 校验被绕过，最终路径也必须留在 root 之内。"""
        root = tmp_path / "models"
        root.mkdir()
        monkeypatch.setattr("downloader.hub.repo_display_name", lambda _id: "../evil")
        with pytest.raises(ValueError, match="越出根目录"):
            plan_target("org/model", str(root))

    def test_expands_tilde(self, monkeypatch) -> None:
        monkeypatch.setenv("USERPROFILE", str(Path.cwd().anchor + "tmp"))
        assert plan_target("gpt2", "~/models").is_absolute()


class TestParsePatterns:
    @pytest.mark.parametrize("raw", [None, "", [], "   "])
    def test_empty_yields_empty_list(self, raw) -> None:
        assert parse_patterns(raw) == []

    def test_splits_on_comma_and_semicolon(self) -> None:
        assert parse_patterns("*.parquet,*.jsonl;README.md") == [
            "*.parquet",
            "*.jsonl",
            "README.md",
        ]

    def test_accepts_list(self) -> None:
        assert parse_patterns(["*.jsonl", " *.parquet "]) == ["*.jsonl", "*.parquet"]

    def test_rejects_other_types(self) -> None:
        with pytest.raises(ValueError, match="类型错误"):
            parse_patterns(42)


class TestHubEnv:
    def test_sets_endpoint_and_token(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
        with hub_env("https://example.invalid", "tok", str(tmp_path)):
            import os

            assert os.environ["HF_ENDPOINT"] == "https://example.invalid"
            assert os.environ["HUGGINGFACE_HUB_TOKEN"] == "tok"
        import os

        assert "HF_ENDPOINT" not in os.environ

    def test_restores_previous_values(self, monkeypatch) -> None:
        monkeypatch.setenv("HF_ENDPOINT", "https://original.invalid")
        with hub_env("https://override.invalid", "", ""):
            import os

            assert os.environ["HF_ENDPOINT"] == "https://override.invalid"
        import os

        assert os.environ["HF_ENDPOINT"] == "https://original.invalid"

    def test_clears_offline_flag(self, monkeypatch) -> None:
        """进程内曾设过 HF_HUB_OFFLINE 会让下载永远失败，必须清掉。"""
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        with hub_env("", "", ""):
            import os

            assert "HF_HUB_OFFLINE" not in os.environ
        import os

        assert os.environ["HF_HUB_OFFLINE"] == "1"

    def test_normalize_env_omits_empty_values(self) -> None:
        env = normalize_env("", "", "/cache")
        assert env["HF_HOME"] == "/cache"
        assert "HF_ENDPOINT" not in env
        assert "HUGGINGFACE_HUB_TOKEN" not in env


class TestLocalScan:
    @pytest.fixture
    def model_root(self, tmp_path: Path) -> Path:
        model = tmp_path / "Qwen3-4B"
        (model / "nested").mkdir(parents=True)
        (model / "config.json").write_text("{}", encoding="utf-8")
        (model / "tokenizer.json").write_text("{}", encoding="utf-8")
        (model / "nested" / "model-00001.safetensors").write_bytes(b"w" * 2048)
        (tmp_path / "plain-dir").mkdir()
        (tmp_path / ".hidden").mkdir()
        return tmp_path

    def test_lists_model_dirs(self, model_root: Path) -> None:
        found = scan_root(str(model_root), "model")
        assert [r.name for r in found] == ["Qwen3-4B", "plain-dir"]

    def test_reports_size_and_weights(self, model_root: Path) -> None:
        repo = scan_root(str(model_root), "model")[0]
        assert repo.weights == 1
        assert repo.files == 3
        assert repo.size_bytes == 2048 + 2 + 2  # 权重 + config + tokenizer
        assert repo.has_tokenizer is True

    def test_hidden_dirs_are_skipped(self, model_root: Path) -> None:
        assert ".hidden" not in [r.name for r in scan_root(str(model_root), "model")]

    def test_missing_root_returns_empty(self, tmp_path: Path) -> None:
        assert scan_root(str(tmp_path / "nope"), "model") == []

    def test_rejects_bad_kind(self, model_root: Path) -> None:
        with pytest.raises(ValueError):
            scan_root(str(model_root), "weights")

    def test_serializable(self, model_root: Path) -> None:
        json.dumps([r.to_dict() for r in scan_root(str(model_root), "model")])


class TestWeightDiscovery:
    def test_finds_only_large_weight_files(self, tmp_path: Path) -> None:
        (tmp_path / "model.safetensors").write_bytes(b"x" * (MIN_WEIGHT_BYTES + 1))
        (tmp_path / "tiny.safetensors").write_bytes(b"x")
        (tmp_path / "notes.md").write_bytes(b"x" * (MIN_WEIGHT_BYTES + 1))
        assert [p.name for p in find_weights(tmp_path)] == ["model.safetensors"]

    def test_weight_suffixes_cover_common_formats(self) -> None:
        assert {".safetensors", ".bin", ".gguf"} <= WEIGHT_SUFFIXES

    def test_dir_size_sums_files(self, tmp_path: Path) -> None:
        (tmp_path / "a").write_bytes(b"x" * 100)
        (tmp_path / "b").write_bytes(b"x" * 250)
        assert dir_size(tmp_path) == 350

    def test_dir_size_missing_is_zero(self, tmp_path: Path) -> None:
        assert dir_size(tmp_path / "absent") == 0


class TestHumanBytes:
    @pytest.mark.parametrize(
        ("size", "expected"),
        [(0, "0 B"), (512, "512 B"), (1024, "1.0 KiB"), (1024**3, "1.0 GiB")],
    )
    def test_formats(self, size: float, expected: str) -> None:
        assert human_bytes(size) == expected


class TestTrackedTqdm:
    """进度换算：按各文件已读字节汇总，且不吃掉别名造成的重复计数。"""

    @staticmethod
    def _tracker(events: list[tuple[float, str]] | None = None, cancel=None):
        from downloader.hub import _ByteTracker

        def report(_stage: str, pct: float, msg: str) -> None:
            if events is not None:  # 空列表也要记录，不能用真值判断
                events.append((pct, msg))

        return _ByteTracker(report, cancel or threading.Event())

    @staticmethod
    def _hook(events=None, cancel=None):
        return track_download_progress(
            (lambda _s, p, m: events.append((p, m))) if events is not None else None,
            cancel or threading.Event(),
        )

    @staticmethod
    def _bar(desc: str, total: int):
        """走 hub **真实**的 ``_get_progress_bar_context``，验证注入点选对了。"""
        from huggingface_hub.utils.tqdm import _get_progress_bar_context

        return _get_progress_bar_context(desc=desc, log_level=20, total=total)

    def _drive(self, desc: str, total: int, chunks: list[int], events=None, cancel=None) -> None:
        with self._hook(events, cancel), self._bar(desc, total) as bar:
            for chunk in chunks:
                bar.update(chunk)

    def test_single_file_reaches_full(self) -> None:
        events: list[tuple[float, str]] = []
        self._drive("model.safetensors", 1000, [1000], events)

        assert events[-1][0] == pytest.approx(100.0)
        assert "1000 B" in events[-1][1]

    def test_progress_is_monotonic_across_files(self) -> None:
        """一个 tracker 覆盖整个仓库：跨文件也必须单调、总进度累加。"""
        events: list[tuple[float, str]] = []
        with self._hook(events):
            for name in ("a.safetensors", "b.safetensors", "c.safetensors"):
                with self._bar(name, 1000) as bar:
                    bar.update(500)
                    bar.update(500)

        percents = [p for p, _ in events]
        assert percents == sorted(percents)
        assert percents[-1] == pytest.approx(100.0)
        assert 50.0 in percents, "第一个文件读完时应过半"

    def test_partial_file_reports_fraction(self) -> None:
        events: list[tuple[float, str]] = []
        self._drive("a.safetensors", 1000, [250], events)
        # 收尾时 close() 会把该分片标记为完成，因此中途的 25% 才是进度本身
        assert 25.0 in [p for p, _ in events]
        assert events[-1][0] == pytest.approx(100.0)

    def test_same_file_twice_does_not_double_count(self) -> None:
        """同名 bar 重复上报（resume 场景）只算一份。"""
        events: list[tuple[float, str]] = []
        self._drive("model.safetensors", 1000, [1000], events)
        self._drive("model.safetensors", 1000, [1000], events)

        assert events[-1][0] == pytest.approx(100.0)

    def test_cancel_raises_from_update(self) -> None:
        stop = threading.Event()
        stop.set()
        with pytest.raises(DownloadCancelledError):
            self._drive("a.safetensors", 1000, [1], cancel=stop)

    def test_cancel_works_without_a_reporter(self) -> None:
        """只取消、不看进度时也必须生效——否则"取消"会静默失效。"""
        stop = threading.Event()
        stop.set()
        with pytest.raises(DownloadCancelledError):
            self._drive("a.safetensors", 1000, [1], cancel=stop)

    def test_progress_works_even_when_bars_are_disabled(self) -> None:
        """守护进程把 stderr 丢到 DEVNULL，hub 可能判定进度条关闭——
        我们自己渲染，不能受那个开关影响。"""
        module = sys.modules["huggingface_hub.utils.tqdm"]

        events: list[tuple[float, str]] = []
        with track_download_progress(
            lambda _s, p, m: events.append((p, m)), threading.Event()
        ):
            bar = module.tqdm(total=100, desc="x.bin")
            assert bar.disable is False
            bar.update(50)
            bar.close()

        assert 50.0 in [p for p, _ in events]

    def test_hook_is_removed_on_exit(self) -> None:
        module = sys.modules["huggingface_hub.utils.tqdm"]
        original = module.tqdm
        with track_download_progress(lambda *_a: None, threading.Event()):
            assert module.tqdm is not original
        assert module.tqdm is original

    def test_hook_is_removed_even_on_error(self) -> None:
        module = sys.modules["huggingface_hub.utils.tqdm"]
        original = module.tqdm
        with pytest.raises(RuntimeError):
            with track_download_progress(lambda *_a: None, threading.Event()):
                raise RuntimeError("boom")
        assert module.tqdm is original

    def test_missing_module_is_initialized_with_progress(self, monkeypatch) -> None:
        """首次启动也必须安装进度与取消钩子，不能静默降级。"""
        monkeypatch.delitem(sys.modules, "huggingface_hub.utils.tqdm", raising=False)
        events: list[tuple[float, str]] = []
        self._drive("cold-start.bin", 4, [4], events)
        assert events[-1][0] == pytest.approx(100.0)

    def test_base_class_is_a_tqdm(self) -> None:
        from downloader.hub import _tqdm_base

        assert issubclass(build_tqdm_class(self._tracker()), _tqdm_base())


def _model_dir() -> Path:
    """构造一个可被 ``_shard_inventory`` 读取的单分片目录。"""
    import tempfile

    root = Path(tempfile.mkdtemp()) / "m"
    root.mkdir(parents=True, exist_ok=True)
    import torch
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(4), "b": torch.zeros(4)}, str(root / "model.safetensors"))
    return root


    def test_progress_does_not_regress_when_a_new_file_starts(self) -> None:
        """新文件开始时分母会变大；有预期总量时百分比必须平滑不倒退。"""
        events: list[float] = []
        with track_download_progress(
            lambda _s, p, _m: events.append(p), threading.Event()
        ) as tracker:
            tracker.set_expected_total(4000)
            for _ in range(4):
                with _get_progress_bar_context(
                    desc="shard.safetensors", log_level=20, total=1000
                ) as bar:
                    bar.update(1000)

        assert events == sorted(events)
        assert events[-1] == pytest.approx(100.0)

    def test_progress_never_regresses_without_expected_total(self) -> None:
        """拿不到预期总量时靠单调下限兜底，宁可偏保守也不让进度条倒退。"""
        events: list[float] = []
        with track_download_progress(lambda _s, p, _m: events.append(p), threading.Event()):
            for _ in range(4):
                with _get_progress_bar_context(
                    desc="shard.safetensors", log_level=20, total=1000
                ) as bar:
                    bar.update(1000)

        assert events == sorted(events)


class TestExpectedDownloadBytes:
    """带 allow_patterns 时进度分母应只算命中部分，否则百分比会停滞。"""

    @staticmethod
    def _remote():
        from downloader.hub import RemoteFile, RemoteRepo

        return RemoteRepo(
            repo_id="org/m",
            kind="model",
            files=[
                RemoteFile("config.json", 100),
                RemoteFile("tokenizer.json", 200),
                RemoteFile("model.safetensors", 9000),
            ],
            total_bytes=9300,
        )

    def test_without_patterns_returns_repo_total(self) -> None:
        assert expected_download_bytes(self._remote(), []) == 9300
        assert expected_download_bytes(self._remote(), None) == 9300

    def test_patterns_narrow_the_denominator(self) -> None:
        assert expected_download_bytes(self._remote(), ["*.json"]) == 300
        assert expected_download_bytes(self._remote(), ["*.safetensors"]) == 9000

    def test_multiple_patterns_are_summed(self) -> None:
        assert expected_download_bytes(self._remote(), ["config.json", "*.safetensors"]) == 9100

    def test_no_match_falls_back_to_repo_total(self) -> None:
        """清单被截断时宁可高估，也不要让分母偏小导致超过 100%。"""
        assert expected_download_bytes(self._remote(), ["*.bin"]) == 9300


class TestDownloadRepo:
    @pytest.fixture
    def fake_snapshot(self, monkeypatch, tmp_path: Path):
        """替换 ``snapshot_download``，并走 hub 真实的进度条以驱动进度。"""
        calls: dict[str, object] = {}

        def snapshot_download(**kwargs):
            calls.update(kwargs)
            target = Path(kwargs["local_dir"])
            target.mkdir(parents=True, exist_ok=True)
            (target / "config.json").write_text("{}", encoding="utf-8")
            # find_weights 只认 >1 MiB 的权重文件，故要写够大
            (target / "model.safetensors").write_bytes(b"x" * (MIN_WEIGHT_BYTES + 1))
            from huggingface_hub.utils.tqdm import _get_progress_bar_context

            with _get_progress_bar_context(
                desc="model.safetensors", log_level=20, total=MIN_WEIGHT_BYTES + 1
            ) as bar:
                bar.update(MIN_WEIGHT_BYTES + 1)
            return str(target)

        import huggingface_hub

        monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
        return calls

    def test_writes_into_target(self, tmp_path: Path, fake_snapshot) -> None:
        target = tmp_path / "out" / "Qwen3-4B"
        result = download_repo("Qwen/Qwen3-4B", "model", target, cache_dir=str(tmp_path / "c"))

        assert (target / "config.json").is_file()
        assert result.target == str(target)
        assert result.files == 2
        assert result.weights == 1
        assert fake_snapshot["repo_id"] == "Qwen/Qwen3-4B"

    def test_passes_patterns_and_revision(self, tmp_path: Path, fake_snapshot) -> None:
        download_repo(
            "org/data",
            "dataset",
            tmp_path / "d",
            allow_patterns=["*.parquet"],
            revision="refs/pr/1",
            cache_dir=str(tmp_path / "c"),
        )
        assert fake_snapshot["allow_patterns"] == ["*.parquet"]
        assert fake_snapshot["revision"] == "refs/pr/1"

    def test_absent_revision_becomes_none(self, tmp_path: Path, fake_snapshot) -> None:
        download_repo("gpt2", "model", tmp_path / "g", cache_dir=str(tmp_path / "c"))
        assert fake_snapshot["revision"] is None
        assert fake_snapshot["allow_patterns"] is None

    def test_reports_progress(self, tmp_path: Path, fake_snapshot) -> None:
        events: list[tuple[str, float]] = []
        download_repo(
            "gpt2",
            "model",
            tmp_path / "g",
            cache_dir=str(tmp_path / "c"),
            report=lambda stage, pct, _m: events.append((stage, pct)),
        )
        assert events, "应至少回报一次进度"
        assert all(stage == "download" for stage, _ in events)

    def test_hub_failure_becomes_download_error(self, tmp_path: Path, monkeypatch) -> None:
        import huggingface_hub

        def boom(**_kwargs):
            raise RuntimeError("404 not found")

        monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
        with pytest.raises(DownloadError, match="仓库不存在"):
            download_repo("nope/nope", "model", tmp_path / "n", cache_dir=str(tmp_path / "c"))

    def test_size_limit_is_enforced(self, tmp_path: Path, monkeypatch, fake_snapshot) -> None:
        monkeypatch.setattr(
            "downloader.hub.inspect_remote",
            lambda *_a, **_k: _remote_with_size(50 * 1024**3),
        )
        with pytest.raises(DownloadError, match="超过上限"):
            download_repo(
                "org/huge", "model", tmp_path / "h", cache_dir=str(tmp_path / "c"), max_bytes=1024
            )
        assert fake_snapshot == {}, "超限时不应开始下载"

    def test_size_limit_passes_when_under(self, tmp_path: Path, monkeypatch, fake_snapshot) -> None:
        monkeypatch.setattr(
            "downloader.hub.inspect_remote", lambda *_a, **_k: _remote_with_size(10)
        )
        result = download_repo(
            "org/small",
            "model",
            tmp_path / "s",
            cache_dir=str(tmp_path / "c"),
            max_bytes=1024**3,
        )
        assert result.files == 2

    def test_filtered_size_is_reported_as_denominator(
        self, tmp_path: Path, monkeypatch, fake_snapshot
    ) -> None:
        """带 allow_patterns 时起始文案里的总量应是过滤后的体积。"""
        from downloader.hub import RemoteFile, RemoteRepo

        monkeypatch.setattr(
            "downloader.hub.inspect_remote",
            lambda *_a, **_k: RemoteRepo(
                repo_id="org/m",
                kind="model",
                files=[RemoteFile("a.json", 100), RemoteFile("m.safetensors", 9000)],
                total_bytes=9100,
            ),
        )
        messages: list[str] = []
        download_repo(
            "org/m",
            "model",
            tmp_path / "m",
            allow_patterns=["*.json"],
            cache_dir=str(tmp_path / "c"),
            report=lambda _s, _p, msg: messages.append(msg),
        )
        assert messages[0] == "远端共 100 B"

    def test_size_limit_works_without_a_reporter(
        self, tmp_path: Path, monkeypatch, fake_snapshot
    ) -> None:
        """体积上限是安全闸门，不能因为没接进度回调就被绕过。"""
        monkeypatch.setattr(
            "downloader.hub.inspect_remote", lambda *_a, **_k: _remote_with_size(50 * 1024**3)
        )
        with pytest.raises(DownloadError, match="超过上限"):
            download_repo(
                "org/huge",
                "model",
                tmp_path / "h",
                cache_dir=str(tmp_path / "c"),
                max_bytes=1024,
            )
        assert fake_snapshot == {}, "超限时不应开始下载"

    def test_size_limit_blocks_when_size_is_unknown(
        self, tmp_path: Path, monkeypatch, fake_snapshot
    ) -> None:
        """设了上限却查不到体积时必须中止——放行等于闸门失效。"""
        monkeypatch.setattr(
            "downloader.hub.inspect_remote",
            lambda *_a, **_k: (_ for _ in ()).throw(DownloadError("连接失败")),
        )
        with pytest.raises(DownloadError, match="无法确认仓库体积"):
            download_repo(
                "org/x", "model", tmp_path / "x", cache_dir=str(tmp_path / "c"), max_bytes=1024**3
            )
        assert fake_snapshot == {}

    def test_unknown_size_is_tolerated_without_a_limit(
        self, tmp_path: Path, monkeypatch, fake_snapshot
    ) -> None:
        """没有上限时，查不到体积只影响进度分母，不该拦住下载。"""
        monkeypatch.setattr(
            "downloader.hub.inspect_remote",
            lambda *_a, **_k: (_ for _ in ()).throw(DownloadError("连接失败")),
        )
        result = download_repo("org/x", "model", tmp_path / "x", cache_dir=str(tmp_path / "c"))
        assert result.files == 2

    def test_cancellation_is_reported(self, tmp_path: Path, monkeypatch) -> None:
        import huggingface_hub

        stop = threading.Event()
        stop.set()

        def snapshot_download(**kwargs):
            from huggingface_hub.utils.tqdm import _get_progress_bar_context

            target = Path(kwargs["local_dir"])
            target.mkdir(parents=True, exist_ok=True)
            with _get_progress_bar_context(
                desc="a.bin", log_level=20, total=100
            ) as bar:
                bar.update(1)  # tracker 发现 cancel 置位，直接抛
            return str(target)

        monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
        with pytest.raises(DownloadCancelledError):
            download_repo(
                "org/x", "model", tmp_path / "x", cache_dir=str(tmp_path / "c"), cancel=stop
            )


def _remote_with_size(size: int):
    from downloader.hub import RemoteFile, RemoteRepo

    return RemoteRepo(
        repo_id="org/huge",
        kind="model",
        files=[RemoteFile("a", size)],
        total_bytes=size,
    )


class TestInspectRemote:
    def test_lists_files_and_totals(self, monkeypatch) -> None:
        class _Sibling:
            def __init__(self, name: str, size: int) -> None:
                self.rfilename = name
                self.size = size

        class _Info:
            siblings = [_Sibling("a.safetensors", 1024), _Sibling("b.safetensors", 1024)]
            sha = "abc123"
            gated = False
            private = False
            downloads = 42

        class _Api:
            def __init__(self, **kwargs):
                pass

            def repo_info(self, *_a, **_k):
                return _Info()

        import huggingface_hub

        monkeypatch.setattr(huggingface_hub, "HfApi", _Api)

        payload = inspect_remote("org/model").to_dict()

        assert payload["repo_id"] == "org/model"
        assert payload["total_bytes"] == 2048
        assert payload["file_count"] == 2
        assert [f["path"] for f in payload["files"]] == ["a.safetensors", "b.safetensors"]
        assert payload["sha"] == "abc123"
        assert payload["truncated"] is False

    def test_maps_gated_error_to_actionable_hint(self, monkeypatch) -> None:
        import huggingface_hub

        class _Api:
            def __init__(self, **kwargs):
                pass

            def repo_info(self, *_a, **_k):
                raise RuntimeError("401 Client Error: Unauthorized")

        monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
        with pytest.raises(DownloadError, match="token"):
            inspect_remote("meta-llama/Llama-3-8B")

    def test_maps_not_found(self, monkeypatch) -> None:
        import huggingface_hub

        class _Api:
            def __init__(self, **kwargs):
                pass

            def repo_info(self, *_a, **_k):
                raise RuntimeError("404 Client Error: Repository Not Found")

        monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
        with pytest.raises(DownloadError, match="不存在"):
            inspect_remote("nope/nope")

    def test_maps_network_failure(self, monkeypatch) -> None:
        import huggingface_hub

        class _Api:
            def __init__(self, **kwargs):
                pass

            def repo_info(self, *_a, **_k):
                raise RuntimeError("Connection to huggingface.co timed out")

        monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
        with pytest.raises(DownloadError, match="镜像"):
            inspect_remote("org/model")

    def test_validates_before_network(self) -> None:
        with pytest.raises(ValueError):
            inspect_remote("a/b/c")


@pytest.mark.parametrize("kind", ["model", "dataset"])
@pytest.mark.parametrize("revision", ["", "v1.0"])
def test_inspect_remote_uses_correct_repo_type(monkeypatch, kind, revision):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import huggingface_hub

    api = Mock()
    api.repo_info.return_value = SimpleNamespace(siblings=[])
    factory = Mock(return_value=api)
    monkeypatch.setattr(huggingface_hub, "HfApi", factory)
    monkeypatch.setenv("HF_ENDPOINT", "https://other-source.invalid")
    inspect_remote("org/resource", kind, revision=revision, endpoint="https://hf-mirror.com")
    factory.assert_called_once_with(endpoint="https://hf-mirror.com", token=False)
    api.repo_info.assert_called_once_with(
        "org/resource", repo_type=kind, files_metadata=True, revision=revision or None
    )


@pytest.mark.parametrize("kind", ["model", "dataset"])
def test_download_uses_explicit_source_and_token_without_global_environment(
    monkeypatch, tmp_path, kind,
):
    import os
    from unittest.mock import Mock

    import huggingface_hub
    from downloader.hub import download_repo

    monkeypatch.setenv("HF_ENDPOINT", "https://old.invalid")
    target = tmp_path / "download"
    target.mkdir()
    snapshot = Mock(return_value=str(target))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    download_repo("org/demo", kind, target, endpoint="https://hf-mirror.com", token="test",
                  revision="fixed-sha", cache_dir=str(tmp_path / "cache"))
    assert snapshot.call_args.kwargs["endpoint"] == "https://hf-mirror.com"
    assert snapshot.call_args.kwargs["repo_type"] == kind
    assert snapshot.call_args.kwargs["token"] == "test"
    assert snapshot.call_args.kwargs["revision"] == "fixed-sha"
    assert os.environ["HF_ENDPOINT"] == "https://old.invalid"
