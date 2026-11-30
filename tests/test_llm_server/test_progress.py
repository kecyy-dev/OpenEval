from __future__ import annotations

import json

import pytest
from llm_server.progress import (
    STAGE_CANCELLED,
    STAGE_READY,
    STAGE_WEIGHTS,
    WEIGHTS_END,
    CancelToken,
    LoadCancelledError,
    LoadProgress,
    _shard_inventory,
    advance,
    human_bytes,
    new_progress,
    weight_progress,
)


class TestCancelToken:
    def test_starts_uncancelled(self):
        token = CancelToken()
        assert token.cancelled is False
        token.raise_if_cancelled()

    def test_cancel_blocks_until_reset(self):
        token = CancelToken()
        token.cancel()
        assert token.cancelled is True
        with pytest.raises(LoadCancelledError):
            token.raise_if_cancelled()
        token.reset()
        token.raise_if_cancelled()


class TestLoadProgress:
    def test_defaults_are_terminal_idle(self):
        payload = new_progress().to_dict()
        assert payload["stage"] == "queued"
        assert payload["percent"] == 0.0
        assert payload["terminal"] is False

    def test_advance_tracks_elapsed(self):
        progress = new_progress()
        advance(progress, STAGE_WEIGHTS, 45.0, "加载权重")
        payload = progress.to_dict()
        assert payload["stage"] == STAGE_WEIGHTS
        assert payload["label"] == "加载模型权重"
        assert payload["percent"] == 45.0
        assert payload["elapsed"] >= 0.0
        assert payload["started_at"] is not None

    def test_percent_is_clamped(self):
        progress = new_progress()
        advance(progress, STAGE_WEIGHTS, -5, "负数")
        assert progress.percent == 0.0
        advance(progress, STAGE_WEIGHTS, 160, "超界")
        assert progress.percent == 100.0

    def test_ready_stage_is_terminal(self):
        progress = advance(new_progress(), STAGE_READY, 100.0, "加载完成")
        assert progress.to_dict()["terminal"] is True
        assert progress.to_dict()["cancelled"] is False

    def test_cancelled_stage_is_flagged(self):
        progress = advance(new_progress(), STAGE_CANCELLED, 0.0, "已停止")
        payload = progress.to_dict()
        assert payload["terminal"] is True
        assert payload["cancelled"] is True

    def test_unknown_stage_falls_back_to_raw_key(self):
        progress = advance(LoadProgress(), "mystery", 1.0, "x")
        assert progress.to_dict()["label"] == "mystery"

    def test_progress_is_json_serializable(self):
        import json

        json.dumps(new_progress("准备").to_dict())


class TestHumanBytes:
    @pytest.mark.parametrize(
        ("size", "expected"),
        [(0, "0 B"), (512, "512 B"), (1024, "1.0 KiB"), (1024**2, "1.0 MiB"), (1024**3, "1.0 GiB")],
    )
    def test_formats_sizes(self, size: float, expected: str):
        assert human_bytes(size) == expected


def _write_shard(path, size_bytes: int) -> None:
    """写出可被 safetensors 真实读取的分片文件。"""
    import torch
    from safetensors.torch import save_file

    save_file({"weight": torch.zeros(size_bytes // 4, dtype=torch.float32)}, str(path))


class TestShardInventory:
    def test_lists_shards_with_sizes_and_tensor_counts(self, tmp_path):
        for index in range(2):
            _write_shard(tmp_path / f"model-0000{index}.safetensors", 256)
        shards, aliases = _shard_inventory(str(tmp_path))

        assert len(shards) == 2
        assert [count for _, _, count in shards] == [1, 1]
        assert all(size > 0 for _, size, _ in shards)
        assert "model-00000.safetensors" in aliases

    def test_index_file_supplies_tensor_counts(self, tmp_path):
        _write_shard(tmp_path / "model.safetensors", 256)
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model.safetensors", "b": "model.safetensors"}}),
            encoding="utf-8",
        )
        shards, _ = _shard_inventory(str(tmp_path))
        assert shards[0][2] == 2

    def test_missing_directory_yields_nothing(self, tmp_path):
        assert _shard_inventory(str(tmp_path / "nope")) == ([], {})


class TestWeightProgress:
    def test_load_file_path_reports_byte_based_percent(self, tmp_path):
        shards = [tmp_path / f"model-0000{index}.safetensors" for index in range(2)]
        for shard in shards:
            _write_shard(shard, 1024)

        events: list[tuple[str, float, str]] = []
        with weight_progress(str(tmp_path), lambda *args: events.append(args)):
            import safetensors.torch as safetensors_torch

            for shard in shards:
                safetensors_torch.load_file(str(shard))

        assert [stage for stage, _, _ in events] == [STAGE_WEIGHTS, STAGE_WEIGHTS]
        assert 30.0 < events[0][1] < events[1][1] <= 88.0
        assert "KiB" in events[-1][2]

    def test_total_is_not_double_counted_by_path_aliases(self, tmp_path):
        """同一分片以绝对路径和文件名各登记一次，总量只能算一份。"""
        _write_shard(tmp_path / "model.safetensors", 1024)

        events: list[tuple[str, float, str]] = []
        with weight_progress(str(tmp_path), lambda *args: events.append(args)):
            import safetensors.torch as safetensors_torch

            safetensors_torch.load_file(str(tmp_path / "model.safetensors"))

        assert events[-1][1] == pytest.approx(88.0)
        loaded, total = events[-1][2].removeprefix("加载权重 ").split(" / ")
        assert loaded == total

    def test_safe_open_path_is_tracked_per_tensor(self, tmp_path):
        """transformers 的主路径是 ``safe_open``，逐张量推进。"""
        import torch
        from safetensors.torch import save_file

        save_file(
            {"a": torch.zeros(4), "b": torch.zeros(4), "c": torch.zeros(4)},
            str(tmp_path / "model.safetensors"),
        )

        events: list[tuple[str, float, str]] = []
        with weight_progress(str(tmp_path), lambda *args: events.append(args)):
            import transformers.modeling_utils as modeling_utils

            with modeling_utils.safe_open(
                str(tmp_path / "model.safetensors"), framework="pt"
            ) as handle:
                for name in handle.keys():
                    handle.get_tensor(name)

        percents = [percent for _, percent, _ in events]
        assert len(events) == 3
        assert percents == sorted(percents)
        assert 30.0 < percents[0] < percents[-1] == pytest.approx(88.0)

    def test_meta_device_reads_are_not_counted(self, tmp_path, monkeypatch):
        """``device="meta"`` 只建空壳张量，不读盘，不能算进进度。

        用桩替换底层实现——部分 safetensors 版本直接拒绝 ``device="meta"``，
        这里要验的是包裹层的判断，不依赖底层是否支持。
        """
        import transformers.modeling_utils as modeling_utils

        _write_shard(tmp_path / "model.safetensors", 1024)
        sentinel = object()
        monkeypatch.setattr(modeling_utils, "safe_open", lambda *_a, **_k: sentinel)

        events: list[tuple[str, float, str]] = []
        with weight_progress(str(tmp_path), lambda *args: events.append(args)):
            assert modeling_utils.safe_open("x", framework="pt", device="meta") is sentinel

        assert events == []

    def test_restores_patched_loader(self, tmp_path):
        _write_shard(tmp_path / "model.safetensors", 256)
        import safetensors.torch as safetensors_torch

        original = safetensors_torch.load_file
        with weight_progress(str(tmp_path), lambda *_a: None):
            assert safetensors_torch.load_file is not original
        assert safetensors_torch.load_file is original

    def test_restores_loader_even_on_error(self, tmp_path):
        _write_shard(tmp_path / "model.safetensors", 256)
        import safetensors.torch as safetensors_torch

        original = safetensors_torch.load_file
        with pytest.raises(RuntimeError):
            with weight_progress(str(tmp_path), lambda *_a: None):
                raise RuntimeError("boom")
        assert safetensors_torch.load_file is original

    def test_no_reporter_is_a_noop(self, tmp_path):
        (tmp_path / "model.safetensors").write_bytes(b"x")
        import safetensors.torch as safetensors_torch

        original = safetensors_torch.load_file
        with weight_progress(str(tmp_path), None):
            assert safetensors_torch.load_file is original

    def test_empty_directory_does_not_patch(self, tmp_path):
        import safetensors.torch as safetensors_torch

        original = safetensors_torch.load_file
        with weight_progress(str(tmp_path), lambda *_a: None):
            assert safetensors_torch.load_file is original

    def test_non_weight_files_are_ignored(self, tmp_path):
        (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
        import safetensors.torch as safetensors_torch

        original = safetensors_torch.load_file
        with weight_progress(str(tmp_path), lambda *_a: None):
            assert safetensors_torch.load_file is original

    def test_progress_spans_the_whole_weights_band(self, tmp_path):
        """权重区间是 [WEIGHTS_START, WEIGHTS_END)，读满必须正好到上界。"""
        import torch
        from safetensors.torch import save_file

        save_file({"a": torch.zeros(4)}, str(tmp_path / "model.safetensors"))
        events: list[float] = []
        with weight_progress(str(tmp_path), lambda _s, p, _m: events.append(p)):
            import transformers.modeling_utils as modeling_utils

            with modeling_utils.safe_open(
                str(tmp_path / "model.safetensors"), framework="pt"
            ) as handle:
                handle.get_tensor("a")

        assert events[-1] == pytest.approx(WEIGHTS_END)
