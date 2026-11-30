from __future__ import annotations

import json

from common.state import StateStore

KEY = "model_dir"


class TestStateStore:
    def test_missing_file_loads_empty(self, tmp_path):
        store = StateStore(tmp_path / "absent.json")
        assert store.load() == {}
        assert store.get("model_dir") is None

    def test_round_trips_values(self, tmp_path):
        store = StateStore(tmp_path / "state.json")
        store.set(KEY, str(tmp_path / "models"))

        assert store.get(KEY) == str(tmp_path / "models")
        assert StateStore(tmp_path / "state.json").load() == {
            KEY: str(tmp_path / "models")
        }

    def test_set_creates_parent_directory(self, tmp_path):
        store = StateStore(tmp_path / "nested" / "deep" / "state.json")
        store.set("model_dir", "D:/models")
        assert store.path.is_file()

    def test_save_is_atomic_and_leaves_no_temp_files(self, tmp_path):
        store = StateStore(tmp_path / "state.json")
        store.save({"model_dir": "D:/models", "backend": "hf"})

        siblings = sorted(p.name for p in tmp_path.iterdir())
        assert siblings == ["state.json"]
        payload = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
        assert payload == {"backend": "hf", "model_dir": "D:/models"}

    def test_corrupt_file_degrades_to_empty(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("{ not json", encoding="utf-8")
        assert StateStore(path).load() == {}

    def test_non_object_json_degrades_to_empty(self, tmp_path):
        path = tmp_path / "state.json"
        path.write_text("[1, 2, 3]", encoding="utf-8")
        assert StateStore(path).load() == {}

    def test_unicode_paths_survive(self, tmp_path):
        store = StateStore(tmp_path / "state.json")
        store.set("model_dir", "D:\\模型\\Qwen3-4B")
        assert store.get("model_dir") == "D:\\模型\\Qwen3-4B"

    def test_remove_drops_key(self, tmp_path):
        store = StateStore(tmp_path / "state.json")
        store.set("model_dir", "D:/models")
        store.remove("model_dir")
        assert store.get("model_dir") is None

    def test_remove_unknown_key_is_noop(self, tmp_path):
        store = StateStore(tmp_path / "state.json")
        store.set("model_dir", "D:/models")
        store.remove("nope")
        assert store.get("model_dir") == "D:/models"

    def test_unwritable_location_does_not_raise(self, tmp_path):
        """持久化失败不该让请求失败——只记日志。"""
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        store = StateStore(blocker / "state.json")
        store.set("model_dir", "D:/models")
        assert store.load() == {}
