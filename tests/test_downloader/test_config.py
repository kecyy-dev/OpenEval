"""下载源解析：官方 / 镜像 / 自定义，以及环境变量锁定与持久化回填。

不触网——`resolve_source()` 只做纯计算。
"""

from __future__ import annotations

import json

import pytest
from downloader.config import (
    DEFAULT_MIRROR,
    KEY_SOURCE,
    OFFICIAL_HOST,
    SOURCE_CUSTOM,
    SOURCE_ENV,
    SOURCE_MIRROR,
    SOURCE_OFFICIAL,
    apply_persisted,
    env_endpoint,
    normalize_source,
    resolve_source,
    settings,
    source_is_pinned,
    validate_endpoint,
)


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """隔离 settings 与环境变量，避免用例互相污染、也不写真实状态文件。"""
    for key in ("HF_ENDPOINT", "OPE_DOWNLOADER_ENDPOINT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings, "state_file", str(tmp_path / "downloader.json"))
    monkeypatch.setattr(settings, "source", SOURCE_OFFICIAL)
    monkeypatch.setattr(settings, "endpoint", "")
    monkeypatch.setattr("downloader.config._env_fields", frozenset())
    monkeypatch.setattr("downloader.config._persisted_applied", False)
    return tmp_path


class TestNormalizeSource:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("official", SOURCE_OFFICIAL),
            ("mirror", SOURCE_MIRROR),
            ("custom", SOURCE_CUSTOM),
            ("  MIRROR  ", SOURCE_MIRROR),
            ("gitee", SOURCE_OFFICIAL),
            ("", SOURCE_OFFICIAL),
            (None, SOURCE_OFFICIAL),
        ],
    )
    def test_normalizes_and_falls_back(self, raw, expected) -> None:
        assert normalize_source(raw) == expected


class TestValidateEndpoint:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("https://hf-mirror.com", "https://hf-mirror.com"),
            ("https://hub.internal/", "https://hub.internal"),
            ("http://localhost:8081", "http://localhost:8081"),
            ("  ", ""),
            ("", ""),
        ],
    )
    def test_accepts(self, raw, expected) -> None:
        assert validate_endpoint(raw) == expected

    @pytest.mark.parametrize("raw", ["hf-mirror.com", "ftp://x", "//hf-mirror.com"])
    def test_rejects_non_http(self, raw) -> None:
        with pytest.raises(ValueError, match="http"):
            validate_endpoint(raw)

    def test_rejects_overlong(self) -> None:
        with pytest.raises(ValueError, match="过长"):
            validate_endpoint("https://" + "a" * 400)


class TestResolveSource:
    def test_default_is_official(self) -> None:
        resolved = resolve_source()
        assert resolved.mode == SOURCE_OFFICIAL
        assert resolved.url == ""
        assert resolved.display == OFFICIAL_HOST
        assert resolved.locked is False

    def test_mirror_preset_resolves_to_mirror_url(self) -> None:
        settings.source = SOURCE_MIRROR
        resolved = resolve_source()
        assert resolved.mode == SOURCE_MIRROR
        assert resolved.url == DEFAULT_MIRROR
        assert resolved.display == DEFAULT_MIRROR

    def test_custom_uses_stored_url(self) -> None:
        settings.source = SOURCE_CUSTOM
        settings.endpoint = "https://hub.internal"
        assert resolve_source().url == "https://hub.internal"

    def test_custom_with_broken_url_falls_back_to_official(self) -> None:
        """坏地址不该被拿去请求；退回官方源而不是抛错。"""
        settings.source = SOURCE_CUSTOM
        settings.endpoint = "not-a-url"
        resolved = resolve_source()
        assert resolved.mode == SOURCE_OFFICIAL
        assert resolved.url == ""

    def test_env_wins_and_locks(self, monkeypatch) -> None:
        monkeypatch.setenv("HF_ENDPOINT", "https://locked.invalid")
        settings.source = SOURCE_MIRROR
        resolved = resolve_source()
        assert resolved.mode == SOURCE_ENV
        assert resolved.url == "https://locked.invalid"
        assert resolved.locked is True

    def test_opeval_env_also_locks(self, monkeypatch) -> None:
        monkeypatch.setenv("OPE_DOWNLOADER_ENDPOINT", "https://ope.invalid")
        assert resolve_source().url == "https://ope.invalid"
        assert source_is_pinned() is True

    def test_hub_env_wins_over_opeval_env(self, monkeypatch) -> None:
        monkeypatch.setenv("HF_ENDPOINT", "https://hub-wins.invalid")
        monkeypatch.setenv("OPE_DOWNLOADER_ENDPOINT", "https://ope.invalid")
        assert env_endpoint() == "https://hub-wins.invalid"

    def test_settings_env_var_counts_as_pinned(self, monkeypatch) -> None:
        monkeypatch.setattr("downloader.config._env_fields", frozenset({"source"}))
        assert source_is_pinned() is True

    def test_unset_env_means_not_pinned(self) -> None:
        assert source_is_pinned() is False

    def test_to_dict_is_serializable(self) -> None:
        settings.source = SOURCE_MIRROR
        payload = resolve_source().to_dict()
        assert set(payload) == {
            "source",
            "source_label",
            "source_url",
            "source_display",
            "source_locked",
        }
        json.dumps(payload)


class TestPersistence:
    def _write(self, tmp_path, payload: dict) -> None:
        (tmp_path / "downloader.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_saved_source_is_restored(self, tmp_path, monkeypatch) -> None:
        self._write(tmp_path, {"source": SOURCE_MIRROR})
        monkeypatch.setattr(settings, "model_dir", str(tmp_path / "models"))
        (tmp_path / "models").mkdir()

        applied = apply_persisted()

        assert settings.source == SOURCE_MIRROR
        assert KEY_SOURCE in applied

    def test_saved_custom_url_is_restored(self, tmp_path, monkeypatch) -> None:
        self._write(tmp_path, {"source": SOURCE_CUSTOM, "endpoint": "https://hub.internal"})
        monkeypatch.setattr(settings, "model_dir", str(tmp_path / "models"))
        (tmp_path / "models").mkdir()

        apply_persisted()

        assert settings.source == SOURCE_CUSTOM
        assert settings.endpoint == "https://hub.internal"
        assert resolve_source().url == "https://hub.internal"

    def test_explicit_source_is_not_overwritten(self, tmp_path, monkeypatch) -> None:
        """持久化值只替换代码默认值，不覆盖调用方显式设过的。"""
        self._write(tmp_path, {"source": SOURCE_MIRROR})
        monkeypatch.setattr(settings, "model_dir", str(tmp_path / "models"))
        monkeypatch.setattr(settings, "source", SOURCE_CUSTOM)
        (tmp_path / "models").mkdir()

        apply_persisted()

        assert settings.source == SOURCE_CUSTOM

    def test_env_prevents_source_restore(self, tmp_path, monkeypatch) -> None:
        self._write(tmp_path, {"source": SOURCE_MIRROR})
        monkeypatch.setenv("HF_ENDPOINT", "https://locked.invalid")
        monkeypatch.setattr(settings, "model_dir", str(tmp_path / "models"))
        (tmp_path / "models").mkdir()

        applied = apply_persisted()

        assert settings.source == SOURCE_OFFICIAL
        assert KEY_SOURCE not in applied

    def test_corrupt_saved_url_is_dropped(self, tmp_path, monkeypatch) -> None:
        self._write(tmp_path, {"source": SOURCE_CUSTOM, "endpoint": "garbage"})
        monkeypatch.setattr(settings, "model_dir", str(tmp_path / "models"))
        (tmp_path / "models").mkdir()

        apply_persisted()

        assert settings.source == SOURCE_OFFICIAL
        assert settings.endpoint == ""

    def test_restore_only_applies_once(self, tmp_path, monkeypatch) -> None:
        self._write(tmp_path, {"source": SOURCE_MIRROR})
        monkeypatch.setattr(settings, "model_dir", str(tmp_path / "models"))
        (tmp_path / "models").mkdir()

        assert KEY_SOURCE in apply_persisted()
        settings.source = SOURCE_OFFICIAL
        assert apply_persisted() == []
        assert settings.source == SOURCE_OFFICIAL

    def test_unknown_saved_source_degrades(self, tmp_path, monkeypatch) -> None:
        self._write(tmp_path, {"source": "gitee"})
        monkeypatch.setattr(settings, "model_dir", str(tmp_path / "models"))
        (tmp_path / "models").mkdir()

        apply_persisted()

        assert settings.source == SOURCE_OFFICIAL
