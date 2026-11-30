from __future__ import annotations

from pathlib import Path

from common.registry import (
    CORS_ORIGINS,
    LOG_BACKUP_COUNT,
    LOG_FORMAT,
    LOG_MAX_BYTES,
    SERVICE_KEYS,
    SERVICES,
    log_path_for,
    repo_root,
)


class TestServiceRegistry:
    def test_expected_services(self):
        assert set(SERVICE_KEYS) == {"webui", "llm", "evaluator", "downloader"}

    def test_ports_are_unique(self):
        ports = [spec.port for spec in SERVICES.values()]
        assert len(ports) == len(set(ports))

    def test_urls(self):
        assert SERVICES["webui"].health_url == "http://127.0.0.1:20080/api/health"
        assert SERVICES["llm"].base_url == "http://127.0.0.1:20001"
        assert SERVICES["evaluator"].health_url == "http://127.0.0.1:20002/health"
        assert SERVICES["downloader"].health_url == "http://127.0.0.1:20003/health"

    def test_flags_are_unique(self):
        flags = [spec.flag for spec in SERVICES.values()]
        assert sorted(flags) == ["--dl", "--eval", "--llm", "--webui"]

    def test_log_files_are_distinct(self):
        paths = {key: log_path_for(key) for key in SERVICES}
        assert len(set(paths.values())) == len(SERVICES)
        assert all(p.parent.name == "logs" for p in paths.values())


class TestConstants:
    def test_rotation_is_bounded(self):
        assert 0 < LOG_MAX_BYTES <= 50 * 1024 * 1024
        assert 0 < LOG_BACKUP_COUNT <= 10

    def test_log_format_matches_level_regex(self):
        assert "levelname" in LOG_FORMAT
        assert "asctime" in LOG_FORMAT

    def test_cors_origins_are_localhost_only(self):
        assert CORS_ORIGINS
        assert all(o.startswith("http://127.0.0.1:") or o.startswith("http://localhost:")
                   for o in CORS_ORIGINS)
        assert "*" not in CORS_ORIGINS


class TestRepoRoot:
    def test_points_at_workspace_root(self):
        root = repo_root()
        assert (root / "pyproject.toml").is_file()
        assert (root / "apps").is_dir()
        assert isinstance(root, Path)
