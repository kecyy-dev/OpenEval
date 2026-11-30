from __future__ import annotations

from pathlib import Path

from common.logs import (
    configure_file_logging,
    filter_by_level,
    normalize_level,
    read_log_tail,
)

SAMPLE = (
    "2026-01-01 10:00:00 | INFO     | svc     | started\n"
    "2026-01-01 10:00:01 | ERROR    | svc     | boom\n"
    "Traceback (most recent call last):\n"
    "  File \"x.py\", line 1\n"
    "RuntimeError: boom\n"
    "2026-01-01 10:00:02 | WARNING  | svc     | slow\n"
)


class TestNormalizeLevel:
    def test_uppercases(self):
        assert normalize_level("error") == "ERROR"

    def test_none_and_blank(self):
        assert normalize_level(None) == ""
        assert normalize_level("  ") == ""

    def test_unknown_value_disables_filtering(self):
        assert normalize_level("WARN") == ""


class TestFilterByLevel:
    def test_no_level_keeps_everything(self):
        lines = SAMPLE.splitlines()
        assert filter_by_level(lines, "") == lines
        assert filter_by_level(lines, None) == lines

    def test_keeps_continuation_lines(self):
        kept = filter_by_level(SAMPLE.splitlines(), "ERROR")
        assert kept == [
            "2026-01-01 10:00:01 | ERROR    | svc     | boom",
            "Traceback (most recent call last):",
            '  File "x.py", line 1',
            "RuntimeError: boom",
        ]

    def test_warning_does_not_leak_error_lines(self):
        kept = filter_by_level(SAMPLE.splitlines(), "WARNING")
        assert kept == ["2026-01-01 10:00:02 | WARNING  | svc     | slow"]

    def test_colon_style_lines_without_timestamp(self):
        lines = ["INFO: a", "ERROR: b", "WARNING: c", "ERROR: d"]
        assert filter_by_level(lines, "ERROR") == ["ERROR: b", "ERROR: d"]

    def test_unrecognised_level_yields_nothing(self):
        assert filter_by_level(SAMPLE.splitlines(), "WARN") == SAMPLE.splitlines()

    def test_does_not_mutate_input(self):
        lines = SAMPLE.splitlines()
        filter_by_level(lines, "INFO")
        assert lines == SAMPLE.splitlines()


class TestReadLogTail:
    def _write(self, tmp_path: Path, text: str) -> Path:
        path = tmp_path / "svc.log"
        path.write_text(text, encoding="utf-8")
        return path

    def test_missing_file(self, tmp_path):
        result = read_log_tail(tmp_path / "nope.log", 10)
        assert result.lines == []
        assert result.total == 0
        assert result.scanned == 0
        assert result.truncated is False

    def test_returns_last_tail_lines(self, tmp_path):
        path = self._write(tmp_path, "\n".join(f"line{i}" for i in range(100)))
        result = read_log_tail(path, 5)
        assert result.lines == ["line95", "line96", "line97", "line98", "line99"]
        assert result.total == 20
        assert result.scanned == 20
        assert result.truncated is True

    def test_short_file_is_not_truncated(self, tmp_path):
        path = self._write(tmp_path, "a\nb\nc\n")
        result = read_log_tail(path, 100)
        assert result.lines == ["a", "b", "c"]
        assert result.truncated is False

    def test_filter_runs_inside_the_scan_window(self, tmp_path):
        path = self._write(tmp_path, SAMPLE)
        result = read_log_tail(path, 10, "ERROR")
        assert result.total == 4
        assert result.lines[0].endswith("boom")

    def test_window_multiplier_is_configurable(self, tmp_path):
        path = self._write(tmp_path, "\n".join(f"line{i}" for i in range(100)))
        assert read_log_tail(path, 5, window_multiplier=2).total == 10
        assert read_log_tail(path, 5, window_multiplier=8).total == 40


class TestConfigureFileLogging:
    def test_creates_file_and_is_idempotent(self, tmp_path):
        log_file = tmp_path / "nested" / "svc.log"
        logger = configure_file_logging("test.svc", log_file, "DEBUG")
        handler_count = len(logger.handlers)
        again = configure_file_logging("test.svc", log_file, "DEBUG")

        assert logger is again
        assert len(again.handlers) == handler_count
        assert log_file.parent.is_dir()

    def test_writes_records_to_file(self, tmp_path):
        import logging

        log_file = tmp_path / "svc.log"
        logger = configure_file_logging("test.write", log_file, "ERROR")
        try:
            logger.error("something broke")
            for handler in logger.handlers:
                handler.flush()
            content = log_file.read_text(encoding="utf-8")
            assert "something broke" in content
            assert "ERROR" in content
        finally:
            for handler in list(logger.handlers):
                handler.close()
                logger.removeHandler(handler)
            logging.Logger.manager.loggerDict.pop("test.write", None)
            logging.Logger.manager.loggerDict.pop("test.svc", None)
