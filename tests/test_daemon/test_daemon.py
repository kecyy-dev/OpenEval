from __future__ import annotations

import asyncio

import daemon.main as daemon_main
import pytest
from common.registry import SERVICES


class FakeProcess:
    """最小化的 asyncio.subprocess.Process 替身。"""

    def __init__(self, pid: int = 4242, returncode: int | None = None) -> None:
        self.pid = pid
        self.returncode = returncode
        self.stdout = None
        self.stderr = None
        self.terminated = False
        self.killed = False

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return self.returncode or 0


class TestDaemonProcess:
    def _daemon(self, keys):
        from daemon.main import DaemonProcess

        return DaemonProcess(set(keys), root=".")

    def test_specs_follow_selection_order(self):
        daemon = self._daemon({"evaluator", "webui"})
        assert [spec.key for spec in daemon._specs()] == ["webui", "evaluator"]

    def test_unknown_service_is_ignored(self):
        daemon = self._daemon({"webui", "does-not-exist"})
        assert [spec.key for spec in daemon._specs()] == ["webui"]

    async def test_first_start_does_not_wait_cooldown(self, monkeypatch):
        daemon = self._daemon({"llm"})
        slept: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            slept.append(seconds)

        async def fake_start(name: str) -> None:
            return None

        monkeypatch.setattr(daemon, "_start_one", fake_start)
        monkeypatch.setattr(asyncio, "sleep", fake_sleep)

        await daemon._ensure_running("llm")
        assert slept == []

    async def test_restart_waits_cooldown(self, monkeypatch):
        from daemon.main import RESTART_COOLDOWN, DaemonProcess

        daemon = DaemonProcess({"llm"}, root=".")
        daemon.procs["llm"] = FakeProcess(returncode=1)
        slept: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            slept.append(seconds)

        async def fake_start(name: str) -> None:
            return None

        monkeypatch.setattr(daemon, "_start_one", fake_start)
        monkeypatch.setattr(asyncio, "sleep", fake_sleep)

        await daemon._ensure_running("llm")
        assert slept == [RESTART_COOLDOWN]

    async def test_running_process_is_left_alone(self, monkeypatch):
        daemon = self._daemon({"llm"})
        daemon.procs["llm"] = FakeProcess(returncode=None)
        started: list[str] = []
        monkeypatch.setattr(
            daemon,
            "_start_one",
            lambda name: started.append(name) or asyncio.sleep(0),
        )

        await daemon._ensure_running("llm")
        assert started == []

    async def test_restart_rate_limit_blocks_further_starts(self, monkeypatch):
        from daemon.main import MAX_RESTART_RATE, DaemonProcess

        daemon = DaemonProcess({"llm"}, root=".")
        now = 1_000.0
        daemon._restart_counts["llm"] = [now + i for i in range(MAX_RESTART_RATE)]
        started: list[str] = []
        monkeypatch.setattr(daemon_main.time, "monotonic", lambda: now)
        monkeypatch.setattr(
            daemon,
            "_start_one",
            lambda name: started.append(name) or asyncio.sleep(0),
        )

        await daemon._ensure_running("llm")
        assert started == []

    async def test_stale_timestamps_are_pruned(self, monkeypatch):
        from daemon.main import MAX_RESTART_RATE, RATE_WINDOW, DaemonProcess

        daemon = DaemonProcess({"llm"}, root=".")
        now = 10_000.0
        daemon._restart_counts["llm"] = [now - RATE_WINDOW - 1] * MAX_RESTART_RATE
        started: list[str] = []
        monkeypatch.setattr(daemon_main.time, "monotonic", lambda: now)
        monkeypatch.setattr(
            daemon,
            "_start_one",
            lambda name: started.append(name) or asyncio.sleep(0),
        )

        await daemon._ensure_running("llm")
        assert started == ["llm"]

    async def test_shutdown_terminates_live_processes_on_posix(self, monkeypatch):
        daemon = self._daemon(list(SERVICES))
        procs = {key: FakeProcess(pid=100 + i) for i, key in enumerate(SERVICES)}
        procs["evaluator"].returncode = 0
        daemon.procs = dict(procs)

        monkeypatch.setattr(daemon_main.os, "name", "posix")
        killed: list[int] = []
        monkeypatch.setattr(
            daemon_main.subprocess, "run", lambda *a, **k: None
        )

        await daemon.shutdown()

        assert daemon._running is False
        assert not killed
        assert procs["webui"].terminated is True
        assert procs["llm"].terminated is True
        assert procs["evaluator"].terminated is False

    async def test_shutdown_uses_taskkill_on_windows(self, monkeypatch):
        daemon = self._daemon(["llm"])
        proc = FakeProcess(pid=777)
        daemon.procs = {"llm": proc}

        commands: list[list[str]] = []
        monkeypatch.setattr(daemon_main.os, "name", "nt")
        monkeypatch.setattr(
            daemon_main.subprocess, "run",
            lambda cmd, **k: commands.append(cmd),
        )

        await daemon.shutdown()

        assert commands == [["taskkill", "/PID", "777", "/T", "/F"]]
        assert proc.terminated is False


class TestCliParser:
    def test_no_args_selects_everything(self):
        from daemon.cli import _build_parser

        args = _build_parser().parse_args([])
        assert args.keys is None

    def test_flags_map_to_service_keys(self):
        from daemon.cli import _build_parser

        args = _build_parser().parse_args(["--webui", "--llm"])
        assert args.keys == ["webui", "llm"]

    def test_help_lists_every_service_flag(self):
        from daemon.cli import _build_parser

        for spec in SERVICES.values():
            assert spec.flag in _build_parser().format_help()


@pytest.mark.parametrize("argv", [["--version"]])
def test_version_flag_exits_cleanly(argv):
    from daemon.cli import _build_parser

    with pytest.raises(SystemExit) as exc:
        _build_parser().parse_args(argv)
    assert exc.value.code == 0


async def test_windows_ctrl_c_stops_monitor_before_shutdown_and_restores_handlers(monkeypatch):
    from types import SimpleNamespace

    from daemon import cli

    handlers = {}
    restored = []
    stopped = []

    class FakeDaemon:
        def __init__(self, selected, root):
            pass

        async def start(self):
            handlers[2](2, None)
            try:
                await asyncio.Event().wait()
            finally:
                stopped.append("monitor")

        async def shutdown(self):
            assert stopped == ["monitor"]
            stopped.append("children")

    def register(sig, handler):
        if callable(handler):
            handlers[sig] = handler
        else:
            restored.append((sig, handler))

    monkeypatch.setattr(cli, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(cli, "signal", SimpleNamespace(
        SIGINT=2, SIGBREAK=21, getsignal=lambda sig: f"old-{sig}", signal=register))
    monkeypatch.setattr(cli, "DaemonProcess", FakeDaemon)
    with pytest.raises(SystemExit) as exc:
        await cli._run({"evaluator"})
    assert exc.value.code == 0
    assert stopped == ["monitor", "children"]
    assert restored == [(2, "old-2"), (21, "old-21")]
