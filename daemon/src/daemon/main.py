"""守护进程：启动、监控并自动重启 OpenEval 子系统。"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from collections.abc import Iterable

import httpx
from common.registry import SERVICES, ServiceSpec

CHECK_INTERVAL = 5
RESTART_COOLDOWN = 3
MAX_RESTART_RATE = 5
RATE_WINDOW = 60
START_TIMEOUT = 30


class DaemonProcess:
    """管理服务生命周期：启动、监控、自动重启。"""

    def __init__(self, selected: set[str], root: str) -> None:
        self.selected = selected
        self.root = root
        self.procs: dict[str, asyncio.subprocess.Process | None] = {}
        self._running = True
        self._restart_counts: dict[str, list[float]] = {}

    def _log(self, msg: str) -> None:
        print(f"  [daemon] {msg}", flush=True)

    @staticmethod
    def _close_pipes(proc: asyncio.subprocess.Process) -> None:
        for stream in (proc.stdout, proc.stderr):
            if stream is None:
                continue
            try:
                stream.close()
            except Exception:
                pass

    async def start(self) -> None:
        """启动全部选中服务并进入监控循环。"""
        for spec in self._specs():
            await self._ensure_running(spec.key)

        while self._running:
            await asyncio.sleep(CHECK_INTERVAL)
            for spec in self._specs():
                await self._ensure_running(spec.key)

    def _specs(self) -> Iterable[ServiceSpec]:
        return [SERVICES[key] for key in SERVICES if key in self.selected]

    async def _ensure_running(self, name: str) -> None:
        proc = self.procs.get(name)
        if proc is not None and proc.returncode is None:
            return

        restarting = proc is not None
        if restarting:
            self._log(f"{name} exited (code {proc.returncode}), restarting...")
            self._close_pipes(proc)
        else:
            self._log(f"starting {name} ...")

        now = time.monotonic()
        timestamps = self._restart_counts.setdefault(name, [])
        timestamps[:] = [t for t in timestamps if now - t < RATE_WINDOW]

        if len(timestamps) >= MAX_RESTART_RATE:
            self._log(f"{name}: rate limit exceeded, skipping restart")
            return

        timestamps.append(now)
        # 冷却只针对重启，首次启动无需等待。
        if restarting:
            await asyncio.sleep(RESTART_COOLDOWN)
        await self._start_one(name)

    async def _wait_healthy(self, spec: ServiceSpec, proc: asyncio.subprocess.Process) -> bool:
        loop = asyncio.get_running_loop()
        deadline = time.monotonic() + START_TIMEOUT
        while time.monotonic() < deadline:
            if proc.returncode is not None:
                self._log(f"{spec.key} exited (code {proc.returncode}) before becoming healthy")
                return False
            try:
                resp = await asyncio.wait_for(
                    loop.run_in_executor(
                        None, lambda: httpx.get(spec.health_url, timeout=3)
                    ),
                    timeout=4,
                )
                if resp.status_code < 500:
                    self._log(f"{spec.key} is healthy (HTTP {resp.status_code})")
                    return True
            except Exception:
                pass
            await asyncio.sleep(1)
        self._log(f"{spec.key}: health check timed out after {START_TIMEOUT}s")
        return False

    async def _start_one(self, name: str) -> None:
        spec = SERVICES[name]
        # 启动入口已同步全部 workspace 包，子服务只复用环境，避免并发改写依赖。
        cmd = ["uv", "run", "--frozen", "--no-sync", "--package", spec.package,
               "python", "-m", spec.module]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=self.root,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            self.procs[name] = proc
            self._log(f"{spec.key} spawned (PID {proc.pid}), waiting for health...")

            if await self._wait_healthy(spec, proc):
                self._log(f"{spec.key} ready (PID {proc.pid})")
                self._log(f"{spec.label}: {spec.base_url}")
            else:
                self._log(f"{spec.key} failed to start, will retry")
                self._close_pipes(proc)
        except FileNotFoundError:
            self._log("ERROR: uv not found")
        except Exception as exc:
            self._log(f"ERROR: failed to start {name}: {exc}")

    async def shutdown(self) -> None:
        """优雅关闭全部托管服务后返回。"""
        self._running = False
        for name, proc in self.procs.items():
            if proc is None or proc.returncode is not None:
                continue
            self._log(f"stopping {name} (PID {proc.pid}) ...")
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        capture_output=True,
                    )
                else:
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=8)
                except TimeoutError:
                    proc.kill()
                    await proc.wait()
            except Exception:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
            self._close_pipes(proc)
            self._log(f"{name} stopped")
