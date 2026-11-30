"""``openeval`` 命令行入口：启动守护进程。"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import sys
from typing import Never

from common.registry import SERVICES, repo_root

from .main import DaemonProcess


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openeval",
        description="启动守护进程，统一拉起并监控 OpenEval 各子系统。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="不带任何参数时启动全部子系统。",
    )
    for key, spec in SERVICES.items():
        parser.add_argument(
            spec.flag,
            dest="keys",
            action="append_const",
            const=key,
            help=f"仅启动 {spec.label}（{spec.base_url}）",
        )
    parser.add_argument("--version", action="version", version="openeval 0.1.0")
    return parser


async def _run(selected: set[str]) -> Never:
    daemon = DaemonProcess(selected, str(repo_root()))
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _on_signal() -> None:
        loop.call_soon_threadsafe(stop_event.set)

    previous_handlers = {}
    if os.name == "nt":
        # asyncio.run 默认 SIGINT 会取消主协程，console entry point 随后打印 traceback。
        # Windows 使用同一停止事件，先停止监控再清理全部子进程。
        for sig in (signal.SIGINT, signal.SIGBREAK):
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda _signum, _frame: _on_signal())
    else:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _on_signal)

    start_task = asyncio.create_task(daemon.start())
    print(f"  [daemon] OpenEval 启动中：{', '.join(sorted(selected))}", flush=True)
    print("  [daemon] Ctrl+C 停止全部服务", flush=True)

    try:
        await stop_event.wait()
    finally:
        start_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await start_task
        try:
            await daemon.shutdown()
        finally:
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)

    sys.exit(0)


def main(argv: list[str] | None = None) -> Never:
    args = _build_parser().parse_args(argv)
    selected: set[str] = set(args.keys or ())
    return asyncio.run(_run(selected or set(SERVICES)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
