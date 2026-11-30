"""跨服务冒烟检查：探测三个子系统的关键端点，并扫描日志中的 ERROR。

用法::

    uv run python scripts/smoke.py
    uv run python scripts/smoke.py -v
"""

from __future__ import annotations

import argparse
import sys

import httpx
from common.logs import read_log_tail
from common.registry import SERVICES

# (服务键, 路径)
CHECKS: list[tuple[str, str]] = [
    ("webui", "/api/health"),
    ("webui", "/api/models/status"),
    ("llm", "/health"),
    ("llm", "/ready"),
    ("llm", "/v1/models"),
    ("evaluator", "/health"),
]


def _check_endpoints(verbose: bool) -> int:
    failures = 0
    with httpx.Client(timeout=5) as client:
        for key, path in CHECKS:
            url = f"{SERVICES[key].base_url}{path}"
            try:
                resp = client.get(url, timeout=5)
                ok = resp.status_code < 500
                status = f"HTTP {resp.status_code}"
                if verbose and ok:
                    status = f"{status} {resp.text[:120]}"
            except Exception as exc:
                ok = False
                status = str(exc)
            failures += not ok
            print(f"[{'OK' if ok else '!!'}] {key:<9} {path:<24} {status}")
    return failures


def _check_logs(level: str) -> int:
    from common.registry import log_path_for

    failures = 0
    for key in SERVICES:
        path = log_path_for(key)
        result = read_log_tail(path, 200, level)
        if result.total:
            failures += 1
            print(f"[!!] {key:<9} 日志窗口内命中 {result.total} 条 {level}：{path}")
            for line in result.lines[-5:]:
                print(f"          {line}")
        else:
            print(f"[OK] {key:<9} 无 {level} 日志（{path}）")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenEval 跨服务冒烟检查")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印响应体片段")
    parser.add_argument("-l", "--level", default="ERROR", help="日志级别，默认 ERROR")
    args = parser.parse_args(argv)

    failures = _check_endpoints(args.verbose) + _check_logs(args.level)
    print(f"\n{'冒烟检查通过' if not failures else f'冒烟检查失败：{failures} 项'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
