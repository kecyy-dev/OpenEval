"""清空 logs/ 下的当前日志与轮转备份。"""

from __future__ import annotations

import argparse
import sys

from common.registry import DEFAULT_LOG_DIR, repo_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="清空 OpenEval 日志")
    parser.add_argument("-n", "--dry-run", action="store_true", help="只列出将被删除的文件")
    args = parser.parse_args(argv)

    log_dir = repo_root() / DEFAULT_LOG_DIR
    if not log_dir.is_dir():
        print(f"{log_dir} 不存在，无需清理。")
        return 0

    targets = sorted(log_dir.glob("*.log*"))
    if not targets:
        print(f"{log_dir} 下没有日志文件。")
        return 0

    freed = 0
    for path in targets:
        freed += path.stat().st_size
        if args.dry_run:
            print(f"将删除 {path} ({path.stat().st_size} bytes)")
        else:
            path.unlink()
            print(f"已删除 {path}")
    print(f"共 {len(targets)} 个文件，释放 {freed / 1024:.1f} KiB。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
