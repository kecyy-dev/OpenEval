"""显式导入 MapFinBen；默认只预检，--write 才写出新 JSONL。"""

from __future__ import annotations

import argparse
import json
import sys

from evaluator.datasets import DatasetError
from evaluator.mapfin_import import SPLITS, TASKS, import_mapfin


def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="包含 MapFinAS 等五个子目录的源数据目录")
    parser.add_argument("--dest", default="data/datasets")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["valid", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--vocab", help="缺失选项集时使用的显式词表")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        report = import_mapfin(
            args.source, args.dest, tasks=tuple(args.tasks), splits=tuple(args.splits),
            dry_run=not args.write, limit=args.limit, vocab_path=args.vocab,
        )
    except (DatasetError, OSError) as exc:
        parser.exit(2, f"导入失败：{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
