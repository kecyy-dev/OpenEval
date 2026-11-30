"""MapFinBen 五任务多 split 的显式导入；全部预检通过才写入新文件。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .datasets import MAX_DATASET_BYTES, parse_sample
from .mapfin_protocol import PROTOCOL, strict_choice
from .normalize import get_profile
from .normalize.build import NormalizeError, NormalizeRequest, _run
from .scoring import ScoringError

TASKS = ("AS", "QA", "SA", "TC", "TS")
SPLITS = ("train", "valid", "test")


def import_mapfin(
    source_root: str | Path,
    dataset_dir: str | Path,
    *,
    tasks: tuple[str, ...] = TASKS,
    splits: tuple[str, ...] = ("valid", "test"),
    dry_run: bool = True,
    limit: int = 0,
    vocab_path: str | Path | None = None,
) -> dict[str, Any]:
    """检查官方布局并导入，不覆盖任何已有文件；limit 仅允许预检。"""
    source = Path(source_root).resolve()
    destination = Path(dataset_dir).resolve()
    if not source.is_dir():
        raise NormalizeError(f"源目录不存在：{source}")
    if destination == source or source in destination.parents:
        raise NormalizeError("输出目录不能位于原始数据目录中")
    if not tasks or not splits or set(tasks) - set(TASKS) or set(splits) - set(SPLITS):
        raise NormalizeError("必须选择有效的 MapFinBen 任务和 split")
    if limit < 0 or (limit and not dry_run):
        raise NormalizeError("limit 只允许用于 dry_run 预检")
    jobs: list[tuple[Path, list[str]]] = []
    reports: list[dict[str, Any]] = []
    for task in dict.fromkeys(tasks):
        profile = get_profile(f"mapfin_{task}")
        for split in dict.fromkeys(splits):
            path = source / f"MapFin{task}" / f"MapFin{task}_{split}.json"
            if source not in path.resolve().parents:
                raise NormalizeError("源文件符号链接越出指定目录")
            request = NormalizeRequest(
                source=path,
                output_name=f"mapfin_{task.lower()}_{split}",
                dataset_dir=destination,
                profile_id=profile.id,
                preserve_source_choices=True,
                vocab_path=vocab_path,
                limit=limit,
            )
            report, lines = _run(request, dry_run=True)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            payload = report.to_json()
            payload["source_sha256"] = digest
            payload["split"] = split
            if report.choices.duplicate_ids or report.choices.answer_outside_choices:
                payload["ok"] = False
            output = Path(report.output)
            payload["output_exists"] = output.exists()
            if not dry_run and output.exists():
                raise NormalizeError(f"输出已存在，拒绝覆盖：{output}")
            converted: list[str] = []
            execution_errors: list[str] = []
            for index, line in enumerate(lines):
                row = json.loads(line)
                row.update(scoring_protocol=PROTOCOL, split=split, source_sha256=digest)
                sample = parse_sample(row, idx=index, line_no=index + 1)
                if profile.is_classification:
                    try:
                        strict_choice("", sample)
                    except ScoringError as exc:
                        execution_errors.append(str(exc))
                converted.append(json.dumps(row, ensure_ascii=False))
            payload["execution_errors"] = execution_errors[:20]
            payload["n_invalid"] = len(execution_errors)
            if execution_errors:
                payload["ok"] = False
            if sum(len(line.encode("utf-8")) + 1 for line in converted) > MAX_DATASET_BYTES:
                raise NormalizeError(f"{path.name} 加入来源信息后超过数据集体积上限")
            if not dry_run and not payload["ok"]:
                raise NormalizeError(f"{path.name} 校验未通过：{payload}")
            reports.append(payload)
            jobs.append((output, converted))
    if not dry_run:
        destination.mkdir(parents=True, exist_ok=True)
        created: list[Path] = []
        try:
            for output, lines in jobs:
                with output.open("x", encoding="utf-8", newline="\n") as handle:
                    created.append(output)
                    handle.writelines(f"{line}\n" for line in lines)
        except Exception:
            for output in created:
                output.unlink()  # 仅清理由本次调用独占新建的未完成产物。
            raise
    return {
        "dry_run": dry_run,
        "scoring_protocol": PROTOCOL,
        "ok": all(report["ok"] for report in reports),
        "datasets": reports,
    }
