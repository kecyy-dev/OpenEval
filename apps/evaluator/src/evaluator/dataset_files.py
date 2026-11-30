"""数据文件原样上传与下载；新文件独占发布，不覆盖已有数据。"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from .datasets import MAX_DATASET_BYTES, DatasetError


def validate_filename(filename: str) -> str:
    """只接受单个跨平台合法的 JSON / JSONL 文件名，保留中文名称。"""
    if (not filename or len(filename) > 200 or filename != filename.strip()
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', filename)
            or filename.startswith(".") or ".." in filename
            or Path(filename).suffix.lower() not in {".json", ".jsonl"}
            or filename.split(".")[0].upper() in {
                "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10)),
            }):
        raise DatasetError("请使用合法的 JSON 或 JSONL 文件名，不含路径或特殊字符")
    return filename


def _invalid_constant(value: str) -> None:
    raise ValueError(f"不支持非标准 JSON 值 {value}")


def save_upload(directory: Path, filename: str, raw: bytes) -> dict[str, Any]:
    """校验 UTF-8 JSON 语法后原样保存；并发同名上传只有一个成功。"""
    validate_filename(filename)
    if len(raw) > MAX_DATASET_BYTES:
        raise DatasetError("文件超过 100 MB，请先拆分")
    try:
        text = raw.decode("utf-8-sig")
        if filename.lower().endswith(".jsonl"):
            count = 0
            for line_no, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line, parse_constant=_invalid_constant)
                except ValueError as exc:
                    raise DatasetError(f"第 {line_no} 行 JSON 无效：{exc}") from exc
                if not isinstance(record, dict):
                    raise DatasetError(f"第 {line_no} 行不是 JSON 对象")
                count += 1
            if not count:
                raise DatasetError("文件为空，没有数据记录")
        else:
            data = json.loads(text, parse_constant=_invalid_constant)
            if not isinstance(data, (dict, list)):
                raise DatasetError("JSON 数据集顶层必须是对象或数组")
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise DatasetError(f"无法解析 UTF-8 数据：{exc}") from exc
    base = directory.resolve()
    base.mkdir(parents=True, exist_ok=True)
    target = base / filename
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=base, prefix=".upload-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(raw)
        if os.name == "nt":
            os.rename(temporary, target)
        else:
            os.link(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"file": filename, "size_bytes": len(raw)}


def download_source(directory: Path, file: str) -> Path:
    """下载范围仅限数据集目录内的 JSON / JSONL，包含子目录。"""
    base = directory.resolve()
    relative = Path(file)
    path = (base / relative).resolve()
    if (relative.is_absolute() or not path.is_relative_to(base) or path == base
            or ":" in file or "\\" in file
            or path.suffix.lower() not in {".json", ".jsonl"}):
        raise DatasetError("只能下载数据集目录内的 JSON 或 JSONL 文件")
    if not path.is_file():
        raise FileNotFoundError(file)
    return path
