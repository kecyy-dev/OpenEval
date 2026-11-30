"""只读扫描与全量字段检查，映射结果以新 JSONL 发布，绝不覆盖源文件。"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from .datasets import (
    INPUT_KEYS,
    MAX_DATASET_BYTES,
    REFERENCE_KEYS,
    DatasetError,
    parse_sample,
    validate_dataset_id,
)


class SourceRequest(BaseModel):
    root: int = Field(ge=0)
    file: str = Field(min_length=1, max_length=1000)
    record_path: str = ""


class MappingRule(BaseModel):
    source: str = ""
    target: str = Field(min_length=1, max_length=100, pattern=r"^[^\x00-\x1f]+$")
    kind: Literal["field", "sequence", "constant", "affix"] = "field"
    transform: Literal["copy", "text", "json", "join"] = "copy"
    separator: str = Field(default="\n", max_length=100)
    prefix: str = Field(default="", max_length=10000)
    suffix: str = Field(default="", max_length=10000)
    start: int = Field(default=1, ge=0, le=10**15)
    step: int = Field(default=1, ge=1, le=10**9)
    width: int = Field(default=0, ge=0, le=20)
    value: Any = None


class MappingRequest(SourceRequest):
    fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    rules: list[MappingRule] = Field(min_length=1, max_length=100)
    dataset_id: str = Field(min_length=1, max_length=120)
    output_format: Literal["json", "jsonl"] = "jsonl"


def _pointer(parts: list[str]) -> str:
    return "/" + "/".join(part.replace("~", "~0").replace("/", "~1") for part in parts)


def _get(record: Any, pointer: str) -> Any:
    if not pointer:
        return record
    if not pointer.startswith("/"):
        raise DatasetError("字段路径必须使用 JSON Pointer")
    value = record
    for part in pointer[1:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(value, dict) or key not in value:
            raise DatasetError(f"缺少字段：{pointer}")
        value = value[key]
    return value


def _root(roots: list[Path], index: int) -> Path:
    if index >= len(roots):
        raise DatasetError("无效的源目录")
    return roots[index].resolve()


def _source(roots: list[Path], request: SourceRequest) -> Path:
    base = _root(roots, request.root)
    relative = Path(request.file)
    path = (base / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(base) or path == base:
        raise DatasetError("源文件必须在配置的数据目录内")
    if path.suffix.lower() not in {".json", ".jsonl"} or not path.is_file():
        raise DatasetError("请选择存在的 JSON 或 JSONL 文件")
    return path


def catalog(roots: list[Path], query: str = "") -> dict[str, Any]:
    """仅在明确配置的源目录下递归检索；不跟随目录链接。"""
    files: list[dict[str, Any]] = []
    truncated = False
    for index, raw_root in enumerate(roots):
        base = raw_root.resolve()
        if not base.is_dir():
            continue
        for directory, subdirs, names in os.walk(base, followlinks=False):
            subdirs[:] = sorted(
                name for name in subdirs if not name.startswith(".")
                and not (Path(directory) / name).is_symlink()
                and (Path(directory) / name).resolve().is_relative_to(base)
            )
            for name in sorted(names):
                path = Path(directory) / name
                if path.suffix.lower() not in {".json", ".jsonl"}:
                    continue
                relative = path.relative_to(base).as_posix()
                if query.casefold() not in relative.casefold():
                    continue
                try:
                    if not path.resolve().is_relative_to(base):
                        continue
                    size = path.stat().st_size
                except OSError:
                    continue
                files.append({"root": index, "file": relative, "size_bytes": size})
                if len(files) >= 500:
                    truncated = True
                    break
            if truncated:
                break
        if truncated:
            break
    return {"roots": [str(path.resolve()) for path in roots], "files": files,
            "truncated": truncated, "max_bytes": MAX_DATASET_BYTES}


def _read(roots: list[Path], request: SourceRequest) -> tuple[list[dict], str, list[str]]:
    path = _source(roots, request)
    with path.open("rb") as stream:
        raw = stream.read(MAX_DATASET_BYTES + 1)
    if len(raw) > MAX_DATASET_BYTES:
        raise DatasetError("源文件超过 100 MB，请先拆分")
    fingerprint = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8-sig")
        containers: list[str] = []
        if path.suffix.lower() == ".jsonl":
            records = []
            for line_no, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except ValueError as exc:
                    raise DatasetError(f"第 {line_no} 行 JSON 无效：{exc}") from exc
        else:
            data = json.loads(text)
            if isinstance(data, dict):
                containers = [_pointer([key]) for key, val in data.items() if isinstance(val, list)]
            if request.record_path:
                data = _get(data, request.record_path)
            elif containers:
                return [], fingerprint, containers
            records = data if isinstance(data, list) else [data]
    except (ValueError, UnicodeError) as exc:
        raise DatasetError(f"无法解析 UTF-8 数据：{exc}") from exc
    if not records:
        raise DatasetError("数据为空，没有可映射的记录")
    for index, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise DatasetError(f"第 {index} 条不是 JSON 对象，无法按字段映射")
    return records, fingerprint, containers


def _fields(record: dict, prefix: list[str] | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in record.items():
        parts = [*(prefix or []), key]
        result[_pointer(parts)] = value
        if isinstance(value, dict) and len(parts) < 8:
            result.update(_fields(value, parts))
    return result


def analyze(roots: list[Path], request: SourceRequest) -> dict[str, Any]:
    records, fingerprint, containers = _read(roots, request)
    present: Counter = Counter()
    empty: Counter = Counter()
    kinds: dict[str, set] = {}
    for record in records:
        for field, value in _fields(record).items():
            present[field] += 1
            if value is None or value == "" or value == [] or value == {}:
                empty[field] += 1
            kinds.setdefault(field, set()).add(type(value).__name__)
    fields = [{"path": key, "present": count, "missing": len(records) - count,
               "empty": empty[key], "types": sorted(kinds[key])}
              for key, count in sorted(present.items())]
    suggested = []
    for target, aliases in (("question", INPUT_KEYS), ("reference", REFERENCE_KEYS)):
        source = next((_pointer([key]) for key in aliases if _pointer([key]) in present), "")
        suggested.append({"source": source, "target": target, "transform": "copy"})
    return {"count": len(records), "fingerprint": fingerprint, "containers": containers,
            "fields": fields, "samples": records[:3], "suggested_rules": suggested}


def records_preview(roots: list[Path], request: SourceRequest, offset: int = 0,
                    limit: int = 10) -> dict[str, Any]:
    """分页预览原始记录，不要求数据已匹配评测字段。"""
    records, fingerprint, containers = _read(roots, request)
    rows = records[offset:offset + limit]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    return {"total": len(records), "offset": offset, "limit": limit,
            "records": rows, "fields": fields, "containers": containers,
            "fingerprint": fingerprint}


def check_fields(roots: list[Path], request: SourceRequest) -> dict[str, Any]:
    """全量检查对象字段的存在性；空值独立统计，数组内部不展开。"""
    records, fingerprint, containers = _read(roots, request)
    stats: dict[str, dict[str, Any]] = {}

    def fields(record: dict) -> dict[str, Any]:
        result: dict[str, Any] = {}
        pending = [([], record)]
        while pending:
            prefix, obj = pending.pop()
            for key, value in obj.items():
                parts = [*prefix, key]
                result[_pointer(parts)] = value
                if isinstance(value, dict):
                    pending.append((parts, value))
        return result

    for index, record in enumerate(records, 1):
        for path, value in fields(record).items():
            stat = stats.setdefault(path, {"path": path, "present": 0, "nulls": 0,
                                          "empty": 0, "types": set(), "present_rows": [],
                                          "missing_rows": []})
            stat["present"] += 1
            stat["nulls"] += value is None
            stat["empty"] += value == "" or value == [] or value == {}
            stat["types"].add(type(value).__name__)
            if len(stat["present_rows"]) < 20:
                stat["present_rows"].append(index)
    total = len(records)
    partial = {path for path, stat in stats.items() if stat["present"] < total}
    needs_examples = set(partial)
    affected_rows = 0
    for index, record in enumerate(records, 1):
        present = fields(record)
        affected_rows += len(present) < len(stats)
        for path in needs_examples - present.keys():
            stats[path]["missing_rows"].append(index)
            if len(stats[path]["missing_rows"]) >= 20:
                needs_examples.remove(path)
    rows = [{**stat, "types": sorted(stat["types"]), "missing": total - stat["present"],
             "isolated": total > 1 and stat["present"] == 1}
            for path, stat in sorted(stats.items())]
    return {"total": total, "field_count": len(rows), "fields": rows,
            "consistent": total > 0 and not partial, "affected_rows": affected_rows,
            "partial_fields": len(partial), "isolated_fields": sum(r["isolated"] for r in rows),
            "containers": containers, "fingerprint": fingerprint, "row_examples_limit": 20}


def _transform(value: Any, rule: MappingRule) -> Any:
    if value is None:
        raise DatasetError(f"字段 {rule.source} 为空")
    if rule.transform == "json":
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if rule.transform == "join":
        if not isinstance(value, list) or any(isinstance(v, (dict, list)) for v in value):
            raise DatasetError(f"字段 {rule.source} 必须是标量数组才能拼接")
        return rule.separator.join(str(v) for v in value)
    if rule.transform == "text":
        if isinstance(value, (dict, list)):
            raise DatasetError(f"字段 {rule.source} 是对象或数组，请选择 JSON 或数组拼接")
        return str(value)
    return value


def _apply_rule(record: dict, rule: MappingRule, index: int) -> Any:
    if rule.kind == "sequence":
        number = str(rule.start + index * rule.step).zfill(rule.width)
        return f"{rule.prefix}{number}{rule.suffix}"
    if rule.kind == "constant":
        return rule.value
    if not rule.source:
        raise DatasetError(f"字段 {rule.target} 尚未选择原字段")
    value = _transform(_get(record, rule.source), rule)
    if rule.kind == "affix":
        if isinstance(value, (list, dict)):
            raise DatasetError(f"字段 {rule.source} 不是文本或标量，请先选择 JSON 文本转换")
        return f"{rule.prefix}{value}{rule.suffix}"
    return value


def _evaluation_ready(records: list[dict]) -> bool:
    try:
        for index, record in enumerate(records):
            sample = parse_sample(record, index, index + 1)
            if not sample.question.strip() or not sample.reference.strip():
                return False
    except DatasetError:
        return False
    return bool(records)


def _mapped(roots: list[Path], request: MappingRequest) -> tuple[list[dict], list[dict], int]:
    validate_dataset_id(request.dataset_id)
    targets = [rule.target for rule in request.rules]
    if len(set(targets)) != len(targets):
        raise DatasetError("目标字段名称重复")
    if any(target != target.strip() or not target.strip() for target in targets):
        raise DatasetError("字段名称不能为空或含首尾空格")
    records, fingerprint, _ = _read(roots, request)
    if fingerprint != request.fingerprint:
        raise DatasetError("源文件已变化，请重新检查字段并预览")
    if not records:
        raise DatasetError("请选择 JSON 记录数组路径")
    output, errors = [], []
    invalid = 0
    for index, record in enumerate(records, 1):
        try:
            mapped = {rule.target: _apply_rule(record, rule, index - 1)
                      for rule in request.rules}
            if {"question", "reference"}.issubset(mapped):
                for key in ("question", "reference"):
                    if isinstance(mapped[key], str) and not mapped[key].strip():
                        raise DatasetError(f"目标字段 {key} 为空")
                parse_sample(mapped, index - 1, index)
            json.dumps(mapped, allow_nan=False)
            output.append(mapped)
        except (DatasetError, ValueError, TypeError) as exc:
            invalid += 1
            if len(errors) < 20:
                errors.append({"row": index, "message": str(exc)})
    return output, errors, invalid


def preview(roots: list[Path], request: MappingRequest) -> dict[str, Any]:
    output, errors, invalid = _mapped(roots, request)
    return {"total": len(output) + invalid, "valid": len(output), "invalid": invalid,
            "errors": errors, "samples": output[:5], "can_build": invalid == 0,
            "evaluation_ready": invalid == 0 and _evaluation_ready(output)}


def build(roots: list[Path], dataset_dir: Path, request: MappingRequest) -> dict[str, Any]:
    output, errors, invalid = _mapped(roots, request)
    if invalid:
        raise DatasetError(f"{invalid} 条记录字段不完整或类型不兼容；第 {errors[0]['row']} 条："
                           f"{errors[0]['message']}。未写入任何数据。")
    base = dataset_dir.resolve()
    base.mkdir(parents=True, exist_ok=True)
    target = base / f"{request.dataset_id}.{request.output_format}"
    if target.exists() or target.is_symlink():
        raise DatasetError("同名数据集已存在，请使用新名称")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=base,
                                         prefix=".mapping-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            if request.output_format == "json":
                json.dump(output, stream, ensure_ascii=False, allow_nan=False, indent=2)
            else:
                for row in output:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if stream.tell() > MAX_DATASET_BYTES:
                raise DatasetError("映射输出超过 100 MB，请拆分源数据")
        # Windows rename 不覆盖现有目标；POSIX link 同样以独占方式原子发布。
        if os.name == "nt":
            os.rename(temporary, target)
        else:
            os.link(temporary, target)
    except FileExistsError as exc:
        raise DatasetError("同名数据集已存在，请使用新名称") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"type": "dataset", "dataset_id": request.dataset_id, "path": str(target),
            "count": len(output), "source": request.model_dump(),
            "evaluation_ready": _evaluation_ready(output),
            "size_bytes": target.stat().st_size}
