"""本地 JSONL 数据集读取。

设计约束（见 docs/roadmap-p0.md 阶段 2）：

- **只读本地文件**，绝不自动下载。数据集需用户自行放入
  ``OPE_EVALUATOR_DATASET_DIR``（默认 ``data/datasets``）。
- **防目录穿越**：``dataset_id`` 是文件名而非路径，用白名单正则 + resolve 后的
  父目录校验双重拦截。
- **一次性读入内存**：单文件上限 100 MB，超限直接报错提示拆分，避免为超大
  文件提前引入流式复杂度。
- **idx 是有效样本序号**（0 起连续），不是文件行号。这样空行与注释行不会让
  ``progress`` 的分母与实际样本数脱节。
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger("evaluator.datasets")

#: 单个数据集文件的大小上限。
MAX_DATASET_BYTES = 100 * 1024 * 1024

#: 数据集 id 只允许这些字符：不含路径分隔符、不含 ``..``，且首尾都是字母数字。
#: 尾部不允许 ``.``/``-`` 是为了避开 Win32 会静默剥掉结尾点的坑。
_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")

#: 输入字段的识别顺序，取第一个命中的键。
#:
#: ``query`` 必须排在 ``text`` 前面：MapFinBen 一类数据集同时带 ``query``
#: （任务指令 + 输入文本）与 ``text``（裸输入文本），两者都命中时只有 ``query``
#: 是正确的送模型内容。``text`` 垫底是为了兼容只带裸文本的老数据集。
INPUT_KEYS: tuple[str, ...] = ("query", "question", "prompt", "input", "text")

#: 参考答案字段的识别顺序，取第一个命中的键。
REFERENCE_KEYS: tuple[str, ...] = ("answer", "reference", "target", "label", "output")


class DatasetError(ValueError):
    """数据集相关失败。"""


class DatasetNotFoundError(DatasetError):
    def __init__(self, dataset_id: str, directory: Path) -> None:
        super().__init__(f"数据集不存在：{dataset_id}（在 {directory} 下查找）")
        self.dataset_id = dataset_id


class DatasetParseError(DatasetError):
    """jsonl 解析失败。``line_no`` 是 1 起的文件行号。"""

    def __init__(self, message: str, line_no: int) -> None:
        super().__init__(f"第 {line_no} 行：{message}")
        self.line_no = line_no
        self.message = message


class DatasetTooLargeError(DatasetError):
    def __init__(self, dataset_id: str, size: int) -> None:
        mib = size / 1024 / 1024
        super().__init__(
            f"数据集 {dataset_id} 有 {mib:.1f} MB，超过 {MAX_DATASET_BYTES // 1024 // 1024} MB "
            "上限。请拆分成多个文件分别评测 —— 当前实现一次性读入内存，不做自动分片。"
        )
        self.dataset_id = dataset_id
        self.size = size


@dataclass(frozen=True)
class Sample:
    """一个评测样本。

    ``idx`` 由数据集分配（0 起连续），不是文件行号。``metadata`` 是除输入与
    参考答案之外的全部原始字段，自定义指标可从中取数据。
    """

    idx: int
    question: str
    reference: str
    metadata: dict[str, Any] = field(default_factory=dict)


class Dataset(Protocol):
    """数据集协议。为将来接 lm_eval 预留，届时是新增实现而非改动。"""

    id: str

    @property
    def total(self) -> int: ...

    def sample(self, idx: int) -> Sample: ...


def validate_dataset_id(dataset_id: str) -> str:
    """校验数据集 id，拒绝一切路径形态的输入。"""
    if not dataset_id or not _DATASET_ID_RE.match(dataset_id):
        raise DatasetError(
            f"非法数据集 id：{dataset_id!r}。只允许字母、数字、点、下划线与连字符，"
            "且必须以字母或数字开头；不接受绝对路径与 ..。"
        )
    if ".." in dataset_id:
        raise DatasetError(f"非法数据集 id：{dataset_id!r}，不允许包含 ..")
    return dataset_id


def _pick(record: dict[str, Any], keys: tuple[str, ...]) -> Any:
    """按 ``keys`` 顺序取第一个存在且非 None 的值。"""
    for key in keys:
        if key in record and record[key] is not None:
            return record[key]
    return None


def _as_text(value: Any, role: str, line_no: int) -> str:
    """字段转字符串；数字等标量允许，非标量报错。"""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return str(value)
    raise DatasetParseError(
        f"{role}字段必须是字符串或数字，实际是 {type(value).__name__}", line_no
    )


def parse_sample(record: dict[str, Any], idx: int, line_no: int) -> Sample:
    """从一条 jsonl 记录构造 ``Sample``。"""
    raw_input = _pick(record, INPUT_KEYS)
    if raw_input is None:
        raise DatasetParseError(
            f"缺少输入字段（尝试过 {', '.join(INPUT_KEYS)}），实际字段：{sorted(record)}",
            line_no,
        )
    raw_reference = _pick(record, REFERENCE_KEYS)
    if raw_reference is None:
        raise DatasetParseError(
            f"缺少参考答案字段（尝试过 {', '.join(REFERENCE_KEYS)}），实际字段：{sorted(record)}",
            line_no,
        )

    consumed = {*INPUT_KEYS, *REFERENCE_KEYS}
    metadata = {k: v for k, v in record.items() if k not in consumed and v is not None}
    return Sample(
        idx=idx,
        question=_as_text(raw_input, "输入", line_no),
        reference=_as_text(raw_reference, "参考答案", line_no),
        metadata=metadata,
    )


@dataclass(frozen=True)
class JsonlDataset:
    """一次性读入内存的 JSONL 数据集。"""

    id: str
    path: Path
    samples: list[Sample]

    @property
    def total(self) -> int:
        return len(self.samples)

    def sample(self, idx: int) -> Sample:
        try:
            return self.samples[idx]
        except IndexError:
            raise DatasetError(
                f"样本序号越界：{idx}，数据集 {self.id} 共 {len(self.samples)} 条"
            ) from None

    def __len__(self) -> int:
        return len(self.samples)


def resolve_dataset_path(dataset_dir: str | Path, dataset_id: str) -> Path:
    """把 ``dataset_id`` 解析成数据集文件路径，并做双重穿越校验。

    第一重是正则白名单，第二重是``resolve()`` 后确认父目录仍等于数据集目录 ——
    后者能挡住指向外部的符号链接。
    """
    validate_dataset_id(dataset_id)
    directory = Path(dataset_dir).resolve()
    candidate = (directory / f"{dataset_id}.jsonl").resolve()
    if candidate.parent != directory:
        raise DatasetError(
            f"数据集 {dataset_id} 解析到 {candidate}，超出了数据集目录 {directory}"
        )
    if not candidate.is_file():
        raise DatasetNotFoundError(dataset_id, Path(dataset_dir))
    return candidate


def load_jsonl(path: Path, dataset_id: str) -> list[Sample]:
    """解析 jsonl 文件为 ``Sample`` 列表。空行跳过，非法内容报含行号。"""
    samples: list[Sample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetParseError(f"非法 JSON（{exc.msg}）", line_no) from None
            if not isinstance(record, dict):
                raise DatasetParseError(
                    f"每行必须是 JSON 对象，实际是 {type(record).__name__}", line_no
                )
            samples.append(parse_sample(record, len(samples), line_no))
    return samples


def load_dataset(dataset_dir: str | Path, dataset_id: str) -> JsonlDataset:
    """按 id 加载数据集。"""
    path = resolve_dataset_path(dataset_dir, dataset_id)
    size = path.stat().st_size
    if size > MAX_DATASET_BYTES:
        raise DatasetTooLargeError(dataset_id, size)
    samples = load_jsonl(path, dataset_id)
    logger.info("已加载数据集 %s（%d 条，%.1f KB）", dataset_id, len(samples), size / 1024)
    return JsonlDataset(id=dataset_id, path=path, samples=samples)


@dataclass(frozen=True)
class DatasetIdentity:
    """数据集的任务身份，由样本自带的 ``mapfin_task`` 列推出。

    数据自己说明自己是什么任务，调用方不必猜，也不会猜错。未经规范化的数据集
    没有这一列，:func:`describe_samples` 返回 ``None``。
    """

    profile: str
    kind: str
    has_choices: bool

    def to_json(self) -> dict[str, Any]:
        return {"profile": self.profile, "kind": self.kind, "has_choices": self.has_choices}


def describe_samples(samples: Sequence[Sample]) -> DatasetIdentity | None:
    """从样本推出任务身份。字段缺失或前后不一致时返回 ``None``。

    看**全部**样本而不只是第一条：一个数据集里混进两种任务身份是数据问题，
    静默取第一条会让一半样本用错打分器。宁可报成「无身份」，让建任务时由用户
    显式指定。

    ``has_choices`` 要求**每条**样本都有选项集。只有一部分有的话，语料级指标
    （weighted-F1 / MCC）在缺选项的样本上算不了 —— 与其算出一个掺了噪声的
    数字，不如让调用方知道这件事。
    """
    if not samples:
        return None
    profiles = {str(sample.metadata.get("mapfin_task") or "") for sample in samples}
    profiles.discard("")
    if len(profiles) != 1:
        return None
    profile_id = profiles.pop()

    from .normalize import get_profile

    try:
        profile = get_profile(profile_id)
    except DatasetError:
        # 数据集带了一个我们不认识的 profile —— 不是错误，只是没法自动判定形态
        logger.warning("数据集里的 mapfin_task=%r 不是已知预设，按无身份处理", profile_id)
        return None

    has_choices = all(
        isinstance(sample.metadata.get("choices"), list) and bool(sample.metadata["choices"])
        for sample in samples
    )
    return DatasetIdentity(
        profile=profile.id, kind=profile.kind.value, has_choices=has_choices
    )


@dataclass(frozen=True)
class DatasetInfo:
    """数据集清单项，供 ``GET /datasets`` 使用。"""

    id: str
    sample_count: int
    size_bytes: int
    profile: str | None = None
    kind: str | None = None
    has_choices: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sample_count": self.sample_count,
            "size_bytes": self.size_bytes,
            "profile": self.profile,
            "kind": self.kind,
            "has_choices": self.has_choices,
        }


def list_datasets(dataset_dir: str | Path) -> list[DatasetInfo]:
    """列出目录下所有 ``*.jsonl`` 数据集，按 id 升序。

    计数会真实解析文件（需要跳过空行才能得到有效样本数），但坏掉的文件不
    阻断整个清单 —— 单个数据集有问题不该让下拉框整个打不开。
    """
    directory = Path(dataset_dir)
    if not directory.is_dir():
        logger.warning("数据集目录不存在：%s", directory)
        return []

    infos: list[DatasetInfo] = []
    for path in sorted(directory.glob("*.jsonl")):
        dataset_id = path.stem
        size = path.stat().st_size
        try:
            samples = load_jsonl(path, dataset_id)
        except DatasetError as exc:
            logger.warning("跳过无法解析的数据集 %s：%s", dataset_id, exc)
            continue
        if not samples:
            logger.info("跳过空数据集 %s", dataset_id)
            continue
        identity = describe_samples(samples)
        infos.append(
            DatasetInfo(
                id=dataset_id,
                sample_count=len(samples),
                size_bytes=size,
                profile=identity.profile if identity else None,
                kind=identity.kind if identity else None,
                has_choices=identity.has_choices if identity else False,
            )
        )
    return infos


__all__ = [
    "INPUT_KEYS",
    "MAX_DATASET_BYTES",
    "REFERENCE_KEYS",
    "Dataset",
    "DatasetError",
    "DatasetIdentity",
    "DatasetInfo",
    "DatasetNotFoundError",
    "DatasetParseError",
    "DatasetTooLargeError",
    "JsonlDataset",
    "Sample",
    "describe_samples",
    "list_datasets",
    "load_dataset",
    "load_jsonl",
    "parse_sample",
    "resolve_dataset_path",
    "validate_dataset_id",
]
