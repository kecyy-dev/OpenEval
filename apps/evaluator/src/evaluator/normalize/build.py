"""规范化编排：读源 → 映射 → 推导选项 → 写 jsonl → 出校验报告。

输出的每一行都是 :func:`evaluator.datasets.parse_sample` 能直接吃的形状，
外加三个本项目自有的列：

- ``mapfin_task`` —— 任务身份。打分层据此自动选抽取器与指标组，
  建任务时不必（也不会）选错。
- ``choices`` / ``gold`` —— 分类任务的选项集与正确项索引。

**报告不隐藏任何异常。** 推导不出选项集、``gold`` 与标注不一致、``id``
重复、源文件里有记录缺字段 —— 全部计数并列出样本 id，不静默修正也不静默丢弃。
一份漂亮的数字比一份诚实的失败危险得多。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..datasets import (
    MAX_DATASET_BYTES,
    DatasetError,
    DatasetTooLargeError,
    validate_dataset_id,
)
from .choices import (
    ChoicesResult,
    ChoicesStats,
    ChoicesStrategy,
    build_resolver,
    load_vocab,
)
from .mapping import FieldMapping, apply_mapping
from .profiles import PROFILES, TaskKind, TaskProfile, get_profile
from .sources import SourceError, SourceFile, read_source

logger = logging.getLogger("evaluator.normalize")

#: 自动发现参考 split 时认的 split 名后缀。
REFERENCE_SUFFIXES: tuple[str, ...] = ("valid", "validation", "test", "dev")

#: 校验报告里最多列多少个具体样本 id。全量列出来能把终端刷爆，
#: 而「有多少条」这个数字已经足够定位问题。
MAX_REPORTED_IDS = 20

#: 由本工具**管理**的列：要么我们推导出来，要么就不该出现在输出里。
#: 源数据自带的同名列一律丢掉 —— 否则「没推导出来」和「沿用源数据」在产物
#: 里长得一模一样，校验报告就失去了意义。
MANAGED_COLUMNS: frozenset[str] = frozenset({"choices", "gold"})


class NormalizeError(DatasetError):
    """规范化请求本身不合法（输出名冲突、预设为分类却无选项集等）。"""


@dataclass(frozen=True)
class NormalizeRequest:
    """一次规范化请求。"""

    source: str | Path
    #: 输出文件名（不含 ``.jsonl``）。沿用运行时的 id 白名单校验。
    output_name: str
    dataset_dir: str | Path
    profile_id: str = "mapfin_AS"
    #: 覆盖预设的字段映射。不给就用预设自己的。
    mapping: FieldMapping | None = None
    #: 额外的选项词表，JSON 对象。会覆盖预设与 harvest 采集到的结果。
    vocab_path: str | Path | None = None
    #: 显式指定参考 split（用于 harvest）。不给就在源文件同级目录里自动找。
    reference_paths: tuple[str | Path, ...] = ()
    auto_reference: bool = True
    #: 只处理前 N 条。>0 时报告会标 ``truncated``，产物不可用于正式评测。
    limit: int = 0
    #: 输出文件已存在时是否覆盖。
    force: bool = False
    #: ``text`` 已完整包含在 ``query`` 里时是否省掉这一列（无损，默认省）。
    drop_redundant_text: bool = True
    #: 兼容导入：逐条保留源 choices 顺序和权威 gold，不用前缀众数替代。
    preserve_source_choices: bool = False

    def resolved_mapping(self, profile: TaskProfile) -> FieldMapping:
        return self.mapping or profile.mapping


@dataclass(frozen=True)
class NormalizeReport:
    """校验报告。既是对付工具的返回值，也是 ``validate`` 端点的出参。"""

    dataset_id: str
    profile: str
    kind: str
    source: str
    output: str
    dataset_dir: str
    n_source: int
    n_written: int
    n_skipped: int
    truncated: bool
    size_bytes: int
    max_bytes: int
    choices: ChoicesStats
    reference_files: tuple[str, ...]
    #: 实际可用的前缀数（人工词表 + 统计词表）。
    harvest_prefixes: int
    #: 参考数据里出现过的前缀总数。比 harvest_prefixes 多出来的部分是冲突作废的。
    reference_prefixes: int = 0
    conflicts: tuple[dict[str, Any], ...] = ()
    mismatched_sample_ids: tuple[str, ...] = ()
    skipped_sample_ids: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    dry_run: bool = False

    @property
    def ok(self) -> bool:
        """是否可以放心用于评测：没有致命错误，选项集覆盖完整，体积未超限。"""
        return (
            not self.errors
            and not self.truncated
            and self.size_bytes <= self.max_bytes
            and (self.choices.uncovered == 0 or self.kind != TaskKind.CLASSIFICATION.value)
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "dry_run": self.dry_run,
            "dataset_id": self.dataset_id,
            "profile": self.profile,
            "kind": self.kind,
            "source": self.source,
            "output": self.output,
            "dataset_dir": self.dataset_dir,
            "n_source": self.n_source,
            "n_written": self.n_written,
            "n_skipped": self.n_skipped,
            "truncated": self.truncated,
            "size_bytes": self.size_bytes,
            "max_bytes": self.max_bytes,
            "reference_files": list(self.reference_files),
            "harvest_prefixes": self.harvest_prefixes,
            "reference_prefixes": self.reference_prefixes,
            "choices": self.choices.to_json(),
            "conflicts": list(self.conflicts),
            "mismatched_sample_ids": list(self.mismatched_sample_ids),
            "skipped_sample_ids": list(self.skipped_sample_ids),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


def _stem_prefix(stem: str) -> str:
    """``MapFinAS_train`` → ``MapFinAS``。没有下划线就返回整个 stem。"""
    head, sep, _tail = stem.rpartition("_")
    return head if sep and head else stem


def discover_reference_files(source: Path) -> list[Path]:
    """在源文件同级目录里找同任务的其它 split。

    只认与源文件共享文件名前缀的 ``*_<split>.<ext>``：MapFinBen 把每个任务放在
    自己的子目录下，同级文件必然同任务，因此这个约束既能覆盖 train/valid/test
    的常规布局，又不会把别的任务的数据混进来当参考。
    """
    directory = source.parent
    if not directory.is_dir():
        return []
    prefix = _stem_prefix(source.stem)
    found: list[Path] = []
    for suffix in REFERENCE_SUFFIXES:
        for extension in ("json", "jsonl", "ndjson"):
            candidate = directory / f"{prefix}_{suffix}.{extension}"
            if candidate.is_file() and candidate.resolve() != source.resolve():
                found.append(candidate)
    return found


def _load_vocab(
    request: NormalizeRequest, profile: TaskProfile
) -> dict[str, tuple[str, ...]]:
    """合并预设自带词表与用户词表，后者优先。"""
    table: dict[str, tuple[str, ...]] = dict(profile.choices.vocab_inline)
    if request.vocab_path:
        path = Path(request.vocab_path)
        if not path.is_file():
            raise NormalizeError(f"词表文件不存在：{path}")
        with path.open("r", encoding="utf-8") as handle:
            try:
                payload = json.load(handle)
            except json.JSONDecodeError as exc:
                raise NormalizeError(f"词表文件 {path.name} 不是合法 JSON（{exc.msg}）") from None
        table.update(load_vocab(payload, origin=path.name))
    return table


def _harvest_input(
    paths: list[Path], mapping: FieldMapping, profile_id: str
) -> tuple[list[tuple[str, str, tuple[str, ...]]], list[str], tuple[str, ...]]:
    """从参考文件里采集 ``(query, text, choices)``。

    参考文件与源文件形态可能不同（源是 ShareGPT、参考是规范化后的），因此
    用同一套 mapping 走一遍。参考文件里没有 ``choices`` 列的记录直接跳过 ——
    那正是 train 集的样子，它只能作为转换目标，不能作为词表来源。
    """
    harvested: list[tuple[str, str, tuple[str, ...]]] = []
    used: list[str] = []
    invalid: list[str] = []
    for path in paths:
        try:
            source = read_source(path)
        except SourceError as exc:
            invalid.append(str(exc))
            continue
        added = 0
        for record in source.records:
            try:
                mapped = apply_mapping(
                    record.data,
                    mapping,
                    index=record.index,
                    id_prefix=profile_id,
                    location=path.name,
                )
            except DatasetError:
                continue
            raw_choices = record.data.get("choices")
            if not isinstance(raw_choices, list) or not raw_choices:
                continue
            if not all(isinstance(item, str) for item in raw_choices):
                continue
            harvested.append((mapped.query, mapped.text, tuple(raw_choices)))
            added += 1
        if added:
            used.append(str(path))
    return harvested, used, tuple(invalid)


def _output_record(
    *,
    record_id: str,
    query: str,
    answer: str,
    text: str,
    drop_redundant_text: bool,
    choices: tuple[str, ...] | None,
    gold: int | None,
    profile_id: str,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """组装输出行。列顺序固定，便于人工 diff。"""
    payload: dict[str, Any] = {"id": record_id, "query": query, "answer": answer}
    redundant = bool(text) and text in query
    if text and not (drop_redundant_text and redundant):
        payload["text"] = text
    if choices:
        payload["choices"] = list(choices)
    if gold is not None:
        payload["gold"] = gold
    payload["mapfin_task"] = profile_id
    for key, value in extra.items():
        payload.setdefault(key, value)
    return payload


def _has_own_choices(source: SourceFile) -> bool:
    """源文件自己是否带可用的 ``choices`` 列。"""
    return any(
        isinstance(record.data.get("choices"), list) and record.data["choices"]
        for record in source.records
    )


def _collect_harvest(
    source: SourceFile,
    mapping: FieldMapping,
    profile: TaskProfile,
    request: NormalizeRequest,
) -> tuple[
    list[tuple[str, str, tuple[str, ...]]], tuple[str, ...], list[str], tuple[str, ...]
]:
    """决定从哪里采集选项词表。

    **源文件自带 ``choices`` 时只认源文件。** 这类源（MapFinBen 的 valid/test）
    本来就是权威副本，让同级文件一起投票只会把准确的数据稀释成众数 ——
    实测 MapFinAS 有一个指令前缀在 valid 与 test 里给出了不同的选项集，
    取众数会让两边各错一半。源文件没有 ``choices`` 时（train 集）才去同级
    目录找。

    返回 ``(采集项, 实际用到的文件, 告警, 参与过的文件)``。
    """
    warnings: list[str] = []

    if _has_own_choices(source):
        harvested, used, _invalid = _harvest_input([source.path], mapping, profile.id)
        if harvested:
            return harvested, tuple(used), warnings, (str(source.path),)
        warnings.append(
            f"{source.path.name} 有 choices 列但没有一条可用（类型不对或全为空），"
            "已回退到从同级文件采集。"
        )

    reference_paths = [Path(path) for path in request.reference_paths]
    if not reference_paths and request.auto_reference:
        reference_paths = discover_reference_files(source.path)
    if not profile.is_classification:
        if reference_paths and request.reference_paths:
            warnings.append(
                f"任务 {profile.id} 不是分类任务，已忽略 {len(reference_paths)} 个参考文件。"
            )
        return [], (), warnings, ()

    harvested, used, invalid = _harvest_input(reference_paths, mapping, profile.id)
    warnings.extend(f"参考文件不可用：{message}" for message in invalid)
    return harvested, tuple(used), warnings, tuple(str(path) for path in reference_paths)


def _run(
    request: NormalizeRequest, *, dry_run: bool
) -> tuple[NormalizeReport, list[str]]:
    """规范化主流程。返回报告与待写出的行。

    行以**已序列化的字符串**形式累积，而不是攒 ``dict`` 再写：源 JSON 已经
    常驻内存，再留一份等价结构只是白白翻倍。同时这样能在落盘前就精确知道
    产物体积并拒绝超限的文件，而不是先写出一个 evaluator 加载不了的巨物。
    """
    profile = get_profile(request.profile_id)
    mapping = request.resolved_mapping(profile)
    dataset_dir = Path(request.dataset_dir)
    dataset_id = validate_dataset_id(request.output_name)
    output_path = dataset_dir / f"{dataset_id}.jsonl"

    if not dry_run and output_path.exists() and not request.force:
        raise NormalizeError(
            f"数据集 {dataset_id} 已存在于 {output_path}。覆盖请显式加 force。"
        )

    source = read_source(request.source, limit=request.limit)
    warnings: list[str] = []
    errors: list[str] = []
    if source.truncated:
        warnings.append(
            f"只处理了前 {len(source)} 条（limit 生效），产物不完整，不可用于正式评测。"
        )

    vocab = _load_vocab(request, profile)
    harvested, used_references, harvest_warnings, candidates = _collect_harvest(
        source, mapping, profile, request
    )
    warnings.extend(harvest_warnings)
    if profile.is_classification and not harvested and not vocab:
        warnings.append(
            f"未从任何来源采集到选项集（已尝试 {len(candidates)} 个文件），"
            "源数据自身也没有 choices 列 —— 分类任务的 weighted-F1 / MCC 将无法计算。"
        )

    resolver = build_resolver(
        harvest_from=harvested or None,
        vocab=vocab or None,
        letters=profile.choices.wants_letters,
    )

    stats = ChoicesStats()
    by_strategy: dict[str, int] = {}
    mismatched: list[str] = []
    skipped: list[str] = []
    seen_ids: set[str] = set()
    lines: list[str] = []
    size = 0

    for record in source.records:
        location = source.path.name
        try:
            mapped = apply_mapping(
                record.data,
                mapping,
                index=record.index,
                id_prefix=dataset_id,
                location=location,
            )
        except DatasetError as exc:
            if len(skipped) < MAX_REPORTED_IDS:
                skipped.append(str(exc))
            errors.append(str(exc))
            continue

        if mapped.id in seen_ids:
            stats.duplicate_ids += 1
            if len(skipped) < MAX_REPORTED_IDS:
                skipped.append(f"id 重复：{mapped.id}")
        seen_ids.add(mapped.id)

        own_choices = record.data.get("choices")
        own_gold = record.data.get("gold")
        use_source = request.preserve_source_choices and "choices" in record.data
        if use_source:
            if (
                not isinstance(own_choices, list)
                or not own_choices
                or not all(isinstance(choice, str) for choice in own_choices)
                or not isinstance(own_gold, int)
                or isinstance(own_gold, bool)
                or not 0 <= own_gold < len(own_choices)
            ):
                errors.append(f"{mapped.id}：源 choices/gold 无效，不允许静默推导替代")
                continue
            resolved = ChoicesResult(tuple(own_choices), own_gold, None)
        else:
            resolved = resolver.resolve(mapped.query, mapped.text, mapped.answer)
        if resolved.choices is None:
            stats.uncovered += 1
        else:
            stats.covered += 1
            key = (
                "source" if use_source else resolved.strategy.value if resolved.strategy else "none"
            )
            by_strategy[key] = by_strategy.get(key, 0) + 1
            if resolved.gold is None:
                stats.answer_outside_choices += 1
            else:
                stats.gold_recomputed += int(not use_source)
                source_gold = record.data.get("gold")
                if isinstance(source_gold, int) and source_gold != resolved.gold:
                    stats.gold_mismatch += 1
                    if len(mismatched) < MAX_REPORTED_IDS:
                        mismatched.append(
                            f"{mapped.id}：源 gold={source_gold}，重算 gold={resolved.gold}"
                        )

        row = _output_record(
            record_id=mapped.id,
            query=mapped.query,
            answer=mapped.answer,
            text=mapped.text,
            drop_redundant_text=request.drop_redundant_text,
            choices=resolved.choices,
            gold=resolved.gold,
            profile_id=profile.id,
            extra={
                key: value
                for key, value in mapped.extra.items()
                if key not in MANAGED_COLUMNS
            },
        )
        if request.preserve_source_choices and profile.is_classification:
            row["choices_source"] = (
                "source" if use_source else resolved.strategy.value if resolved.strategy else "none"
            )
        lines.append(json.dumps(row, ensure_ascii=False))
        size += len(lines[-1].encode("utf-8")) + 1

    stats.by_strategy = by_strategy
    if size > MAX_DATASET_BYTES:
        raise DatasetTooLargeError(dataset_id, size)
    if not lines:
        raise NormalizeError(
            f"{source.path.name} 没有产出任何样本。"
            + (f"首个错误：{errors[0]}" if errors else "源文件可能是空数组。")
        )
    if profile.is_classification and stats.uncovered:
        warnings.append(
            f"{stats.uncovered} 条样本没推导到选项集，将按无选项样本处理 —— "
            "分类指标（weighted-F1 / MCC）在这些样本上不可用。"
        )
    if stats.duplicate_ids:
        warnings.append(
            f"{stats.duplicate_ids} 条样本的 id 与前面的重复。runner 按 idx 驱动，"
            "不影响执行，但按 id 检索结果时会混淆。"
        )
    if errors:
        warnings.append(f"{len(errors)} 条源记录被跳过，详见 errors。")

    report = NormalizeReport(
        dataset_id=dataset_id,
        profile=profile.id,
        kind=profile.kind.value,
        source=str(source.path),
        output=str(output_path),
        dataset_dir=str(dataset_dir),
        n_source=len(source),
        n_written=len(lines),
        n_skipped=len(errors),
        truncated=source.truncated,
        size_bytes=size,
        max_bytes=MAX_DATASET_BYTES,
        choices=stats,
        reference_files=tuple(used_references),
        harvest_prefixes=resolver.prefix_count,
        reference_prefixes=resolver.reference_prefixes,
        conflicts=tuple(resolver.conflicts),
        mismatched_sample_ids=tuple(mismatched),
        skipped_sample_ids=tuple(skipped),
        warnings=tuple(warnings),
        errors=tuple(errors[:MAX_REPORTED_IDS]),
        dry_run=dry_run,
    )
    return report, lines


def normalize(request: NormalizeRequest) -> NormalizeReport:
    """执行规范化并写出 jsonl。"""
    report, lines = _run(request, dry_run=False)
    directory = Path(request.dataset_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output_path = Path(report.output)
    temporary = output_path.with_name(output_path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(f"{line}\n" for line in lines)
    # 同文件系统内的 rename 是原子的：要么看到完整文件，要么看到旧文件，
    # 不会留下半截 jsonl 被 evaluator 读成缺样本的数据集。
    temporary.replace(output_path)
    logger.info(
        "已规范化 %s → %s（%d 条，%.1f MB，选项覆盖 %d/%d）",
        report.source,
        report.output,
        report.n_written,
        report.size_bytes / 1024 / 1024,
        report.choices.covered,
        report.n_written,
    )
    return report


def validate_only(request: NormalizeRequest) -> NormalizeReport:
    """只跑校验与统计，不写任何文件。"""
    report, _lines = _run(request, dry_run=True)
    return report


def default_request(
    source: str | Path,
    *,
    dataset_dir: str | Path,
    output_name: str | None = None,
    profile_id: str | None = None,
) -> NormalizeRequest:
    """按源文件猜一份请求：预设与输出名都从文件名推断。

    猜不中就退回 ``mapfin_AS``，并让调用方从报告的 ``uncovered`` 计数与
    ``warnings`` 里看到猜错了 —— 与其静默失败，不如给一份诚实的报告。
    """
    path = Path(source)
    guessed = profile_id or _guess_profile(path)
    name = output_name or _default_output_name(path, guessed)
    return NormalizeRequest(
        source=path,
        output_name=name,
        dataset_dir=dataset_dir,
        profile_id=guessed,
    )


def _guess_profile(path: Path) -> str:
    """按文件名里的任务标识猜预设，认不出来就用 AS。

    只认 ``MapFinAS`` / ``mapfin_as`` / ``AS_train`` 这类出现在**开头**的标识。
    不做全文子串匹配：``short`` 只有两个字母，在文件名里当子串出现得太随意
    （``dataset`` 里就有 ``as``），误判比猜不中更糟。
    """
    stem = path.stem.lower()
    for profile_id in PROFILES:
        short = profile_id.split("_", 1)[-1].lower()
        if stem.startswith((f"mapfin{short}", f"mapfin_{short}", f"{short}_", f"{short}-")):
            return profile_id
    return "mapfin_AS"


def _default_output_name(path: Path, profile_id: str) -> str:
    """``MapFinAS_train.json`` → ``mapfin_as_train``。

    统一小写并把分隔符换成下划线：运行时的 ``dataset_id`` 白名单虽然允许大写，
    但全小写能避免大小写敏感文件系统上出现两个同名数据集。
    """
    stem = path.stem.lower()
    short = profile_id.split("_", 1)[-1].lower()
    for prefix in (f"mapfin{short}", f"mapfin_{short}", short):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    tail = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return "_".join([profile_id.lower(), tail]) if tail else profile_id.lower()


__all__ = [
    "MAX_REPORTED_IDS",
    "REFERENCE_SUFFIXES",
    "ChoicesStrategy",
    "ChoicesStats",
    "NormalizeError",
    "NormalizeReport",
    "NormalizeRequest",
    "default_request",
    "discover_reference_files",
    "normalize",
    "validate_only",
]
