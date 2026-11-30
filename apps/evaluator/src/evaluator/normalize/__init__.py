"""数据集规范化：把任意来源的数据整成 evaluator 可直接消费的统一格式。

分五层，每层一个模块：

- :mod:`~.sources` — 读源文件，得到原始记录列表
- :mod:`~.mapping` — 通用「源字段 → 目标字段」映射器
- :mod:`~.choices` — 选项集与 ``gold`` 的推导（分类任务的关键）
- :mod:`~.profiles` — 任务预设，MapFinBen 五任务各一套
- :mod:`~.build` — 编排、输出 jsonl、生成校验报告

领域层不感知 HTTP：异常一律是 :class:`~evaluator.datasets.DatasetError` 的子类，
由 ``server._register_error_handlers`` 统一映射成 422。
"""

from __future__ import annotations

from .build import (
    NormalizeError,
    NormalizeReport,
    NormalizeRequest,
    default_request,
    discover_reference_files,
    normalize,
    validate_only,
)
from .choices import (
    ChoicesResolver,
    ChoicesResult,
    ChoicesStats,
    ChoicesStrategy,
    build_resolver,
    find_gold,
    harvest_table,
    instruction_prefix,
    letter_choices,
    load_vocab,
    normalize_letter,
)
from .mapping import (
    FieldMapping,
    MappedRecord,
    MappingError,
    apply_mapping,
    default_mapping,
    dig,
)
from .profiles import (
    PROFILES,
    ChoicesSpec,
    ProfileError,
    TaskKind,
    TaskProfile,
    get_profile,
    profile_catalog,
)
from .sources import SourceError, SourceFile, SourceRecord, read_source

__all__ = [
    "PROFILES",
    "ChoicesResolver",
    "ChoicesResult",
    "ChoicesSpec",
    "ChoicesStats",
    "ChoicesStrategy",
    "FieldMapping",
    "MappedRecord",
    "MappingError",
    "NormalizeError",
    "NormalizeReport",
    "NormalizeRequest",
    "ProfileError",
    "SourceError",
    "SourceFile",
    "SourceRecord",
    "TaskKind",
    "TaskProfile",
    "apply_mapping",
    "build_resolver",
    "default_mapping",
    "default_request",
    "dig",
    "discover_reference_files",
    "find_gold",
    "get_profile",
    "harvest_table",
    "instruction_prefix",
    "letter_choices",
    "load_vocab",
    "normalize",
    "normalize_letter",
    "profile_catalog",
    "read_source",
    "validate_only",
]
