"""任务预设。

一个 profile 说清三件事：这个任务**是什么形态**（kind）、源字段怎么取
（mapping）、以及用哪些指标算分（metrics / task_score_metrics）。指标名
在此以纯数据形式先定下来，指标函数本身在 :mod:`evaluator.scoring` 实现 ——
把「口径」与「实现」分开，口径就能被测试直接断言。

MapFinBen 五任务的指标口径取自 ``reference/MapFinBen/README.md`` §4.2：

- ``mapfin_AS`` / ``_SA`` / ``_TC`` —— 任务得分 = ACC、weighted-F1、macro-F1、
  MCC 四项均值（``missing`` 率单列展示，不计入）
- ``mapfin_QA`` —— 任务得分 = MatchCorrect
- ``mapfin_TS`` —— 任务得分 = CosineSim
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from ..datasets import DatasetError
from .choices import ChoicesStrategy
from .mapping import FieldMapping, default_mapping


class TaskKind(StrEnum):
    """任务形态。决定默认抽取器与指标组。"""

    #: 选择题 / 标签分类：预测需先映射到一个选项标签
    CLASSIFICATION = "classification"
    #: 抽取式或生成式问答：预测与参考答案直接比文本
    QA = "qa"
    #: 长文本摘要：预测与参考答案比语义相似度
    SUMMARIZATION = "summarization"


class ProfileError(DatasetError):
    """预设不存在或不合法。"""


@dataclass(frozen=True)
class ChoicesSpec:
    """这个任务怎么拿选项集。

    ``strategies`` 是启用顺序（``harvest`` → ``vocab`` → ``letters``）。
    ``vocab_inline`` 是随预设自带的兜底词表，覆盖采集不到的指令前缀。
    """

    strategies: tuple[ChoicesStrategy, ...] = (ChoicesStrategy.NONE,)
    vocab_inline: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def wants_harvest(self) -> bool:
        return ChoicesStrategy.HARVEST in self.strategies

    @property
    def wants_letters(self) -> bool:
        return ChoicesStrategy.LETTERS in self.strategies

    def to_json(self) -> dict[str, Any]:
        return {
            "strategies": [item.value for item in self.strategies],
            "vocab_inline": {
                key: list(value) for key, value in self.vocab_inline.items()
            },
        }


@dataclass(frozen=True)
class TaskProfile:
    """一个任务预设。"""

    id: str
    label: str
    kind: TaskKind
    mapping: FieldMapping = field(default_factory=default_mapping)
    choices: ChoicesSpec = field(default_factory=ChoicesSpec)
    #: 逐样本指标名（阶段 C 实现）。
    metrics: tuple[str, ...] = ()
    #: 语料级指标名（阶段 C 实现），顺序决定报告里的展示顺序。
    corpus_metrics: tuple[str, ...] = ()
    #: 任务得分 = 这些指标（逐样本 + 语料级）的均值。空表示直接取逐样本均值。
    task_score_metrics: tuple[str, ...] = ()
    #: 送进 llm_server 的 ``max_tokens`` 推荐值。分类任务只要标签，
    #: 默认值给大了纯属浪费算力还会诱使模型输出解释。
    recommended_max_tokens: int = 512
    description: str = ""

    @property
    def is_classification(self) -> bool:
        return self.kind is TaskKind.CLASSIFICATION

    @property
    def all_metrics(self) -> tuple[str, ...]:
        return (*self.metrics, *self.corpus_metrics)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind.value,
            "description": self.description,
            "mapping": self.mapping.describe(),
            "choices": self.choices.to_json(),
            "metrics": list(self.metrics),
            "corpus_metrics": list(self.corpus_metrics),
            "task_score_metrics": list(self.task_score_metrics),
            "recommended_max_tokens": self.recommended_max_tokens,
        }


def _shared_choices() -> ChoicesSpec:
    """三个分类任务共用的策略组合。

    ``harvest`` 从参考 split 采集（实测 SA 覆盖 train 全量、TC 差 7 条），
    ``letters`` 兜住选项就是字母序的选择题。
    """
    return ChoicesSpec(
        strategies=(ChoicesStrategy.HARVEST, ChoicesStrategy.LETTERS),
    )


#: MapFinBen 五任务预设。``id`` 与 ``reference/MapFinBen/main/src/tasks/__init__.py``
#: 的 ``TASK_REGISTRY`` 键一致 —— 报告与榜单按这个名字对齐。
PROFILES: dict[str, TaskProfile] = {
    profile.id: profile
    for profile in (
        TaskProfile(
            id="mapfin_AS",
            label="金融选择问答",
            kind=TaskKind.CLASSIFICATION,
            choices=_shared_choices(),
            metrics=("choice_match",),
            corpus_metrics=("weighted_f1", "macro_f1", "mcc"),
            task_score_metrics=("choice_match", "weighted_f1", "macro_f1", "mcc"),
            recommended_max_tokens=16,
            description=(
                "从 A~N 个选项中选出唯一正确答案。预测需先按 MapFinBen 的"
                "子串规则映射到选项标签，匹配不到记为 missing。"
            ),
        ),
        TaskProfile(
            id="mapfin_SA",
            label="金融情感分析",
            kind=TaskKind.CLASSIFICATION,
            choices=_shared_choices(),
            metrics=("choice_match",),
            corpus_metrics=("weighted_f1", "macro_f1", "mcc"),
            task_score_metrics=("choice_match", "weighted_f1", "macro_f1", "mcc"),
            recommended_max_tokens=16,
            description="判断金融文本的情感极性，选项为当前语言下的三类情感标签。",
        ),
        TaskProfile(
            id="mapfin_TC",
            label="金融主题分类",
            kind=TaskKind.CLASSIFICATION,
            choices=_shared_choices(),
            metrics=("choice_match",),
            corpus_metrics=("weighted_f1", "macro_f1", "mcc"),
            task_score_metrics=("choice_match", "weighted_f1", "macro_f1", "mcc"),
            recommended_max_tokens=32,
            description="把金融文本归入当前语言下的金融主题标签集。",
        ),
        TaskProfile(
            id="mapfin_QA",
            label="金融文本问答",
            kind=TaskKind.QA,
            metrics=("exact_match", "norm_exact", "token_f1", "match_correct"),
            task_score_metrics=("match_correct",),
            recommended_max_tokens=128,
            description=(
                "基于给定金融文本回答问题。MatchCorrect = ACC 或 NORM_ACC 为 1、"
                "或 Token-F1 ≥ 0.9 时判对。"
            ),
        ),
        TaskProfile(
            id="mapfin_TS",
            label="金融文本摘要",
            kind=TaskKind.SUMMARIZATION,
            metrics=("cosine_sim",),
            task_score_metrics=("cosine_sim",),
            recommended_max_tokens=512,
            description=(
                "生成金融文本摘要，用嵌入向量的余弦相似度打分。"
                "需要配置 OpenAI 兼容的嵌入端点。"
            ),
        ),
    )
}


def get_profile(profile_id: str) -> TaskProfile:
    """按 id 取预设。"""
    profile = PROFILES.get(profile_id)
    if profile is None:
        raise ProfileError(f"未知任务预设 {profile_id!r}，可用：{sorted(PROFILES)}")
    return profile


def profile_catalog() -> list[dict[str, Any]]:
    """全部预设的清单，供 ``GET /dataset-profiles`` 与 CLI 使用。"""
    return [profile.to_json() for profile in PROFILES.values()]


__all__ = [
    "PROFILES",
    "ChoicesSpec",
    "ProfileError",
    "TaskKind",
    "TaskProfile",
    "get_profile",
    "profile_catalog",
]
