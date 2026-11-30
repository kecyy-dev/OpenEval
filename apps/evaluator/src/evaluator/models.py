"""评测领域模型：状态枚举与数据类。

字段与 docs/schema.md 的表定义一一对应。时间统一为 ISO8601 UTC 字符串，
由 ``utcnow_iso()`` 生成。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any


def utcnow_iso() -> str:
    """当前时间的 ISO8601 UTC 表示。"""
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return uuid.uuid4().hex


class TaskStatus(StrEnum):
    """任务状态。取值与 WebUI 的状态映射保持一致。"""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


#: 已结束、不会再自行推进的状态。进入即写 ``finished_at``。
#: 注意 ``cancelled`` 仍可显式续评，故"已结束"不等于"不可再 run"。
SETTLED_STATUSES: frozenset[TaskStatus] = frozenset(
    {TaskStatus.COMPLETED, TaskStatus.CANCELLED}
)

#: 允许被 ``POST /tasks/{id}/run`` 再次驱动的状态，即除 ``completed`` 外的全部。
#: ``failed`` 与 ``cancelled`` 保留了已完成的 ``task_result``，续评时按 idx 跳过；
#: ``running`` 允许自转移，用于幂等重试已卡住的任务。
RESUMABLE_STATUSES: frozenset[TaskStatus] = frozenset(
    {
        TaskStatus.PENDING,
        TaskStatus.RUNNING,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
    }
)

#: 允许的状态转移。SQLite 的 CHECK 无法表达跨行规则，故在此显式声明。
ALLOWED_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.PENDING: frozenset({TaskStatus.RUNNING, TaskStatus.CANCELLED}),
    TaskStatus.RUNNING: frozenset(
        {
            TaskStatus.RUNNING,  # 断点续评
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }
    ),
    TaskStatus.FAILED: frozenset({TaskStatus.RUNNING}),  # 断点续评
    TaskStatus.COMPLETED: frozenset(),
    TaskStatus.CANCELLED: frozenset({TaskStatus.RUNNING}),  # 取消后可续评
}


class ResultStatus(StrEnum):
    """样本级结果状态。"""

    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class EventKind(StrEnum):
    """任务事件类型，只追加不修改。"""

    CREATED = "created"
    STARTED = "started"
    SAMPLE_DONE = "sample_done"
    SAMPLE_GENERATED = "sample_generated"
    PHASE_CHANGED = "phase_changed"
    RESUMED = "resumed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    COMPLETED = "completed"


@dataclass(frozen=True)
class Task:
    """一个评测任务。``progress`` 由仓储层按结果统计得出，不落库。

    prompt 模板与生成参数、指标列表、聚合方式在创建时冻结并落库，
    这样即使 llm_server 的默认配置后续变化，历史任务也能复现同样的结果。

    ``task_profile`` 覆盖数据集自带的任务身份（``mapfin_task``）。留空表示按
    数据集自动识别 —— 数据经``evaluator.normalize`` 规范化后自带身份，创建
    任务时不必、也不该由人选。只有「用 MapFinBen 的口径评一个普通数据集」
    这种场景才需要显式指定。
    """

    id: str
    name: str
    status: TaskStatus
    model_id: str
    dataset_id: str
    backend: str = "auto"
    total: int = -1
    error: str | None = None
    created_at: str = field(default_factory=utcnow_iso)
    updated_at: str = field(default_factory=utcnow_iso)
    started_at: str | None = None
    finished_at: str | None = None
    progress: float = 0.0
    prompt_template: str = ""
    metrics: tuple[str, ...] = ("exact_match",)
    score_aggregation: dict[str, Any] = field(default_factory=lambda: {"method": "mean"})
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    enable_thinking: bool = True
    task_profile: str = ""
    scoring_protocol: str = "openeval-v1"
    runtime_config: dict[str, Any] = field(default_factory=dict)

    @property
    def is_settled(self) -> bool:
        """已结束，不会再自行推进。"""
        return self.status in SETTLED_STATUSES

    @property
    def is_resumable(self) -> bool:
        """可再次 run（含断点续评）。"""
        return self.status in RESUMABLE_STATUSES

    def to_public(self) -> dict[str, Any]:
        """出参：``progress`` 换算为 0~100，匹配前端 ``width: X%`` 预期。"""
        return {
            "runtime_config": self.runtime_config,
            "id": self.id,
            "name": self.name,
            "status": self.status.value,
            "model_id": self.model_id,
            "dataset_id": self.dataset_id,
            "backend": self.backend,
            "total": self.total,
            "progress": round(self.progress * 100, 2),
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "prompt_template": self.prompt_template,
            "metrics": list(self.metrics),
            "score_aggregation": self.score_aggregation,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "enable_thinking": self.enable_thinking,
            "task_profile": self.task_profile,
            "scoring_protocol": self.scoring_protocol,
        }


@dataclass(frozen=True)
class TaskResult:
    """单个样本的评测结果，是断点续评的最小单位。

    ``scores`` 是各逐样本指标的原始分，``score`` 是按任务配置的聚合方式算出的
    最终分；``idx_result_score`` 索引建在 ``score`` 上，聚合查询只读它。

    ``extracted`` 是抽取结果（预测标签 + 正确标签）。语料级指标
    （weighted-F1 / MCC）靠它重建混淆矩阵，因此它必须逐样本落库。
    """

    task_id: str
    idx: int
    status: ResultStatus
    output: str | None = None
    score: float | None = None
    error: str | None = None
    finished_at: str | None = None
    scores: dict[str, float] | None = None
    extracted: dict[str, Any] | None = None


@dataclass(frozen=True)
class TaskEvent:
    id: int | None
    task_id: str
    kind: EventKind
    detail: str | None = None
    created_at: str = field(default_factory=utcnow_iso)


@dataclass(frozen=True)
class Report:
    """评测报告。``task_name`` 有意冗余，列表查询免于 JOIN。"""

    task_id: str
    task_name: str
    metrics: dict[str, Any]
    created_at: str = field(default_factory=utcnow_iso)
