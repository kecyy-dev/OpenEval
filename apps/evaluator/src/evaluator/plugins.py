"""显式配置的 Python 插件入口；不扫描目录、不执行前端上传的代码。"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .datasets import Sample
from .metrics import METRICS, Metric, MetricScope
from .normalize import PROFILES, TaskKind, TaskProfile


@dataclass(frozen=True)
class TaskPlugin:
    id: str
    label: str
    metrics: tuple[str, ...]
    description: str = ""
    prompt_template: str = "{question}"
    prepare_sample: Callable[[Sample], Sample] | None = None
    render_messages: Callable[[Sample], list[dict[str, str]]] | None = None
    process_output: Callable[[str, Sample], str] | None = None
    kind: TaskKind = TaskKind.QA
    corpus_metrics: tuple[str, ...] = ()


TASK_PLUGINS: dict[str, TaskPlugin] = {}
PLUGIN_VERSIONS: dict[str, str] = {}
_OWNERS: dict[tuple[str, str], str] = {}


class PluginRegistry:
    def __init__(self, module: str) -> None:
        self.module = module

    def metric(self, metric: Metric) -> None:
        key = ("metric", metric.name)
        if metric.name in METRICS and _OWNERS.get(key) != self.module:
            raise ValueError(f"指标名称已存在：{metric.name}")
        METRICS[metric.name] = metric
        _OWNERS[key] = self.module

    def task(self, task: TaskPlugin) -> None:
        key = ("task", task.id)
        if task.id in PROFILES and _OWNERS.get(key) != self.module:
            raise ValueError(f"任务类型已存在：{task.id}")
        if not task.metrics or any(
            name not in METRICS for name in (*task.metrics, *task.corpus_metrics)
        ):
            raise ValueError("任务插件必须引用已注册指标")
        if any(METRICS[name].scope != MetricScope.SAMPLE for name in task.metrics):
            raise ValueError("任务 metrics 必须为逐样本指标")
        if any(METRICS[name].scope != MetricScope.CORPUS for name in task.corpus_metrics):
            raise ValueError("任务 corpus_metrics 必须为语料级指标")
        from .prompts import validate_template_is_complete

        validate_template_is_complete(task.prompt_template)
        TASK_PLUGINS[task.id] = task
        PROFILES[task.id] = TaskProfile(
            id=task.id,
            label=task.label,
            kind=task.kind,
            metrics=task.metrics,
            corpus_metrics=task.corpus_metrics,
            description=task.description,
        )
        _OWNERS[key] = self.module


def load_plugins(modules: list[str]) -> None:
    for name in modules:
        module = importlib.import_module(name)
        version = getattr(module, "PLUGIN_VERSION", None)
        register = getattr(module, "register", None)
        if not isinstance(version, str) or not version or not callable(register):
            raise ValueError(f"插件 {name} 须提供 PLUGIN_VERSION 和 register(registry)")
        mappings = (METRICS, PROFILES, TASK_PLUGINS, _OWNERS, PLUGIN_VERSIONS)
        snapshots = [dict(mapping) for mapping in mappings]
        try:
            register(PluginRegistry(name))
            PLUGIN_VERSIONS[name] = version
        except Exception:
            for mapping, snapshot in zip(mappings, snapshots):
                mapping.clear()
                mapping.update(snapshot)
            raise


def task_catalog() -> list[dict[str, Any]]:
    from .normalize import profile_catalog

    rows = profile_catalog()
    for row in rows:
        plugin = TASK_PLUGINS.get(row["id"])
        if plugin:
            row["prompt_template"] = plugin.prompt_template
            row["plugin"] = True
    return rows


def validate_versions(runtime: dict[str, Any]) -> None:
    from .scoring import ScoringError

    for module, version in runtime.get("plugins", {}).items():
        if PLUGIN_VERSIONS.get(module) != version:
            raise ScoringError(f"插件 {module} 版本与任务记录不一致，无法续评或重算报告")
