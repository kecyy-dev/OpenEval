"""只读目录类端点：可用数据集、可用指标、可用 prompt 模板。

建任务表单需要这三份清单，故集中放在一起。全部无副作用。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from ..config import settings
from ..data_mapping import catalog as data_catalog
from ..datasets import MAX_DATASET_BYTES, list_datasets
from ..mapfin_import import import_mapfin
from ..mapfin_protocol import METRIC_NAMES, PROTOCOLS
from ..metrics import AGGREGATION_METHODS, METRICS, MetricScope
from ..normalize import profile_catalog
from ..prompts import ALLOWED_FIELDS, BUILTIN_TEMPLATES


class MapfinImportRequest(BaseModel):
    """源目录由服务配置指定；默认预检，写入需显式 dry_run=false。"""

    tasks: list[Literal["AS", "QA", "SA", "TC", "TS"]] = Field(
        default_factory=lambda: ["AS", "QA", "SA", "TC", "TS"], min_length=1
    )
    splits: list[Literal["train", "valid", "test"]] = Field(
        default_factory=lambda: ["valid", "test"], min_length=1
    )
    dry_run: bool = True
    limit: int = Field(default=0, ge=0)


def build_router() -> APIRouter:
    router = APIRouter()

    @router.get("/task-types")
    async def task_types():
        from ..plugins import PLUGIN_VERSIONS, task_catalog
        return {"task_types": task_catalog(), "plugins": PLUGIN_VERSIONS}

    @router.post("/datasets/mapfin/import")
    async def mapfin_import(request: Request, payload: MapfinImportRequest):
        return await asyncio.to_thread(
            import_mapfin,
            settings.mapfin_source_dir,
            request.app.state.dataset_dir,
            tasks=tuple(payload.tasks),
            splits=tuple(payload.splits),
            dry_run=payload.dry_run,
            limit=payload.limit,
        )

    @router.get("/datasets")
    async def datasets(request: Request):
        """列出数据集目录下的可用数据集。"""
        dataset_dir = Path(request.app.state.dataset_dir)
        infos = list_datasets(dataset_dir)
        return {
            "dataset_dir": str(dataset_dir),
            "max_bytes": MAX_DATASET_BYTES,
            "datasets": [info.to_json() for info in infos],
            "local_files": (await asyncio.to_thread(data_catalog, [dataset_dir]))["files"],
        }

    @router.get("/metrics")
    async def metrics():
        """列出可用指标与聚合方式，按求值范围分组。

        ``sample`` 指标逐样本算完取均值；``corpus`` 指标要等全部样本跑完才能算
        （weighted-F1、MCC 这类需要完整混淆矩阵）。建任务表单据此决定哪些指标
        可以勾选。
        """
        from ..metric_script_catalog import script_catalog
        return {
            "metrics": list(script_catalog().values()),
            "by_scope": {
                scope.value: [
                    metric.name for metric in METRICS.values() if metric.scope is scope
                ]
                for scope in MetricScope
            },
            "aggregation_methods": sorted(AGGREGATION_METHODS),
            "scoring_protocols": list(PROTOCOLS),
            "mapfin_metric_names": METRIC_NAMES,
        }

    @router.get("/dataset-profiles")
    async def dataset_profiles():
        """列出任务预设：形态、字段映射、选项集策略、推荐指标组合。

        数据集自带 ``mapfin_task`` 时会自动匹配预设，因此这个端点是给「需要
        自定义映射」或「想覆写指标口径」的场景用的，日常建任务不需要碰。
        """
        return {"profiles": profile_catalog()}

    @router.get("/prompt-templates")
    async def prompt_templates():
        """列出内置 prompt 模板。自定义模板不走这里，创建任务时直接传字符串。"""
        return {
            "templates": [
                {"id": name, "template": body} for name, body in BUILTIN_TEMPLATES.items()
            ],
            "allowed_fields": sorted(ALLOWED_FIELDS),
        }

    return router
