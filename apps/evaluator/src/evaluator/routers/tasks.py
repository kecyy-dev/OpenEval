"""任务端点：建任务、跑任务、看进度、取消、删除。"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from ..datasets import DatasetError, describe_samples, load_dataset, resolve_dataset_path
from ..inference import LlmClient
from ..mapfin_protocol import PROTOCOL, protocol_metrics
from ..metrics import DEFAULT_METRICS, parse_aggregation, require_sample_metrics, resolve
from ..models import TaskEvent, TaskStatus
from ..normalize import get_profile
from ..prompts import validate_template_is_complete
from ..repository import Repository
from ..runner import RunnerError, TaskRunner
from ..scoring import ScoringError

logger = logging.getLogger("evaluator.api.tasks")


class CreateTaskRequest(BaseModel):
    """建任务请求。

    ``prompt_template`` / 生成参数 / ``metrics`` / ``score_aggregation`` /
    ``task_profile`` 都会被冻结进 ``task`` 行，使历史任务在 llm_server 默认配置
    变化后仍可复现。

    ``task_profile`` 留空表示按数据集自带的 ``mapfin_task`` 自动识别 ——
    数据经规范化后自带身份，不必由人指定。
    """

    name: str = Field(min_length=1, max_length=200)
    model_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    backend: str = "auto"
    prompt_template: str = ""
    metrics: list[str] = Field(default_factory=lambda: list(DEFAULT_METRICS))
    score_aggregation: dict[str, Any] = Field(default_factory=lambda: {"method": "mean"})
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    enable_thinking: bool = True
    task_profile: str = ""
    scoring_protocol: Literal["openeval-v1", "mapfinben-v1"] | None = None
    runtime_config: dict[str, Any] = Field(default_factory=dict)


def event_to_public(event: TaskEvent) -> dict[str, Any]:
    """事件出参，``detail`` 从 JSON 文本解成对象。"""
    detail: Any = None
    if event.detail:
        try:
            detail = json.loads(event.detail)
        except ValueError:
            detail = {"raw": event.detail}
    return {
        "id": event.id,
        "task_id": event.task_id,
        "kind": event.kind.value,
        "detail": detail,
        "created_at": event.created_at,
    }


def build_router() -> APIRouter:
    router = APIRouter()

    def repo_of(request: Request) -> Repository:
        return request.app.state.repository

    def runner_of(request: Request) -> TaskRunner:
        return request.app.state.runner

    @router.get("/tasks")
    async def list_tasks(
        request: Request,
        task_status: TaskStatus | None = Query(default=None, alias="status"),
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ):
        repo = repo_of(request)
        tasks = await repo.tasks.list(status=task_status, limit=limit, offset=offset)
        summary = {
            state.value: await repo.tasks.count(status=state) for state in TaskStatus
        }
        return {
            "tasks": [task.to_public() for task in tasks],
            "summary": summary,
            "total": await repo.tasks.count(status=task_status),
            "active": runner_of(request).active_task_ids(),
        }

    async def prepare_task(
        request: Request, payload: CreateTaskRequest, validate_only: bool = False,
    ) -> dict[str, Any]:
        """创建任务。数据集、模板、指标、聚合方式都在这里校验并冻结。"""
        repo = repo_of(request)

        runtime = payload.runtime_config
        if set(runtime) - {
            "model_base_url",
            "api_mode",
            "embedding_base_url",
            "embedding_model",
            "metric_scripts",
            "task_kind",
            "definition_snapshot",
            "batch_id",
            "metric_definitions",
            "local_model_key",
            "sample_selection",
            "dataset_fingerprint",
            "execution_mode",
            "generation_config",
            "metric_configs",
        }:
            raise HTTPException(422, "不支持的运行配置字段")
        for key in ("model_base_url", "embedding_base_url"):
            if runtime.get(key):
                try:
                    LlmClient(
                        runtime[key],
                        api_mode=runtime.get("api_mode", "openeval"),
                        model_id=payload.model_id,
                    )
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
        if runtime.get("api_mode", "openeval") not in {"openeval", "openai", "openai_chat"}:
            raise HTTPException(422, "不支持的 API 模式")
        from ..script_metrics import validate_definitions, validate_scripts
        scripts = validate_scripts(runtime.get("metric_scripts", {}))
        definitions = validate_definitions(runtime.get("metric_definitions", {}))
        if runtime.get("task_kind") not in {None, "qa", "choice", "summarization"}:
            raise HTTPException(422, "不支持的任务类型")
        from ..metric_script_catalog import original_definitions
        if ((scripts or not original_definitions(definitions))
                and payload.scoring_protocol == PROTOCOL):
            raise HTTPException(422, "自定义指标不能使用 MapFinBen 原版评分协议")
        from ..execution_config import dataset_fingerprint, generation_config, sample_selection
        from ..script_metrics import script_metadata, validate_metric_config
        runtime = dict(runtime)
        if runtime.get("execution_mode") not in {None, "staged"}:
            raise HTTPException(422, "不支持的执行模式")
        if "generation_config" in runtime:
            runtime["generation_config"] = generation_config(
                runtime["generation_config"], runtime.get("api_mode", "openeval")
            )
        configs = runtime.get("metric_configs", {})
        if not isinstance(configs, dict) or set(configs) - set(payload.metrics):
            raise HTTPException(422, "指标特殊配置与所选指标不匹配")
        runtime["metric_configs"] = {
            name: validate_metric_config(
                script_metadata(item["code"])["config_schema"], configs.get(name, {})
            )
            for name, item in definitions.items()
            if "code" in item and name in payload.metrics
        }
        if runtime.get("execution_mode") == "staged" or "sample_selection" in runtime:
            frozen_dataset = load_dataset(request.app.state.dataset_dir, payload.dataset_id)
            selection, _ = sample_selection(runtime.get("sample_selection"), frozen_dataset.total)
            fingerprint = dataset_fingerprint(frozen_dataset.samples)
            if runtime.get("dataset_fingerprint") and runtime["dataset_fingerprint"] != fingerprint:
                raise HTTPException(422, "数据集在预检后发生变化，请重新创建评测")
            runtime.update(sample_selection=selection, dataset_fingerprint=fingerprint)
        # 数据集必须存在，在建任务时暴露问题，不等执行时才失败。
        resolve_dataset_path(request.app.state.dataset_dir, payload.dataset_id)
        protocol = payload.scoring_protocol or "openeval-v1"
        profile_id = payload.task_profile
        if payload.scoring_protocol == PROTOCOL or payload.scoring_protocol is None:
            try:
                dataset = load_dataset(request.app.state.dataset_dir, payload.dataset_id)
            except DatasetError:
                if payload.scoring_protocol == PROTOCOL:
                    raise
                dataset = None  # 保留旧任务“运行失败后修数据续评”的 API 行为。
            identity = describe_samples(dataset.samples) if dataset else None
            profile_id = profile_id or (identity.profile if identity else "")
            declared = (
                {sample.metadata.get("scoring_protocol") for sample in dataset.samples}
                if dataset
                else set()
            )
            if payload.scoring_protocol is None and PROTOCOL in declared:
                if declared != {PROTOCOL}:
                    raise ScoringError("数据集包含混合评分协议")
                protocol = PROTOCOL
        from ..plugins import PLUGIN_VERSIONS, TASK_PLUGINS

        plugin = TASK_PLUGINS.get(payload.task_profile)
        prompt_template = validate_template_is_complete(
            payload.prompt_template or (plugin.prompt_template if plugin else "")
        )
        names = (
            protocol_metrics(profile_id)
            if protocol == PROTOCOL
            else (
                list(plugin.metrics)
                if plugin and "metrics" not in payload.model_fields_set
                else payload.metrics
            )
        )
        metrics = [metric.name for metric in require_sample_metrics(
            resolve(names, scripts, definitions)
        )]
        aggregation = parse_aggregation(payload.score_aggregation, scripts, definitions)
        if payload.task_profile:
            # 显式指定预设就在这里校验，别等跑任务时才发现名字拼错了
            get_profile(payload.task_profile)

        configuration = dict(
            name=payload.name,
            model_id=payload.model_id,
            dataset_id=payload.dataset_id,
            backend=payload.backend,
            prompt_template=prompt_template,
            metrics=metrics,
            score_aggregation=aggregation.to_json(),
            max_tokens=payload.max_tokens,
            temperature=payload.temperature,
            top_p=payload.top_p,
            enable_thinking=payload.enable_thinking,
            task_profile=profile_id if protocol == PROTOCOL else payload.task_profile,
            scoring_protocol=protocol,
            runtime_config={**runtime, "plugins": dict(PLUGIN_VERSIONS)}
            if PLUGIN_VERSIONS
            else runtime,
        )
        if validate_only:
            dataset = load_dataset(request.app.state.dataset_dir, payload.dataset_id)
            if not dataset.samples:
                raise HTTPException(422, "数据集没有可用样本")
            from ..models import Task
            from ..runner import _check_extractable, build_scoring_plan
            _check_extractable(dataset, build_scoring_plan(Task(
                id="validation", status=TaskStatus.PENDING, **configuration,
            ), dataset))
            return {
                "valid": True,
                "sample_count": sample_selection(runtime.get("sample_selection"), dataset.total)[1],
                "dataset_total": dataset.total,
                "configuration": configuration,
            }
        task = await repo.tasks.create(**configuration)
        return task.to_public()

    @router.post("/tasks", status_code=status.HTTP_201_CREATED)
    async def create_task(request: Request, payload: CreateTaskRequest):
        return await prepare_task(request, payload)

    @router.post("/tasks/validate")
    async def validate_task(request: Request, payload: CreateTaskRequest):
        return await prepare_task(request, payload, True)

    @router.post("/metric-scripts/validate")
    async def validate_metric_config(payload: dict[str, Any]):
        from ..script_metrics import validate_definitions, validate_scripts
        scripts = validate_scripts(payload.get("scripts", {}))
        definitions = validate_definitions(payload.get("definitions", {}))
        names = payload.get("metrics", list(scripts) or list(definitions))
        resolved = resolve(names, scripts, definitions)
        if not payload.get("catalog_entry"):
            require_sample_metrics(resolved)
        validate_template_is_complete(payload.get("prompt_template") or "{question}")
        parse_aggregation(payload.get("score_aggregation"), scripts, definitions)
        profile = payload.get("task_profile")
        if profile:
            get_profile(profile)
        if payload.get("task_kind") not in {None, "qa", "choice", "summarization"}:
            raise HTTPException(422, "不支持的任务类型")
        from ..script_metrics import script_metadata
        return {"valid": True, "metadata": {
            name: script_metadata(item["code"]) for name, item in definitions.items()
            if "code" in item
        }}

    @router.post("/metric-scripts/test")
    async def test_metric_script(payload: dict[str, Any]):
        import asyncio

        from ..script_metrics import run_script, validate_definitions
        scripts = validate_definitions({
            payload.get("name", "custom_metric"): {"code": payload.get("code", "")}
        })
        sample = dict(payload.get("sample") or {})
        reference = payload.get("reference", "")
        sample["reference"] = reference
        if payload.get("name") == "mapfin_choice_match":
            metadata = dict(sample.get("metadata") or {})
            choices = metadata.get("choices", [])
            matches = [idx for idx, choice in enumerate(choices)
                       if str(choice).strip().lower() == str(reference).strip().lower()]
            if not matches:
                raise HTTPException(400, "测试参考答案须与 choices 中的一个选项相同，例如 A 或 B")
            metadata["gold"] = matches[0]
            sample["metadata"] = metadata
        value = await asyncio.to_thread(
            run_script, next(iter(scripts.values()))["code"], payload.get("prediction", ""),
            reference, sample,
        )
        return {"score": value}

    @router.get("/tasks/{task_id}")
    async def get_task(request: Request, task_id: str):
        repo = repo_of(request)
        task = await repo.tasks.get(task_id)
        report = await repo.reports.get(task_id)
        public = task.to_public()
        if task.runtime_config.get("execution_mode") == "staged":
            conn = repo.results._db.connection()
            cursor = await conn.execute(
                "SELECT COUNT(*) AS generated FROM task_result "
                "WHERE task_id=? AND output IS NOT NULL",
                (task_id,),
            )
            generated = int((await cursor.fetchone())["generated"])
            await cursor.close()
            counts = await repo.results.counts(task_id)
            scored = counts.get("done", 0)
            total = max(task.total, 0)
            public.update(
                generated=generated,
                scored=scored,
                phase="scoring" if total and generated >= total else "generation",
                label=(f"{'指标计算' if total and generated >= total else '答案生成'} · "
                       f"已生成 {generated}/{total} · 已计分 {scored}/{total}"),
                progress=round(50 * (generated + scored) / total, 2) if total else 0,
            )
        return {
            "task": public,
            "report": report.metrics if report else None,
            "report_created_at": report.created_at if report else None,
            "result_counts": await repo.results.counts(task_id),
            "active": runner_of(request).is_active(task_id),
        }

    @router.delete("/tasks/{task_id}")
    async def delete_task(request: Request, task_id: str):
        repo = repo_of(request)
        runner = runner_of(request)
        if runner.is_active(task_id):
            raise RunnerError(f"任务 {task_id} 正在运行，先取消再删除")
        await repo.tasks.delete(task_id)
        return {"deleted": task_id}

    @router.post("/tasks/{task_id}/run", status_code=status.HTTP_202_ACCEPTED)
    async def run_task(request: Request, task_id: str):
        """执行或断点续评。幂等：已在跑/已排队时返回 ``queued=false``。"""
        runner = runner_of(request)
        queued = await runner.submit(task_id)
        task = await repo_of(request).tasks.get(task_id)
        return {"task_id": task_id, "queued": queued, "task": task.to_public()}

    @router.post("/tasks/{task_id}/cancel")
    async def cancel_task(request: Request, task_id: str):
        """请求取消。已结束的任务不报错，只返回 ``cancelled=false``。"""
        repo = repo_of(request)
        # 先确认存在，让 404 优先于 "什么都没发生" 的 false
        await repo.tasks.get(task_id)
        cancelled = await runner_of(request).cancel(task_id)
        return {"task_id": task_id, "cancelled": cancelled}

    @router.get("/tasks/{task_id}/results")
    async def list_results(
        request: Request,
        task_id: str,
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ):
        repo = repo_of(request)
        await repo.tasks.get(task_id)
        results = await repo.results.list_paged(task_id, limit=limit, offset=offset)
        counts = await repo.results.counts(task_id)
        return {
            "results": results,
            "counts": counts,
            "total": sum(counts.values()),
        }

    @router.get("/tasks/{task_id}/events")
    async def list_events(
        request: Request,
        task_id: str,
        limit: int = Query(500, ge=1, le=5000),
    ):
        repo = repo_of(request)
        await repo.tasks.get(task_id)
        events = await repo.tasks.events(task_id, limit=limit)
        return {"events": [event_to_public(event) for event in events]}

    @router.post("/tasks/{task_id}/report")
    async def rebuild_report(request: Request, task_id: str):
        """按当前已落库的结果重算报告。可用于修正手工改过的数据。"""
        metrics = await runner_of(request).report(task_id)
        return {"task_id": task_id, "metrics": metrics}

    return router
