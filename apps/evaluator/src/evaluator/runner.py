"""任务执行器：把数据集、模型推理、指标与持久化串起来。

设计要点（docs/roadmap-p0.md 阶段 3、5）：

- **单worker + 队列**。llm_server 的 ``inference_max_concurrency`` 默认为 1，
  并发跑多个任务只会排队然后超时，所以这里刻意串行。
- **逐样本 UPSERT**。每条样本算完立刻落库，进程崩溃时已完成的部分不丢 ——
  这是断点续评能工作的基础。
- **取消用标志位**，不杀线程。杀线程会撕裂 SQLite 写入。
- **全异步**。httpx 异步客户端 + 仓储层异步接口，不涉及 ``run_in_executor``。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .datasets import Sample, describe_samples, load_dataset
from .embeddings import EmbeddingClient
from .inference import InferenceError, LlmClient
from .mapfin_protocol import (
    PROTOCOL,
    PROTOCOLS,
    protocol_metrics,
    strict_choice,
    strict_mcc,
    task_score_metrics,
)
from .metrics import Metric, ScoreAggregation, combine, parse_aggregation, resolve, summarize
from .models import EventKind, ResultStatus, Task, TaskStatus
from .normalize import TaskKind, TaskProfile, get_profile
from .prompts import render, validate_template_is_complete
from .repository import IllegalTransitionError, Repository, TaskNotFoundError
from .scoring import ScoringError, get_extractor

logger = logging.getLogger("evaluator.runner")

#: 单条模型输出超过这个字节数就打日志 —— 不截断，但值得让人知道数据集
#: 可能被 CoT 撑大了。
OUTPUT_WARN_BYTES = 256 * 1024

#: 任务形态 → 抽取器。抽取器决定「模型输出」如何变成「可比较的标签」。
EXTRACTOR_BY_KIND: dict[TaskKind, str] = {
    TaskKind.CLASSIFICATION: "choice_matcher",
    TaskKind.QA: "verbatim",
    TaskKind.SUMMARIZATION: "verbatim",
}


@dataclass(frozen=True)
class _EmptyDataset:
    """数据集加载失败时的占位。只为让 :func:`build_scoring_plan` 走无 profile 分支。"""

    samples: tuple[Sample, ...] = ()


_EMPTY_DATASET = _EmptyDataset()


class RunnerError(RuntimeError):
    """执行器自身的问题（非推理、非数据集）。"""


class TaskNotRunnableError(RunnerError):
    def __init__(self, task_id: str, reason: str) -> None:
        super().__init__(f"任务 {task_id} 无法运行：{reason}")
        self.task_id = task_id
        self.reason = reason


@dataclass
class _ScoringPlan:
    """一个任务的打分配置，在开跑前定好并冻结。

    抽成 dataclass 是因为它要穿过 ``_drive`` → ``_run_sample`` 两层，
    而每层只需要其中一两项。
    """

    profile: TaskProfile | None
    extractor: str
    metrics: list[Metric]
    #: 任务得分的构成指标。空表示不出任务得分（普通数据集）。
    task_score_metrics: tuple[str, ...]

    @property
    def task_profile_id(self) -> str:
        return self.profile.id if self.profile else ""


def build_scoring_plan(task: Task, dataset: Any) -> _ScoringPlan:
    """定下打分配置。

    profile 优先取任务上的显式覆写，否则看数据集自带的 ``mapfin_task``。
    两者都没有就走「无 profile」路径：只有逐样本指标，没有任务得分，
    与引入 MapFinBen 之前的行为完全一致。

    profile 的**语料级指标总是补进计划**。它们不参与逐样本打分，因此加进来
    不影响 ``final``；而缺了它们任务得分就算不出来 —— 任务得分由 profile 定义，
    不该取决于用户当时勾了哪些指标。
    """
    scripts = task.runtime_config.get("metric_scripts", {})
    definitions = task.runtime_config.get("metric_definitions", {})
    from .metric_script_catalog import original_definitions
    if (scripts or not original_definitions(definitions)) and task.scoring_protocol == PROTOCOL:
        raise ScoringError("修改指标实现后请使用通用评分口径")
    kind = task.runtime_config.get("task_kind")
    if kind:
        return _ScoringPlan(
            profile=None, extractor="choice_matcher" if kind == "choice" else "verbatim",
            metrics=resolve(list(task.metrics), scripts, definitions),
            task_score_metrics=tuple(task.metrics),
        )
    if task.scoring_protocol not in PROTOCOLS:
        raise ScoringError(f"未知评分协议 {task.scoring_protocol}")
    if task.task_profile:
        profile = get_profile(task.task_profile)
    else:
        identity = describe_samples(dataset.samples)
        profile = get_profile(identity.profile) if identity else None

    if profile is None:
        if task.scoring_protocol == PROTOCOL:
            raise ScoringError("mapfinben-v1 需要明确的 MapFinBen 任务身份")
        return _ScoringPlan(
            profile=None,
            extractor="verbatim",
            metrics=resolve(list(task.metrics), scripts, definitions),
            task_score_metrics=(),
        )

    if task.scoring_protocol == PROTOCOL:
        return _ScoringPlan(
            profile=profile,
            extractor="mapfin_choice" if profile.is_classification else "verbatim",
            metrics=resolve(protocol_metrics(profile.id), definitions=definitions),
            task_score_metrics=task_score_metrics(profile.id),
        )
    names = list(task.metrics)
    for name in profile.corpus_metrics:
        if name not in names:
            names.append(name)
    return _ScoringPlan(
        profile=profile,
        extractor=EXTRACTOR_BY_KIND[profile.kind],
        metrics=resolve(names, scripts, definitions),
        task_score_metrics=profile.task_score_metrics,
    )


def _score_sample(output: str, sample: Sample, plan: _ScoringPlan,
                  metric_configs: dict[str, Any] | None = None) -> dict[str, float]:
    """逐样本打分。语料级指标不在这里算 —— 它们要等全部样本跑完。"""
    return {
        metric.name: metric.fn(output, sample.reference,
                  {**asdict(sample), "metric_config": (metric_configs or {}).get(metric.name, {})}
                  if metric.script_code else sample)
        for metric in plan.metrics
        if metric.is_sample and not metric.execution.startswith("embedding")
    }


def _check_extractable(dataset: Any, plan: _ScoringPlan) -> None:
    """开跑前确认第一条样本能被抽取器处理。

    抽取器对**每一条**样本的要求是一样的（要么都有 ``choices``，要么都没有），
    所以查一条就够 —— 而这一条能在推理开始前把「整轮都白跑」变成一个明确的
    失败原因。这与 ``docs/roadmap-p0.md`` 里「模型名先校验再开跑」同一条原则。
    """
    extractor = (
        strict_choice if plan.extractor == "mapfin_choice" else get_extractor(plan.extractor)
    )
    for sample in dataset.samples:
        extractor("", sample)


@dataclass
class _Context:
    """一次 ``run`` 的执行上下文。"""

    task: Task
    cancel: asyncio.Event
    started: float


class TaskRunner:
    """在后台串行执行评测任务。

    生命周期与 FastAPI 的 lifespan 对齐：``start()`` 起worker，``shutdown()``
    取消所有在跑的任务并等它们收尾。
    """

    def __init__(
        self,
        repo: Repository,
        llm: LlmClient,
        dataset_dir: Path,
        *,
        queue_size: int = 8,
        task_max_seconds: float = 0.0,
        embeddings: EmbeddingClient | None = None,
    ) -> None:
        self._repo = repo
        self._llm = llm
        self._default_llm = llm
        self._dataset_dir = Path(dataset_dir)
        self._queue_size = max(1, queue_size)
        self._task_max_seconds = task_max_seconds
        self._embeddings = embeddings
        self._default_embeddings = embeddings

        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=self._queue_size)
        self._worker: asyncio.Task[None] | None = None
        self._active: dict[str, _Context] = {}
        self._queued: set[str] = set()
        self._dropped: set[str] = set()
        self._closing = False

    # ── 生命周期 ──────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._worker is not None and not self._worker.done()

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def is_active(self, task_id: str) -> bool:
        """正在跑或在排队。"""
        return task_id in self._active or task_id in self._queued

    def active_task_ids(self) -> list[str]:
        return sorted(self._active)

    async def start(self) -> None:
        if self.is_running:
            return
        self._closing = False
        self._worker = asyncio.create_task(self._run_worker(), name="evaluator-runner")
        logger.info("执行器已启动（队列容量 %d）", self._queue_size)

    async def shutdown(self) -> None:
        """停worker：取消在跑的任务，丢弃排队项。"""
        self._closing = True
        for context in list(self._active.values()):
            context.cancel.set()
        self._queued.clear()
        self._dropped.clear()
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        logger.info("执行器已停止")

    # ── 对外接口 ──────────────────────────────────────────

    async def submit(self, task_id: str) -> bool:
        """把任务排进队列。已在跑/已排队时返回 ``False``（幂等）。"""
        if self._closing:
            raise RunnerError("执行器正在关闭，不接受新任务")
        if self.is_active(task_id):
            logger.info("任务 %s 已在队列中，忽略重复提交", task_id)
            return False

        task = await self._repo.tasks.get(task_id)
        if self._closing:
            raise RunnerError("执行器正在关闭，不接受新任务")
        # 查库会让出事件循环；并发请求可能已在等待期间提交了同一个任务。
        if self.is_active(task_id):
            return False
        if not task.is_resumable:
            raise TaskNotRunnableError(task_id, f"当前状态 {task.status.value} 不可运行")

        # 满载必须立即拒绝；等待空位会让 HTTP 请求超时，还会留下幽灵排队项。
        try:
            self._queue.put_nowait(task_id)
        except asyncio.QueueFull as exc:
            raise RunnerError("任务队列已满，请稍后重试") from exc
        self._queued.add(task_id)
        logger.info("任务 %s 已入队（队列 %d/%d）", task_id, self._queue.qsize(), self._queue_size)
        return True

    async def cancel(self, task_id: str) -> bool:
        """请求取消。返回是否真的触发了取消。

        还在排队时直接标记丢弃 —— ``asyncio.Queue`` 没有删除指定元素的 API，
        而重建队列再 ``put`` 回去会给 ``_unfinished_tasks`` 凭空加一，
        导致 ``Queue.join()`` 永远等不到归零。已经在跑则置标志位，等当前
        样本算完退出。杀协程会撕裂 SQLite 写入，故一律用标志位。
        """
        context = self._active.get(task_id)
        if context is not None:
            context.cancel.set()
            logger.info("任务 %s 已请求取消（当前样本跑完后生效）", task_id)
            return True

        if task_id in self._queued:
            self._queued.discard(task_id)
            self._dropped.add(task_id)
            await self._finish_cancelled(task_id)
            logger.info("任务 %s 尚未开始，已直接取消", task_id)
            return True

        # 既没在跑也没排队：只可能是从未提交过的 pending 任务。
        # 前端对 pending 显示取消按钮，这里必须真的能取消，否则按钮静默失效。
        # failed / completed 不在 ALLOWED_TRANSITIONS 里，返回 False。
        task = await self._repo.tasks.get(task_id)
        if task.status is TaskStatus.PENDING:
            await self._finish_cancelled(task_id)
            logger.info("任务 %s 尚未提交，已直接取消", task_id)
            return True
        return False

    async def report(self, task_id: str) -> dict[str, Any]:
        """按当前已落库的结果重算报告。"""
        task = await self._repo.tasks.get(task_id)
        # 传全部结果行而非只有 done 的行：summarize 需要看到 failed/skipped
        # 才能在报告里如实记下 n_failed / n_skipped。
        rows = await self._repo.results.list(task_id)
        plan = self._plan_for(task)
        metrics = await self._report_metrics(task, plan, rows)
        saved = await self._repo.reports.save(task_id, task.name, metrics)
        logger.info("任务 %s 的报告已重算", task_id)
        return saved.metrics

    def _plan_for(self, task: Task) -> _ScoringPlan:
        """为已存在的任务重建打分配置。

        ``POST /tasks/{id}/report`` 可以对没跑过、或上个进程跑过的任务调用，
        此时手上没有 :class:`_ScoringPlan`，只能重新加载数据集推导一次。
        数据集解析失败不该让「重算报告」整个 500 —— 退回无 profile 路径，
        报告里就没有任务得分，但逐样本指标照常出。
        """
        from .plugins import validate_versions

        validate_versions(task.runtime_config)
        try:
            dataset = load_dataset(self._dataset_dir, task.dataset_id)
        except (ValueError, OSError) as exc:
            logger.warning(
                "任务 %s 无法加载数据集 %s（%s），报告将不含任务得分",
                task.id,
                task.dataset_id,
                exc,
            )
            return build_scoring_plan(task, _EMPTY_DATASET)
        return build_scoring_plan(task, dataset)

    async def fail_stale_running(self) -> int:
        """把残留的 ``running`` 任务置为 ``failed``。

        进程重启后没有worker，``running`` 任务会永远卡住（roadmap 风险清单）。
        启动时调用一次即可自愈。
        """
        stale = await self._repo.tasks.ids_by_status(TaskStatus.RUNNING)
        for task_id in stale:
            try:
                await self._repo.tasks.transition(
                    task_id,
                    TaskStatus.FAILED,
                    error="evaluator 重启，任务被中断。已完成的样本已保留，可续评。",
                    event=EventKind.FAILED,
                )
            except (IllegalTransitionError, TaskNotFoundError):
                logger.warning("抢救残留任务 %s 失败，已跳过", task_id)
        if stale:
            logger.warning("已把 %d 个残留 running 任务置为 failed", len(stale))
        return len(stale)

    # ── worker ────────────────────────────────────────────

    async def _run_worker(self) -> None:
        while True:
            task_id = await self._queue.get()
            if task_id in self._dropped:
                self._queued.discard(task_id)
                self._dropped.discard(task_id)
                logger.info("跳过已取消的排队任务 %s", task_id)
                self._queue.task_done()
                continue
            if self._closing:
                self._queued.discard(task_id)
                logger.info("执行器关闭中，丢弃排队任务 %s", task_id)
                self._queue.task_done()
                return
            try:
                await self._execute(task_id)
            except asyncio.CancelledError:
                logger.info("任务 %s 随执行器一起取消", task_id)
                await self._mark_cancelled_on_shutdown(task_id)
                raise
            except Exception:
                logger.exception("任务 %s 执行时出现未预期异常", task_id)
            finally:
                self._queued.discard(task_id)
                self._queue.task_done()

    async def _execute(self, task_id: str) -> None:
        task = await self._repo.tasks.get(task_id)
        if task_id in self._dropped:
            self._dropped.discard(task_id)
            return
        cancel = asyncio.Event()
        context = _Context(task=task, cancel=cancel, started=time.monotonic())
        self._active[task_id] = context
        self._queued.discard(task_id)
        original_llm, original_embeddings = self._llm, self._embeddings
        try:
            from .config import settings

            runtime = task.runtime_config
            if runtime.get("model_base_url"):
                self._llm = LlmClient(
                    runtime["model_base_url"],
                    api_mode=runtime.get("api_mode", "openeval"),
                    model_id=task.model_id,
                    timeout=settings.inference_timeout,
                    api_key=settings.llm_api_key.get_secret_value()
                    if runtime["model_base_url"].rstrip("/") == settings.llm_base_url.rstrip("/")
                    else "",
                )
            if runtime.get("embedding_base_url"):
                self._embeddings = EmbeddingClient(
                    runtime["embedding_base_url"],
                    runtime.get("embedding_model") or settings.embedding_model,
                    timeout=settings.embedding_timeout,
                    retries=settings.embedding_retries,
                    api_key=settings.embedding_api_key.get_secret_value()
                    if runtime["embedding_base_url"].rstrip("/")
                    == settings.embedding_base_url.rstrip("/")
                    else "",
                )
            await self._drive(task_id, context)
        finally:
            task_llm, task_embeddings = self._llm, self._embeddings
            self._llm, self._embeddings = original_llm, original_embeddings
            self._active.pop(task_id, None)
            if task_llm is not original_llm:
                await task_llm.aclose()
            if task_embeddings is not original_embeddings and task_embeddings:
                await task_embeddings.aclose()

    async def _drive(self, task_id: str, context: _Context) -> None:
        """一个任务的完整生命周期。"""
        task = context.task
        try:
            await self._repo.tasks.transition(task_id, TaskStatus.RUNNING)
        except IllegalTransitionError as exc:
            raise TaskNotRunnableError(task_id, exc.args[0]) from exc
        task = await self._repo.tasks.get(task_id)

        # 数据集、指标、模板在推理之前全部校验：这几类错误与模型无关，
        # 早失败省掉整轮推理。DatasetError / PromptTemplateError / MetricError
        # 都是 ValueError 的子类。
        try:
            from .plugins import validate_versions

            validate_versions(task.runtime_config)
            dataset = load_dataset(self._dataset_dir, task.dataset_id)
            plan = build_scoring_plan(task, dataset)
            aggregation = parse_aggregation(
                task.score_aggregation, task.runtime_config.get("metric_scripts"),
                task.runtime_config.get("metric_definitions"),
            )
            prompt_template = validate_template_is_complete(task.prompt_template)
            if plan.extractor != "mapfin_choice":
                get_extractor(plan.extractor)
            if any(metric.execution.startswith("embedding") for metric in plan.metrics):
                if self._embeddings is None:
                    raise InferenceError("cosine_sim 未配置嵌入服务")
                self._embeddings.validate()
            if task.runtime_config.get("execution_mode") != "staged":
                await self._llm.ensure_model(task.model_id)
        except (ValueError, InferenceError) as exc:
            await self._fail(task_id, str(exc))
            return

        if dataset.total == 0:
            await self._fail(task_id, f"数据集 {task.dataset_id} 里没有样本")
            return

        try:
            _check_extractable(dataset, plan)
        except ScoringError as exc:
            await self._fail(task_id, str(exc))
            return

        if plan.profile is not None:
            logger.info(
                "任务 %s 使用预设 %s（%s），抽取器 %s，指标 %s",
                task_id,
                plan.profile.id,
                plan.profile.kind.value,
                plan.extractor,
                ",".join(metric.name for metric in plan.metrics),
            )
            enabled = {metric.name for metric in plan.metrics}
            missing = [name for name in plan.task_score_metrics if name not in enabled]
            if missing:
                logger.warning(
                    "任务 %s 未启用 %s，报告里不会有任务得分。"
                    "任务得分由预设 %s 定义，需要这几个指标。",
                    task_id,
                    "、".join(missing),
                    plan.profile.id,
                )

        if task.runtime_config.get("execution_mode") == "staged":
            try:
                await self._drive_staged(task, context, dataset, plan, aggregation, prompt_template)
            except (ValueError, InferenceError) as exc:
                await self._fail(task.id, str(exc))
            return

        await self._repo.tasks.set_total(task_id, dataset.total)
        done = await self._repo.results.done_indices(task_id)
        if done:
            logger.info("任务 %s 续评：跳过 %d 条已完成样本", task_id, len(done))

        timed_out = False
        for sample in dataset.samples:
            if context.cancel.is_set():
                break
            if self._over_budget(context):
                logger.warning("任务 %s 超过 %.0f 秒上限，中断", task_id, self._task_max_seconds)
                timed_out = True
                break
            if sample.idx in done:
                continue
            await self._run_sample(task, sample, plan, aggregation, prompt_template)

        if timed_out:
            await self._fail(
                task_id,
                f"任务超过 {self._task_max_seconds:.0f} 秒上限被中断。"
                "已完成的样本已保留，可续评。",
            )
            return
        if context.cancel.is_set():
            await self._finish_cancelled(task_id)
            return

        await self._complete(task_id, plan)

    def _render_messages(self, task: Task, sample: Sample, template: str,
                         *, prepared: bool = False) -> list[dict[str, str]]:
        from .plugins import TASK_PLUGINS
        plugin = TASK_PLUGINS.get(task.task_profile)
        if not prepared and plugin and plugin.prepare_sample:
            sample = plugin.prepare_sample(sample)
        messages = (plugin.render_messages(sample) if plugin and plugin.render_messages
                    else render(template, sample))
        generation = task.runtime_config.get("generation_config", {})
        if generation.get("system_prompt"):
            messages = [{"role": "system", "content": generation["system_prompt"]}, *messages]
        return messages

    async def _generate_output(self, task: Task, sample: Sample, template: str,
                               *, prepared: bool = False,
                               messages: list[dict[str, str]] | None = None) -> str:
        generation = task.runtime_config.get("generation_config", {})
        messages = (
            messages
            if messages is not None
            else self._render_messages(task, sample, template, prepared=prepared)
        )
        started = time.monotonic()
        completion = await self._llm.complete(
            model=task.model_id, messages=messages, temperature=task.temperature,
            top_p=task.top_p, max_tokens=task.max_tokens, enable_thinking=task.enable_thinking,
            **({"generation_config": generation} if generation else {}),
        )
        from .output_processing import split_reasoning
        answer, tagged_reasoning = split_reasoning(completion.text)
        reasoning = getattr(completion, "reasoning", "") or tagged_reasoning
        generation = {
            "answer": answer, "reasoning": reasoning,
            "generation_seconds": time.monotonic() - started,
            "output_characters": len(completion.text) + (
                len(reasoning) if not tagged_reasoning else 0
            ),
            "answer_characters": len(answer), "reasoning_characters": len(reasoning),
            "finish_reason": getattr(completion, "finish_reason", ""),
            **{key: getattr(completion, key, None) for key in
               ("prompt_tokens", "completion_tokens", "total_tokens")},
        }
        checkpoint = {}
        if task.runtime_config.get("execution_mode") == "staged":
            from .execution_config import input_checkpoint
            snapshot, digest = input_checkpoint(task, sample, messages)
            checkpoint = {"input_snapshot": snapshot, "input_hash": digest}
        await self._repo.results.upsert(task.id, sample.idx, ResultStatus.PENDING,
                                        output=completion.text, generation=generation, **checkpoint)
        return completion.text

    async def _drive_staged(self, task: Task, context: _Context, dataset: Any,
                            plan: _ScoringPlan, aggregation: ScoreAggregation,
                            template: str) -> None:
        import json

        from .execution_config import (
            checkpoint_hash,
            dataset_fingerprint,
            input_checkpoint,
            sample_selection,
        )
        runtime = task.runtime_config
        _, total = sample_selection(runtime.get("sample_selection"), dataset.total)
        samples = dataset.samples[:total]
        await self._repo.tasks.set_total(task.id, total)
        rows = {row["idx"]: row for row in await self._repo.results.list(task.id)}
        for sample in samples:
            row = rows.get(sample.idx)
            if row is None or row["output"] is None:
                continue
            messages = self._render_messages(task, sample, template)
            snapshot, digest = input_checkpoint(task, sample, messages)
            saved = json.loads(row["input_snapshot"]) if row["input_snapshot"] else None
            if (saved != snapshot or row["input_hash"] != digest
                    or checkpoint_hash(saved) != row["input_hash"]):
                await self._fail(
                    task.id,
                    f"第 {sample.idx + 1} 条原始输入或发送消息与保存记录不一致，"
                    "已停止续评。原答案保持不变。",
                )
                return
        if (
            runtime.get("dataset_fingerprint")
            and dataset_fingerprint(dataset.samples) != runtime["dataset_fingerprint"]
        ):
            await self._fail(
                task.id, "数据集已改变，禁止复用原答案；请使用原数据续评或创建新评测。"
            )
            return
        missing = [
            sample
            for sample in samples
            if sample.idx not in rows or rows[sample.idx]["output"] is None
        ]
        if missing:
            await self._llm.ensure_model(task.model_id)
        await self._repo.tasks.append_event(
            task.id, EventKind.PHASE_CHANGED, {"phase": "generation"}
        )
        for sample in missing:
            if await self._stop_staged(task.id, context):
                return
            try:
                messages = self._render_messages(task, sample, template)
                snapshot, digest = input_checkpoint(task, sample, messages)
                output = await self._generate_output(task, sample, template, messages=messages)
                # Commit before any metric code runs; even empty model outputs are checkpoints.
                await self._repo.results.upsert(
                    task.id,
                    sample.idx,
                    ResultStatus.PENDING,
                    output=output,
                    input_snapshot=snapshot,
                    input_hash=digest,
                )
                await self._repo.tasks.append_event(
                    task.id, EventKind.SAMPLE_GENERATED, {"idx": sample.idx}
                )
            except (InferenceError, ValueError) as exc:
                await self._repo.results.upsert(
                    task.id, sample.idx, ResultStatus.FAILED, error=str(exc)
                )
        if await self._stop_staged(task.id, context):
            return
        rows = {row["idx"]: row for row in await self._repo.results.list(task.id)}
        if any(sample.idx not in rows or rows[sample.idx]["output"] is None for sample in samples):
            await self._fail(
                task.id, "部分答案生成失败；已生成内容已保存，点击续评仅补齐缺失答案。"
            )
            return
        await self._repo.tasks.append_event(task.id, EventKind.PHASE_CHANGED, {"phase": "scoring"})
        for sample in samples:
            if await self._stop_staged(task.id, context):
                return
            row = rows[sample.idx]
            if row["status"] == ResultStatus.DONE.value:
                continue
            await self._run_sample(
                task, sample, plan, aggregation, template, cached_output=row["output"]
            )
        if await self._stop_staged(task.id, context):
            return
        counts = await self._repo.results.counts(task.id)
        if counts.get("failed", 0) or counts.get("done", 0) != total:
            await self._fail(task.id, "指标计算未完成；生成答案已保留，点击续评会继续计算指标。")
            return
        await self._complete(task.id, plan)

    async def _stop_staged(self, task_id: str, context: _Context) -> bool:
        if context.cancel.is_set():
            await self._finish_cancelled(task_id)
            return True
        if self._over_budget(context):
            await self._fail(task_id, "评测达到时长上限；已生成答案及指标已保存，可续评。")
            return True
        return False

    def _over_budget(self, context: _Context) -> bool:
        """是否超过单任务时长上限。``task_max_seconds=0`` 表示不限。"""
        if not self._task_max_seconds:
            return False
        return time.monotonic() - context.started > self._task_max_seconds

    async def _run_sample(
        self,
        task: Task,
        sample: Sample,
        plan: _ScoringPlan,
        aggregation: ScoreAggregation,
        prompt_template: str,
        cached_output: str | None = None,
    ) -> None:
        """跑一条样本。异常只影响这一条，不中断整个任务。"""
        output = cached_output
        try:
            from .plugins import TASK_PLUGINS
            plugin = TASK_PLUGINS.get(task.task_profile)
            if plugin and plugin.prepare_sample:
                sample = plugin.prepare_sample(sample)
            output = (
                cached_output
                if cached_output is not None
                else await self._generate_output(task, sample, prompt_template, prepared=True)
            )
            extractor = (
                strict_choice
                if plan.extractor == "mapfin_choice"
                else get_extractor(plan.extractor)
            )
            from .output_processing import split_reasoning
            answer, _ = split_reasoning(output)
            prediction = (
                plugin.process_output(answer, sample)
                if plugin and plugin.process_output
                else answer
            )
            extracted = extractor(prediction, sample)
            scores = await asyncio.to_thread(_score_sample, prediction, sample, plan,
                                             task.runtime_config.get("metric_configs", {}))
            if any(metric.execution.startswith("embedding") for metric in plan.metrics):
                assert self._embeddings is not None
                for metric in plan.metrics:
                    if metric.execution == "embedding_script":
                        inputs = {
                            **asdict(sample),
                            "metric_config": task.runtime_config.get("metric_configs", {}).get(
                                metric.name, {}
                            ),
                            "embedding_vectors": await self._embeddings.vector_pair(
                                sample.reference, prediction
                            ),
                        }
                        scores[metric.name] = await asyncio.to_thread(
                            metric.fn, prediction, sample.reference, inputs
                        )
                    elif metric.execution == "embedding":
                        scores[metric.name] = await self._embeddings.similarity(
                            sample.reference, prediction
                        )
            final = combine(scores, aggregation)
        except asyncio.CancelledError:
            raise
        except (InferenceError, ScoringError, ValueError) as exc:
            logger.warning("样本 %d 失败：%s", sample.idx, exc)
            await self._repo.results.upsert(
                task.id, sample.idx, ResultStatus.FAILED, output=output, error=str(exc)
            )
            await self._repo.tasks.append_event(
                task.id, EventKind.SAMPLE_DONE, {"idx": sample.idx, "status": "failed"}
            )
            return

        if len(output.encode("utf-8")) > OUTPUT_WARN_BYTES:
            logger.warning(
                "样本 %d 的输出有 %d 字节，已完整入库但建议检查是否需要限制 max_tokens",
                sample.idx,
                len(output.encode("utf-8")),
            )

        await self._repo.results.upsert(
            task.id,
            sample.idx,
            ResultStatus.DONE,
            output=output,
            score=final,
            scores=scores,
            extracted=extracted.to_json(),
        )
        await self._repo.tasks.append_event(
            task.id, EventKind.SAMPLE_DONE, {"idx": sample.idx, "score": final}
        )

    # ── 收尾 ──────────────────────────────────────────────

    async def _report_metrics(self, task: Task, plan: _ScoringPlan, rows: Any) -> dict[str, Any]:
        from .scoring import collect_extractions, collect_pairs

        corpus_values = {}
        if (task.scoring_protocol == PROTOCOL and plan.profile and plan.profile.is_classification
                and not any(m.name == "mcc" and m.script_code for m in plan.metrics)):
            corpus_values["mcc"] = strict_mcc(collect_pairs(collect_extractions(rows)))
        report = summarize(
            rows,
            [metric.name for metric in plan.metrics],
            parse_aggregation(
                task.score_aggregation,
                task.runtime_config.get("metric_scripts"),
                task.runtime_config.get("metric_definitions"),
            ),
            task_score_metrics=plan.task_score_metrics,
            track_missing=plan.profile is not None and plan.profile.is_classification,
            corpus_values=corpus_values,
            scripts=task.runtime_config.get("metric_scripts"),
            definitions=task.runtime_config.get("metric_definitions"),
            metric_context={
                "scoring_protocol": task.scoring_protocol,
                "metric_configs": task.runtime_config.get("metric_configs", {}),
            },
        )
        from .script_metrics import script_versions
        report["script_versions"] = script_versions(task.runtime_config.get("metric_scripts", {}))
        report["scoring_protocol"] = task.scoring_protocol
        report["sample_selection"] = task.runtime_config.get("sample_selection", {"mode": "all"})
        report["runtime_config"] = task.runtime_config
        import json

        from .output_processing import performance_summary
        generated = await self._repo.results.list(task.id)
        report["performance"] = performance_summary([
            json.loads(row["generation"]) for row in generated if row["generation"]
        ])
        inference_mode = task.runtime_config.get("api_mode") or getattr(
            self._default_llm, "api_mode", ""
        )
        if inference_mode == "openai_chat":
            report["inference"] = {
                "base_url": task.runtime_config.get("model_base_url") or self._default_llm.base_url,
                "api_mode": "openai_chat",
                "configured_model": task.model_id,
                "model_verification": "configured_only",
            }
        if task.scoring_protocol == PROTOCOL:
            from .mapfin_protocol import METRIC_NAMES

            names = dict(METRIC_NAMES)
            if plan.profile and plan.profile.is_classification:
                names["acc"] = "mapfin_choice_match"
                names["missing"] = "missing_rate"
            report["reference_metrics"] = {
                alias: report["per_metric"][name]["mean"]
                if name in report["per_metric"]
                else report["per_corpus_metric"][name]["value"]
                for alias, name in names.items()
                if name in report["per_metric"] or name in report.get("per_corpus_metric", {})
            }
            report["complete"] = (
                task.total >= 0
                and report["n_scored"] == task.total
                and report["n_failed"] == 0
                and report["n_skipped"] == 0
            )
            if not report["complete"]:
                report.pop("task_score", None)
        if (task.runtime_config.get("embedding_base_url") or self._default_embeddings) and any(
            metric.execution.startswith("embedding") for metric in plan.metrics
        ):
            report["embedding"] = {
                "base_url": task.runtime_config.get("embedding_base_url")
                or getattr(self._default_embeddings, "base_url", ""),
                "model": task.runtime_config.get("embedding_model")
                or getattr(self._default_embeddings, "model", ""),
                "max_chars": 4000,
            }
        return report

    async def _complete(self, task_id: str, plan: _ScoringPlan) -> None:
        task = await self._repo.tasks.get(task_id)
        # 传全部结果行而非只有 done 的行：summarize 需要看到 failed/skipped
        # 才能在报告里如实记下 n_failed / n_skipped。
        rows = await self._repo.results.list(task_id)
        metrics = await self._report_metrics(task, plan, rows)
        await self._repo.reports.save(task_id, task.name, metrics)
        if task.scoring_protocol == PROTOCOL and not metrics["complete"]:
            await self._fail(task_id, "存在未成功计分的样本，报告仅作诊断；修复后可续评。")
            return
        await self._repo.tasks.transition(task_id, TaskStatus.COMPLETED)
        task_score = metrics.get("task_score")
        logger.info(
            "任务 %s 完成：计分 %d/%d，最终分 %.4f%s",
            task_id,
            metrics["n_scored"],
            task.total,
            metrics["final"]["score"],
            f"，任务得分 {task_score['score']:.4f}" if task_score else "",
        )

    async def _fail(self, task_id: str, error: str) -> None:
        logger.warning("任务 %s 失败：%s", task_id, error)
        await self._repo.tasks.transition(task_id, TaskStatus.FAILED, error=error)

    async def _finish_cancelled(self, task_id: str) -> None:
        """取消收尾：置 ``cancelled``，**不写报告**。

        半份报告会让人误以为评测做完了；前端按 ``n_scored < total`` 提示未完成。
        """
        with contextlib.suppress(IllegalTransitionError):
            await self._repo.tasks.transition(task_id, TaskStatus.CANCELLED)
            logger.info("任务 %s 已取消", task_id)

    async def _mark_cancelled_on_shutdown(self, task_id: str) -> None:
        with contextlib.suppress(Exception):
            await self._repo.tasks.transition(
                task_id,
                TaskStatus.CANCELLED,
                error="evaluator 停止运行，任务被中断。已完成的样本已保留，可续评。",
            )

    def snapshot(self) -> dict[str, Any]:
        """执行器状态，供 ``/info`` 展示。"""
        return {
            "running": self.is_running,
            "active": self.active_task_ids(),
            "queued": self._queue.qsize(),
            "queue_capacity": self._queue_size,
            "dataset_dir": str(self._dataset_dir),
            "llm_base_url": self._llm.base_url,
        }


__all__ = ["OUTPUT_WARN_BYTES", "RunnerError", "TaskNotRunnableError", "TaskRunner"]
