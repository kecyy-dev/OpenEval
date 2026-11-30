"""runner.py 测试。

用FakeLlm（按脚本返回文本，可注入延迟与异常）替代真推理，因此整套用例不碰
llm_server、不加载模型，跑得很快且结果确定。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from evaluator.datasets import load_dataset
from evaluator.db import Database
from evaluator.inference import Completion, InferenceError, NoModelLoadedError
from evaluator.models import EventKind, ResultStatus, TaskStatus
from evaluator.repository import Repository, TaskNotFoundError
from evaluator.runner import RunnerError, TaskNotRunnableError, TaskRunner

# ── 测试替身 ──────────────────────────────────────────────


class FakeLlm:
    """按样本序号返回脚本化输出的假推理客户端。

    记录调用次数与传入的消息，用于断言"续评不重复推理"；
    ``fail_indices`` 让指定序号的调用抛异常，用来模拟单样本推理失败。
    """

    def __init__(
        self,
        outputs: list[str] | None = None,
        *,
        loaded: str | None = "Qwen3-4B",
        fail_with: Exception | None = None,
        fail_indices: set[int] | None = None,
        delay: float = 0.0,
    ) -> None:
        self.outputs = outputs
        self.loaded = loaded
        self.fail_with = fail_with
        self.fail_indices = fail_indices or set()
        self.delay = delay
        self.calls: list[dict[str, Any]] = []
        self.ensure_calls = 0

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def base_url(self) -> str:
        return "http://fake"

    async def ensure_model(self, model_id: str) -> str:
        self.ensure_calls += 1
        if self.loaded is None:
            raise NoModelLoadedError()
        if self.loaded != model_id:
            raise InferenceError(f"模型不匹配：任务 {model_id}，已加载 {self.loaded}")
        return self.loaded

    async def complete(
        self, *, model: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> Completion:
        index = len(self.calls)
        self.calls.append({"model": model, "messages": messages, **kwargs})
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail_with is not None:
            raise self.fail_with
        if index in self.fail_indices:
            raise InferenceError(f"样本 {index} 推理炸了")
        if self.outputs is None:
            text = "答案：2"
        elif index < len(self.outputs):
            text = self.outputs[index]
        else:
            text = self.outputs[-1]
        return Completion(
            text=text,
            model=model,
            finish_reason="stop",
            prompt_tokens=5,
            completion_tokens=2,
            total_tokens=7,
        )


# ── fixtures ──────────────────────────────────────────────


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "datasets"
    directory.mkdir()
    (directory / "ds.jsonl").write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in (
                {"question": "1+1=?", "answer": "2"},
                {"question": "中国的首都是哪里？", "answer": "北京"},
                {"question": "列表的追加方法？", "answer": "append"},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    return directory


@pytest.fixture
async def repo(tmp_path: Path) -> Iterator[Repository]:
    repository = Repository(Database(tmp_path / "eval.db"))
    await repository.connect()
    yield repository
    await repository.close()


@pytest.fixture
async def runner(repo: Repository, dataset_dir: Path) -> Iterator[TaskRunner]:
    instance = TaskRunner(repo, FakeLlm(), dataset_dir)  # type: ignore[arg-type]
    await instance.start()
    yield instance
    await instance.shutdown()


async def make_task(repo: Repository, **overrides: Any):
    payload: dict[str, Any] = {"name": "t", "model_id": "Qwen3-4B", "dataset_id": "ds"}
    payload.update(overrides)
    return await repo.tasks.create(**payload)


async def run_to_completion(instance: TaskRunner, task_id: str, timeout: float = 5.0) -> None:
    await instance.submit(task_id)
    await asyncio.wait_for(instance._queue.join(), timeout)


async def seed_done(
    repo: Repository, task_id: str, count: int, score: float = 1.0
) -> None:
    """直接落 ``count`` 条已完成结果，用于构造续评场景。"""
    for idx in range(count):
        await repo.results.upsert(
            task_id,
            idx,
            ResultStatus.DONE,
            score=score,
            scores={"exact_match": score},
            output="2",
        )


# ── 正常路径 ──────────────────────────────────────────────


class TestHappyPath:
    async def test_all_samples_done_and_report_written(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        task = await make_task(repo, metrics=["exact_match"])
        await run_to_completion(runner, task.id)

        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.COMPLETED
        assert stored.total == 3
        assert stored.progress == 1.0
        assert stored.started_at is not None
        assert stored.finished_at is not None

        report = await repo.reports.get(task.id)
        assert report is not None
        assert report.metrics["n_scored"] == 3
        assert report.metrics["final"]["score"] == 0.0, "默认模板下模型答非所问"

    async def test_perfect_scores(self, repo: Repository, dataset_dir: Path) -> None:
        llm = FakeLlm(["2", "北京", "append"])
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo, metrics=["exact_match"])
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()

        report = await repo.reports.get(task.id)
        assert report is not None
        assert report.metrics["final"]["score"] == 1.0
        assert report.metrics["per_metric"]["exact_match"]["mean"] == 1.0

    async def test_one_inference_call_per_sample(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(["2", "北京", "append"])
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo)
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()
        assert llm.call_count == 3
        assert llm.ensure_calls == 1, "模型只该在任务开始前校验一次"

    async def test_prompt_uses_frozen_template(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm()
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo, prompt_template="问：{question}")
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()
        assert llm.calls[0]["messages"] == [{"role": "user", "content": "问：1+1=?"}]

    async def test_generation_params_are_passed_through(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm()
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(
                repo, max_tokens=64, temperature=0.1, top_p=0.8, enable_thinking=False
            )
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()
        call = llm.calls[0]
        assert (call["max_tokens"], call["temperature"], call["top_p"]) == (64, 0.1, 0.8)
        assert call["enable_thinking"] is False

    async def test_scores_and_final_are_both_persisted(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(["2", "北京", "append"])
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo, metrics=["exact_match", "contains"])
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()

        row = await repo.results.get(task.id, 0)
        assert json.loads(row["scores"]) == {"exact_match": 1.0, "contains": 1.0}
        assert row["score"] == 1.0
        assert row["output"] == "2"

    async def test_weighted_aggregation_reaches_report(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(["2", "不相关", "不相关"])
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(
                repo,
                metrics=["exact_match", "contains"],
                score_aggregation={
                    "method": "weighted",
                    "weights": {"exact_match": 0.75, "contains": 0.25},
                },
            )
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()

        report = await repo.reports.get(task.id)
        assert report is not None
        # 样本0 全对，样本1/2 exact=0 但 prediction 含 "2" 的只有第一个；
        # 逐指标正确性由 test_metrics 覆盖，这里只验证聚合配置真的生效。
        assert report.metrics["aggregation"] == {
            "method": "weighted",
            "weights": {"exact_match": 0.75, "contains": 0.25},
        }
        assert 0.0 <= report.metrics["final"]["score"] <= 1.0

    async def test_events_record_samples(self, repo: Repository, runner: TaskRunner) -> None:
        task = await make_task(repo)
        await run_to_completion(runner, task.id)
        events = await repo.tasks.events(task.id)
        kinds = [e.kind for e in events]
        assert kinds[0] is EventKind.CREATED
        assert kinds[1] is EventKind.STARTED
        assert kinds.count(EventKind.SAMPLE_DONE) == 3
        assert kinds[-1] is EventKind.COMPLETED

    async def test_sample_event_detail_omits_output(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        """事件流水会很长，detail 里只留 idx 与分数。"""
        task = await make_task(repo)
        await run_to_completion(runner, task.id)
        events = await repo.tasks.events(task.id)
        detail = json.loads(next(e.detail for e in events if e.kind is EventKind.SAMPLE_DONE))
        assert set(detail) == {"idx", "score"}


# ── 样本级失败 ────────────────────────────────────────────


class TestSampleFailure:
    async def test_one_bad_sample_does_not_stop_others(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(["2", "北京", "append"], fail_indices={1})
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo)
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()

        assert llm.call_count == 3, "失败后应继续跑剩余样本"
        counts = await repo.results.counts(task.id)
        assert counts == {"done": 2, "failed": 1}
        failed = await repo.results.get(task.id, 1)
        assert "推理炸了" in failed["error"]

        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.COMPLETED
        assert stored.progress == 1.0, "失败样本也计入进度，否则任务永远跑不完"

    async def test_report_records_failure_count(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(["2", "北京", "append"], fail_indices={1, 2})
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo)
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()

        report = await repo.reports.get(task.id)
        assert report is not None
        assert report.metrics["n_failed"] == 2
        assert report.metrics["n_scored"] == 1
        assert report.metrics["final"]["score"] == 1.0


# ── 任务级失败 ────────────────────────────────────────────


class TestTaskFailure:
    async def test_missing_dataset_fails_before_inference(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        task = await make_task(repo, dataset_id="nope")
        await run_to_completion(runner, task.id)

        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.FAILED
        assert "数据集不存在" in stored.error

    async def test_empty_dataset_fails(self, repo: Repository, dataset_dir: Path) -> None:
        (dataset_dir / "empty.jsonl").write_text("", encoding="utf-8")
        llm = FakeLlm()
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo, dataset_id="empty")
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()
        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.FAILED
        assert "没有样本" in stored.error
        assert llm.call_count == 0

    async def test_unknown_metric_fails_task(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        task = await repo.tasks.create(
            name="t", model_id="Qwen3-4B", dataset_id="ds", metrics=["bleu"]
        )
        await run_to_completion(runner, task.id)
        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.FAILED
        assert "bleu" in stored.error

    async def test_bad_template_fails_task(self, repo: Repository, runner: TaskRunner) -> None:
        task = await make_task(repo, prompt_template="{answer}")
        await run_to_completion(runner, task.id)
        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.FAILED
        assert "占位符" in stored.error

    async def test_bad_aggregation_fails_task(self, repo: Repository, runner: TaskRunner) -> None:
        task = await make_task(repo, score_aggregation={"method": "median"})
        await run_to_completion(runner, task.id)
        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.FAILED
        assert "median" in stored.error

    async def test_model_mismatch_fails_task(self, repo: Repository, dataset_dir: Path) -> None:
        llm = FakeLlm(loaded="other-model")
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo)
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()
        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.FAILED
        assert "模型不匹配" in stored.error
        assert llm.call_count == 0, "模型都不对，不该白跑一轮推理"

    async def test_no_model_loaded_fails_task(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(loaded=None)
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo)
            await run_to_completion(instance, task.id)
        finally:
            await instance.shutdown()
        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.FAILED
        assert "未加载模型" in stored.error


# ── 取消 ──────────────────────────────────────────────────


async def test_full_queue_rejects_without_ghost_and_can_retry(
    repo: Repository, dataset_dir: Path
) -> None:
    instance = TaskRunner(repo, FakeLlm(), dataset_dir, queue_size=1)  # type: ignore[arg-type]
    first = await make_task(repo, name="first")
    rejected = await make_task(repo, name="retry")
    # 尚未启动 worker，确定性填满队列，避免依赖睡眠竞态。
    assert await instance.submit(first.id)
    with pytest.raises(RunnerError, match="队列已满"):
        await asyncio.wait_for(instance.submit(rejected.id), timeout=0.5)
    assert not instance.is_active(rejected.id)
    assert (await repo.tasks.get(rejected.id)).status is TaskStatus.PENDING
    await instance.start()
    try:
        await asyncio.wait_for(instance._queue.join(), timeout=5)
        await run_to_completion(instance, rejected.id)
        assert (await repo.tasks.get(rejected.id)).status is TaskStatus.COMPLETED
    finally:
        await instance.shutdown()


async def test_concurrent_submissions_enqueue_task_only_once(
    repo: Repository, dataset_dir: Path
) -> None:
    instance = TaskRunner(repo, FakeLlm(), dataset_dir)  # type: ignore[arg-type]
    task = await make_task(repo)
    accepted = await asyncio.gather(*(instance.submit(task.id) for _ in range(20)))
    assert sum(accepted) == 1
    await instance.start()
    try:
        await asyncio.wait_for(instance._queue.join(), timeout=5)
        assert (await repo.tasks.get(task.id)).status is TaskStatus.COMPLETED
    finally:
        await instance.shutdown()


async def test_shutdown_during_submit_lookup_does_not_enqueue(
    repo: Repository, dataset_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance = TaskRunner(repo, FakeLlm(), dataset_dir)  # type: ignore[arg-type]
    task = await make_task(repo)
    entered = asyncio.Event()
    release = asyncio.Event()
    original_get = repo.tasks.get

    async def delayed_get(task_id: str):
        entered.set()
        await release.wait()
        return await original_get(task_id)

    monkeypatch.setattr(repo.tasks, "get", delayed_get)
    submission = asyncio.create_task(instance.submit(task.id))
    await asyncio.wait_for(entered.wait(), timeout=1)
    await instance.shutdown()
    release.set()
    with pytest.raises(RunnerError, match="关闭"):
        await asyncio.wait_for(submission, timeout=1)
    assert not instance.is_active(task.id)
    assert (await original_get(task.id)).status is TaskStatus.PENDING


class TestCancel:
    async def test_cancel_running_task_keeps_finished_results(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(delay=0.05)
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo)
            await instance.submit(task.id)
            await asyncio.sleep(0.08)
            assert await instance.cancel(task.id) is True
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()

        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.CANCELLED
        assert 0 < stored.progress < 1.0
        assert await repo.results.done_indices(task.id), "已完成的样本要留下来"

    async def test_cancelled_task_writes_no_report(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(delay=0.05)
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo)
            await instance.submit(task.id)
            await asyncio.sleep(0.08)
            await instance.cancel(task.id)
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()
        assert await repo.reports.get(task.id) is None, "半份报告会让人误以为评测做完了"

    async def test_cancel_queued_task_skips_execution(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(delay=0.05)
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            first = await make_task(repo, name="first")
            second = await make_task(repo, name="second")
            await instance.submit(first.id)
            await instance.submit(second.id)
            await asyncio.sleep(0.01)
            assert await instance.cancel(second.id) is True
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()

        assert (await repo.tasks.get(second.id)).status is TaskStatus.CANCELLED
        assert llm.call_count < 6, "第二个任务不该跑满 3 条"

    async def test_cancel_pending_task_not_queued(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        """从未提交过的 pending 任务也要能取消 —— 前端对它显示取消按钮。"""
        task = await make_task(repo)
        assert await runner.cancel(task.id) is True
        assert (await repo.tasks.get(task.id)).status is TaskStatus.CANCELLED

    async def test_cancel_pending_task_writes_event(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        task = await make_task(repo)
        await runner.cancel(task.id)
        kinds = [e.kind for e in await repo.tasks.events(task.id)]
        assert kinds == [EventKind.CREATED, EventKind.CANCELLED]

    async def test_cancel_completed_task_returns_false(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        task = await make_task(repo)
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.tasks.transition(task.id, TaskStatus.COMPLETED)
        assert await runner.cancel(task.id) is False

    async def test_cancel_failed_task_returns_false(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        """failed 不在 ALLOWED_TRANSITIONS 里，故不可取消（但可续评）。"""
        task = await make_task(repo)
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.tasks.transition(task.id, TaskStatus.FAILED, error="x")
        assert await runner.cancel(task.id) is False
        assert (await repo.tasks.get(task.id)).status is TaskStatus.FAILED

    async def test_cancel_cancelled_task_returns_false(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        task = await make_task(repo)
        await runner.cancel(task.id)
        assert await runner.cancel(task.id) is False

    async def test_cancel_unknown_task_raises(self, repo: Repository, runner: TaskRunner) -> None:
        """不存在的任务直接抛错，而不是静默返回 False 掩盖调用方的拼写错误。

        HTTP 层会先get 一次做404 判断，故对外行为不受影响。
        """
        with pytest.raises(TaskNotFoundError):
            await runner.cancel("nope")


# ── 断点续评（阶段 5） ────────────────────────────────────


class TestResume:
    async def test_resume_skips_finished_samples(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(delay=0.05)
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo)
            await instance.submit(task.id)
            await asyncio.sleep(0.08)
            await instance.cancel(task.id)
            await asyncio.wait_for(instance._queue.join(), 5.0)
            done_first = await repo.results.done_indices(task.id)
            assert done_first

            await instance.submit(task.id)
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()

        assert (await repo.tasks.get(task.id)).status is TaskStatus.COMPLETED
        assert llm.call_count == 3, "续评不该重复已完成的推理"
        assert (await repo.results.done_indices(task.id)) == {0, 1, 2}

    async def test_resume_retries_failed_samples(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        task = await make_task(repo)
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await seed_done(repo, task.id, 1)
        await repo.results.upsert(task.id, 1, ResultStatus.FAILED, error="上次炸了")
        await repo.tasks.transition(task.id, TaskStatus.FAILED, error="x")

        llm = FakeLlm(["2", "北京", "append"])
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            await instance.submit(task.id)
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()

        assert llm.call_count == 2, "只重跑 failed 的那两条"
        row = await repo.results.get(task.id, 1)
        assert row["status"] == "done"
        assert row["error"] is None

    async def test_resume_of_cancelled_task_is_allowed(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        task = await make_task(repo)
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.tasks.transition(task.id, TaskStatus.CANCELLED)

        llm = FakeLlm(["2", "北京", "append"])
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            assert await instance.submit(task.id) is True
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()
        assert (await repo.tasks.get(task.id)).status is TaskStatus.COMPLETED

    async def test_resume_records_resumed_event(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        task = await make_task(repo)
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.tasks.transition(task.id, TaskStatus.FAILED, error="x")
        instance = TaskRunner(repo, FakeLlm(["2", "北京", "append"]), dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            await instance.submit(task.id)
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()
        kinds = [e.kind for e in await repo.tasks.events(task.id)]
        assert EventKind.RESUMED in kinds

    async def test_completed_task_cannot_rerun(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        task = await make_task(repo)
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.tasks.transition(task.id, TaskStatus.COMPLETED)
        with pytest.raises(TaskNotRunnableError, match="不可运行"):
            await runner.submit(task.id)

    async def test_all_done_task_rerun_makes_no_inference_call(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        """样本已全部落库、任务却处于 failed（例如上次收尾崩了）时，
        再跑一次只该重算报告，不该重新推理。"""
        task = await make_task(repo)
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        for idx in range(3):
            await repo.results.upsert(
                task.id,
                idx,
                ResultStatus.DONE,
                score=1.0,
                scores={"exact_match": 1.0},
                output="2",
            )
        await repo.tasks.transition(task.id, TaskStatus.FAILED, error="收尾时崩了")

        llm = FakeLlm(["2", "北京", "append"])
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            await instance.submit(task.id)
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()

        assert llm.call_count == 0, "全部样本已完成，不该发任何推理请求"
        assert (await repo.tasks.get(task.id)).status is TaskStatus.COMPLETED
        report = await repo.reports.get(task.id)
        assert report is not None
        assert report.metrics["n_scored"] == 3


# ── 队列与并发 ────────────────────────────────────────────


class TestQueue:
    async def test_submit_is_idempotent(self, repo: Repository, dataset_dir: Path) -> None:
        llm = FakeLlm(delay=0.05)
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo)
            assert await instance.submit(task.id) is True
            assert await instance.submit(task.id) is False
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()

    async def test_tasks_run_serially(self, repo: Repository, dataset_dir: Path) -> None:
        """llm_server 推理并发是 1，两个任务不该同时发起推理。"""
        inflight = 0
        peak = 0
        llm = FakeLlm()
        original = llm.complete

        async def counting(model: str, messages: list[dict[str, str]], **kwargs):
            nonlocal inflight, peak
            inflight += 1
            peak = max(peak, inflight)
            try:
                return await original(model=model, messages=messages, **kwargs)
            finally:
                inflight -= 1

        llm.complete = counting  # type: ignore[assignment]
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            first = await make_task(repo, name="a")
            second = await make_task(repo, name="b")
            await instance.submit(first.id)
            await instance.submit(second.id)
            await asyncio.wait_for(instance._queue.join(), 10.0)
        finally:
            await instance.shutdown()
        assert peak == 1
        assert llm.call_count == 6

    async def test_is_active_tracks_lifecycle(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        llm = FakeLlm(delay=0.02)
        instance = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            task = await make_task(repo)
            assert instance.is_active(task.id) is False
            await instance.submit(task.id)
            assert instance.is_active(task.id) is True
            await asyncio.wait_for(instance._queue.join(), 5.0)
            assert instance.is_active(task.id) is False
        finally:
            await instance.shutdown()

    async def test_submit_after_shutdown_rejected(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        instance = TaskRunner(repo, FakeLlm(), dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        task = await make_task(repo)
        await instance.shutdown()
        with pytest.raises(RunnerError, match="关闭"):
            await instance.submit(task.id)

    async def test_snapshot_shape(self, runner: TaskRunner) -> None:
        snapshot = runner.snapshot()
        assert snapshot["running"] is True
        assert snapshot["active"] == []
        assert "dataset_dir" in snapshot


# ── 看门狗 ────────────────────────────────────────────────


class TestWatchdog:
    async def test_task_timeout_fails_task_but_keeps_results(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        """看门狗在样本之间检查：已完成的部分必须保住。"""
        llm = FakeLlm(delay=0.03)
        instance = TaskRunner(
            repo, llm, dataset_dir, task_max_seconds=0.05  # type: ignore[arg-type]
        )
        await instance.start()
        try:
            task = await make_task(repo)
            await instance.submit(task.id)
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()

        stored = await repo.tasks.get(task.id)
        assert stored.status is TaskStatus.FAILED
        assert "上限" in stored.error
        done = await repo.results.done_indices(task.id)
        assert done, "超时前的样本要留下来供续评"
        assert len(done) < 3

    async def test_zero_means_unlimited(self, repo: Repository, runner: TaskRunner) -> None:
        assert runner._task_max_seconds == 0.0


# ── 启动抢救 ──────────────────────────────────────────────


class TestFailStaleRunning:
    async def test_stale_running_becomes_failed(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        stale = await make_task(repo, name="stale")
        await repo.tasks.transition(stale.id, TaskStatus.RUNNING)

        assert await runner.fail_stale_running() == 1
        stored = await repo.tasks.get(stale.id)
        assert stored.status is TaskStatus.FAILED
        assert "重启" in stored.error

    async def test_does_not_touch_other_states(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        pending = await make_task(repo)
        assert await runner.fail_stale_running() == 0
        assert (await repo.tasks.get(pending.id)).status is TaskStatus.PENDING

    async def test_stale_task_is_resumable_afterwards(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        stale = await make_task(repo)
        await repo.tasks.transition(stale.id, TaskStatus.RUNNING)
        await seed_done(repo, stale.id, 1)

        instance = TaskRunner(repo, FakeLlm(["2", "北京", "append"]), dataset_dir)  # type: ignore[arg-type]
        await instance.start()
        try:
            await instance.fail_stale_running()
            await instance.submit(stale.id)
            await asyncio.wait_for(instance._queue.join(), 5.0)
        finally:
            await instance.shutdown()
        assert (await repo.tasks.get(stale.id)).status is TaskStatus.COMPLETED


# ── 手动重算报告 ──────────────────────────────────────────


class TestReport:
    async def test_report_recomputes_from_stored_results(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        task = await make_task(repo, metrics=["exact_match"])
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await seed_done(repo, task.id, 1)
        await repo.results.upsert(
            task.id, 1, ResultStatus.DONE, score=0.0, scores={"exact_match": 0.0}
        )

        metrics = await runner.report(task.id)
        assert metrics["n_scored"] == 2
        assert metrics["final"]["score"] == 0.5

    async def test_report_overwrites_previous(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        task = await make_task(repo)
        await repo.reports.save(task.id, task.name, {"stale": True})
        metrics = await runner.report(task.id)
        assert "stale" not in metrics
        assert metrics["n_scored"] == 0

    async def test_report_survives_missing_dataset(
        self, repo: Repository, runner: TaskRunner
    ) -> None:
        """数据集被删掉后重算报告不该 500 —— 退回无 profile 路径即可。"""
        task = await make_task(repo, dataset_id="gone")
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await seed_done(repo, task.id, 1)
        metrics = await runner.report(task.id)
        assert metrics["n_scored"] == 1
        assert "task_score" not in metrics


# ── MapFinBen 口径 ─────────────────────────────────────────


def write_mapfin_dataset(
    directory: Path,
    name: str = "mapfin_as",
    profile: str = "mapfin_AS",
    rows: list[tuple[str, str, list[str]]] | None = None,
) -> Path:
    """写一份带 ``mapfin_task`` 的数据集，形状与规范化产物一致。"""
    records = rows or [
        ("q0", "A", ["A", "B"]),
        ("q1", "B", ["A", "B"]),
        ("q2", "A", ["A", "B"]),
        ("q3", "B", ["A", "B"]),
    ]
    path = directory / f"{name}.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": identifier,
                    "query": f"指令\n{identifier}",
                    "answer": answer,
                    "choices": choices,
                    "gold": choices.index(answer),
                    "mapfin_task": profile,
                },
                ensure_ascii=False,
            )
            for identifier, answer, choices in records
        )
        + "\n",
        encoding="utf-8",
    )
    return path


class TestMapFinScoring:
    @pytest.fixture
    def mapfin_dir(self, tmp_path: Path) -> Path:
        directory = tmp_path / "datasets"
        directory.mkdir()
        write_mapfin_dataset(directory)
        return directory

    async def test_extractor_maps_output_to_choice(
        self, repo: Repository, mapfin_dir: Path
    ) -> None:
        """「答案是 B」也要被判成 B —— MapFinBen 的口径是子串匹配。"""
        llm = FakeLlm(["答案是 A。", "B", "我认为选 A", "完全答非所问"])
        runner = TaskRunner(repo, llm, mapfin_dir)  # type: ignore[arg-type]
        await runner.start()
        try:
            task = await make_task(
                repo, dataset_id="mapfin_as", metrics=["choice_match"]
            )
            await run_to_completion(runner, task.id)
            report = (await repo.reports.get(task.id)).metrics
        finally:
            await runner.shutdown()

        assert report["per_metric"]["choice_match"]["mean"] == pytest.approx(0.75)
        assert report["per_corpus_metric"]["missing_rate"]["value"] == pytest.approx(0.25)

    async def test_task_score_is_mean_of_four_metrics(
        self, repo: Repository, mapfin_dir: Path
    ) -> None:
        llm = FakeLlm(["A", "B", "A", "B"])
        runner = TaskRunner(repo, llm, mapfin_dir)  # type: ignore[arg-type]
        await runner.start()
        try:
            task = await make_task(
                repo, dataset_id="mapfin_as", metrics=["choice_match"]
            )
            await run_to_completion(runner, task.id)
            report = (await repo.reports.get(task.id)).metrics
        finally:
            await runner.shutdown()

        # 全对：四个指标都该是 1.0
        assert report["task_score"]["score"] == pytest.approx(1.0)
        assert report["task_score"]["metrics"] == [
            "choice_match",
            "weighted_f1",
            "macro_f1",
            "mcc",
        ]
        assert report["task_score"]["components"]["weighted_f1"] == pytest.approx(1.0)
        assert report["task_score"]["components"]["mcc"] == pytest.approx(1.0)

    async def test_corpus_metrics_reach_report_from_db(
        self, repo: Repository, mapfin_dir: Path
    ) -> None:
        """语料级指标走的是「从库里读 extracted 列」这条路，必须真的通。"""
        llm = FakeLlm(["A", "A", "B", "B"])
        runner = TaskRunner(repo, llm, mapfin_dir)  # type: ignore[arg-type]
        await runner.start()
        try:
            task = await make_task(
                repo, dataset_id="mapfin_as", metrics=["choice_match"]
            )
            await run_to_completion(runner, task.id)
            row = await repo.results.get(task.id, 0)
        finally:
            await runner.shutdown()

        assert json.loads(row["extracted"]) == {
            "label": "a",
            "matched": True,
            "gold": "a",
        }
        metrics = await runner.report(task.id)
        assert metrics["per_corpus_metric"]["weighted_f1"]["n"] == 4
        # 混淆矩阵 [[1,1],[1,1]]：两个 F1 都是 0.5，MCC 为 0（预测与真实
        # 完全不相关）。任务得分 = (0.5 + 0.5 + 0.5 + 0) / 4 = 0.375。
        # 这条断言的意义就在于 MCC ≠ ACC —— 只看准确率会以为模型有一半答对。
        assert metrics["task_score"]["components"]["mcc"] == pytest.approx(0.0)
        assert metrics["task_score"]["score"] == pytest.approx(0.375)

    async def test_final_is_unaffected_by_auto_added_corpus_metrics(
        self, repo: Repository, mapfin_dir: Path
    ) -> None:
        """语料级指标是自动补进计划的，但绝不能混进逐样本的 final。"""
        llm = FakeLlm(["A", "A", "B", "B"])
        runner = TaskRunner(repo, llm, mapfin_dir)  # type: ignore[arg-type]
        await runner.start()
        try:
            task = await make_task(
                repo, dataset_id="mapfin_as", metrics=["choice_match"]
            )
            await run_to_completion(runner, task.id)
            report = (await repo.reports.get(task.id)).metrics
        finally:
            await runner.shutdown()

        assert report["final"]["score"] == pytest.approx(0.5)
        assert set(report["per_metric"]) == {"choice_match"}

    async def test_task_profile_override_on_plain_dataset(
        self, repo: Repository, dataset_dir: Path
    ) -> None:
        """没有选项集的数据集不该白跑一轮推理 —— 开跑前就该失败。"""
        task = await make_task(
            repo, dataset_id="ds", metrics=["choice_match"], task_profile="mapfin_AS"
        )
        llm = FakeLlm()
        runner = TaskRunner(repo, llm, dataset_dir)  # type: ignore[arg-type]
        await runner.start()
        try:
            await run_to_completion(runner, task.id)
            reloaded = await repo.tasks.get(task.id)
        finally:
            await runner.shutdown()

        assert reloaded.status is TaskStatus.FAILED
        assert "没有 choices" in (reloaded.error or "")
        assert llm.call_count == 0, "预校验失败后不应发出任何推理请求"
        assert await repo.reports.get(task.id) is None

    async def test_plain_dataset_has_no_task_score(
        self, repo: Repository, runner: TaskRunner, dataset_dir: Path
    ) -> None:
        task = await make_task(repo, dataset_id="ds", metrics=["exact_match"])
        await run_to_completion(runner, task.id)
        report = (await repo.reports.get(task.id)).metrics
        assert "task_score" not in report
        assert "per_corpus_metric" not in report


# ── 与数据集定义的契约 ────────────────────────────────────


def test_example_dataset_shape(dataset_dir: Path) -> None:
    dataset = load_dataset(dataset_dir, "ds")
    assert dataset.total == 3
    assert dataset.samples[0].question == "1+1=?"


@pytest.mark.asyncio
async def test_dequeued_task_stays_active_and_cancellable_before_first_read(
    repo: Repository, runner: TaskRunner, monkeypatch
) -> None:
    task = await make_task(repo)
    entered, release = asyncio.Event(), asyncio.Event()
    original = repo.tasks.get

    async def gated_read(task_id: str):
        row = await original(task_id)
        if task_id == task.id and task_id in runner._queued and task_id not in runner._active:
            entered.set()
            await release.wait()
        return row

    monkeypatch.setattr(repo.tasks, "get", gated_read)
    await runner.submit(task.id)
    await asyncio.wait_for(entered.wait(), 2)
    assert runner.is_active(task.id)
    assert await runner.cancel(task.id)
    release.set()
    await asyncio.wait_for(runner._queue.join(), 2)
    assert (await original(task.id)).status is TaskStatus.CANCELLED
    assert runner._llm.call_count == 0
