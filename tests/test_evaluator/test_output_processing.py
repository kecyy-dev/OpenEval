# ruff: noqa: F811
from __future__ import annotations

import json

import pytest
from evaluator.output_processing import performance_summary, split_reasoning
from evaluator.runner import TaskRunner

from .test_runner import FakeLlm, dataset_dir, repo, run_to_completion  # noqa: F401
from .test_staged_execution import staged_task


@pytest.mark.parametrize("raw,answer,thought", [
    ("<think>错误答案 B</think>A", "A", "错误答案 B"),
    ("<THINK>first</THINK><analysis>second</analysis>2", "2", "first\n\nsecond"),
    ("尚未结束的思考</think>北京", "北京", "尚未结束的思考"),
    ("<think>unfinished", "", "unfinished"),
    ("append", "append", ""),
])
def test_reasoning_is_not_used_as_answer(raw, answer, thought):
    assert split_reasoning(raw) == (answer, thought)


async def test_staged_scoring_ignores_thoughts_and_retains_generation_on_resume(repo, dataset_dir):
    llm = FakeLlm(outputs=["<think>1</think>2", "<think>上海</think>北京", "append"])
    runner = TaskRunner(repo, llm, dataset_dir)
    task = await staged_task(repo, dataset_dir)
    await runner.start()
    try:
        await run_to_completion(runner, task.id)
        rows = await repo.results.list_paged(task.id)
        assert rows[0]["output"] == "<think>1</think>2"
        assert rows[0]["generation"]["answer"] == "2"
        assert rows[0]["generation"]["reasoning"] == "1"
        assert rows[0]["input_hash"]
        assert all(row["generation"]["generation_seconds"] >= 0 for row in rows)
        metrics = (await repo.reports.get(task.id)).metrics
        assert metrics["final"]["score"] == 1
        assert metrics["performance"]["measured_samples"] == 3
        assert metrics["performance"]["reasoning_characters"]["total"] == 3
        first = json.dumps([row["generation"] for row in rows], sort_keys=True)
        # 重建报告不重算生成耗时、不重复计入 token。
        await runner.report(task.id)
        assert json.dumps([row["generation"] for row in await repo.results.list_paged(task.id)],
                          sort_keys=True) == first
    finally:
        await runner.shutdown()


def test_missing_old_telemetry_is_not_estimated():
    result = performance_summary([])
    assert result["measured_samples"] == 0
    assert result["tokens_per_second"] is None
    assert result["generation_seconds"]["mean"] is None
