# ruff: noqa: F811
from __future__ import annotations

import pytest
from evaluator import runner as runner_module
from evaluator.datasets import load_dataset
from evaluator.execution_config import dataset_fingerprint, sample_selection
from evaluator.models import TaskStatus
from evaluator.runner import TaskRunner
from evaluator.script_metrics import script_metadata, validate_metric_config

from .test_runner import FakeLlm, dataset_dir, make_task, repo, run_to_completion  # noqa: F401


async def staged_task(repo, dataset_dir, **config):
    return await make_task(
        repo,
        runtime_config={
            "execution_mode": "staged",
            "dataset_fingerprint": dataset_fingerprint(load_dataset(dataset_dir, "ds").samples),
            **config,
        },
    )


async def test_generation_is_fully_saved_before_scoring(repo, dataset_dir, monkeypatch):
    llm = FakeLlm(outputs=["2", "北京", "append"])
    runner = TaskRunner(repo, llm, dataset_dir)
    original = runner_module._score_sample
    observed = []
    def score(*args, **kwargs):
        observed.append(llm.call_count)
        return original(*args, **kwargs)
    monkeypatch.setattr(runner_module, "_score_sample", score)
    task = await staged_task(repo, dataset_dir)
    await runner.start()
    try:
        await run_to_completion(runner, task.id)
        assert observed == [3, 3, 3]
        assert (await repo.tasks.get(task.id)).status is TaskStatus.COMPLETED
        rows = await repo.results.list_paged(task.id)
        for index, row in enumerate(rows):
            assert row["input_snapshot"]["messages"] == llm.calls[index]["messages"]
            assert row["input_snapshot"]["sample"]["question"]
            assert len(row["input_hash"]) == 64
        assert (await repo.reports.get(task.id)).metrics["final"]["score"] == 1
    finally:
        await runner.shutdown()


async def test_scoring_failure_resume_after_restart_reuses_outputs_without_model(
    repo, dataset_dir, monkeypatch
):
    llm = FakeLlm(outputs=["2", "北京", "append"])
    runner = TaskRunner(repo, llm, dataset_dir)
    task = await staged_task(repo, dataset_dir)
    original = runner_module._score_sample
    def broken(*args, **kwargs):
        raise ValueError("temporary metric error")
    monkeypatch.setattr(runner_module, "_score_sample", broken)
    await runner.start()
    await run_to_completion(runner, task.id)
    assert (await repo.tasks.get(task.id)).status is TaskStatus.FAILED
    before = await repo.results.list_paged(task.id)
    assert all(row["output"] is not None and row["input_hash"] for row in before)
    await runner.shutdown()
    monkeypatch.setattr(runner_module, "_score_sample", original)
    offline = FakeLlm(loaded=None)
    resumed = TaskRunner(repo, offline, dataset_dir)
    await resumed.start()
    try:
        await run_to_completion(resumed, task.id)
        assert (await repo.tasks.get(task.id)).status is TaskStatus.COMPLETED
        assert offline.call_count == offline.ensure_calls == 0
        assert [r["output"] for r in await repo.results.list_paged(task.id)] == [
            r["output"] for r in before
        ]
        assert [r["input_hash"] for r in await repo.results.list_paged(task.id)] == [
            r["input_hash"] for r in before
        ]
    finally:
        await resumed.shutdown()


async def test_resume_rejects_changed_input_and_preserves_original_checkpoint(
    repo, dataset_dir, monkeypatch
):
    llm = FakeLlm(outputs=["2"])
    runner = TaskRunner(repo, llm, dataset_dir)
    task = await staged_task(repo, dataset_dir)
    original_score = runner_module._score_sample
    monkeypatch.setattr(
        runner_module, "_score_sample", lambda *args: (_ for _ in ()).throw(ValueError("retry"))
    )
    await runner.start()
    try:
        await run_to_completion(runner, task.id)
        before = await repo.results.list_paged(task.id)
        path = dataset_dir / "ds.jsonl"
        original_data = path.read_text(encoding="utf-8")
        path.write_text(original_data.replace("1+1=?", "1+2=?"), encoding="utf-8")
        monkeypatch.setattr(runner_module, "_score_sample", original_score)
        await run_to_completion(runner, task.id)
        assert "第 1 条原始输入" in (await repo.tasks.get(task.id)).error
        assert await repo.results.list_paged(task.id) == before
        assert llm.call_count == 3
        path.write_text(original_data, encoding="utf-8")
        await run_to_completion(runner, task.id)
        assert (await repo.tasks.get(task.id)).status is TaskStatus.COMPLETED
        assert llm.call_count == 3
    finally:
        await runner.shutdown()


async def test_failed_generation_only_retries_missing_output(repo, dataset_dir):
    llm = FakeLlm(fail_indices={1})
    runner = TaskRunner(repo, llm, dataset_dir)
    task = await staged_task(repo, dataset_dir)
    await runner.start()
    try:
        await run_to_completion(runner, task.id)
        rows = await repo.results.list_paged(task.id)
        assert (await repo.tasks.get(task.id)).status is TaskStatus.FAILED
        assert [r["status"] for r in rows] == ["pending", "failed", "pending"]
        await run_to_completion(runner, task.id)
        assert llm.call_count == 4
        assert (await repo.tasks.get(task.id)).status is TaskStatus.COMPLETED
    finally:
        await runner.shutdown()


async def test_cancelled_generation_keeps_input_and_resumes(repo, dataset_dir):
    llm = FakeLlm()
    runner = TaskRunner(repo, llm, dataset_dir)
    task = await staged_task(repo, dataset_dir)
    original = llm.complete
    async def cancel_after_first(**kwargs):
        completion = await original(**kwargs)
        if llm.call_count == 1:
            await runner.cancel(task.id)
        return completion
    llm.complete = cancel_after_first
    await runner.start()
    try:
        await run_to_completion(runner, task.id)
        assert (await repo.tasks.get(task.id)).status is TaskStatus.CANCELLED
        assert (await repo.results.list_paged(task.id))[0]["input_snapshot"]
        await run_to_completion(runner, task.id)
        assert llm.call_count == 3
        assert (await repo.tasks.get(task.id)).status is TaskStatus.COMPLETED
    finally:
        await runner.shutdown()


@pytest.mark.parametrize(
    "selection,count",
    [
        ({"mode": "count", "value": 2}, 2),
        ({"mode": "percent", "value": 30}, 1),
        ({"mode": "percent", "value": 50}, 2),
        ({"mode": "all"}, 3),
    ],
)
async def test_selected_scope_limits_generation_and_scoring(repo, dataset_dir, selection, count):
    llm = FakeLlm()
    runner = TaskRunner(repo, llm, dataset_dir)
    task = await staged_task(repo, dataset_dir, sample_selection=selection)
    await runner.start()
    try:
        await run_to_completion(runner, task.id)
        assert llm.call_count == count
        assert (await repo.tasks.get(task.id)).total == count
        assert (await repo.reports.get(task.id)).metrics["n_total"] == count
    finally:
        await runner.shutdown()


async def test_script_receives_frozen_special_configuration(repo, dataset_dir):
    code = ('CONFIG_SCHEMA = {"threshold":{"type":"number","required":True,"min":0,"max":1}}\n'
            'def score(p,r,s): return s["metric_config"]["threshold"]')
    task = await make_task(
        repo,
        metrics=["configured"],
        runtime_config={
            "execution_mode": "staged",
            "metric_definitions": {"configured": {"code": code}},
            "metric_configs": {"configured": {"threshold": 0.7}},
        },
    )
    runner = TaskRunner(repo, FakeLlm(), dataset_dir)
    await runner.start()
    try:
        await run_to_completion(runner, task.id)
        assert (await repo.tasks.get(task.id)).status is TaskStatus.COMPLETED
        assert (await repo.reports.get(task.id)).metrics["final"]["score"] == pytest.approx(0.7)
    finally:
        await runner.shutdown()


def test_metric_schema_and_sampling_validation():
    metadata = script_metadata('CONFIG_SCHEMA={"n":{"type":"integer","default":3,"min":1}}')
    assert validate_metric_config(metadata["config_schema"], {}) == {"n":3}
    with pytest.raises(ValueError):
        validate_metric_config(metadata["config_schema"], {"n":True})
    for selection in (
        {"mode": "count", "value": True},
        {"mode": "percent", "value": 101},
        {"mode": "percent", "value": 0},
    ):
        with pytest.raises(ValueError):
            sample_selection(selection, 100)
