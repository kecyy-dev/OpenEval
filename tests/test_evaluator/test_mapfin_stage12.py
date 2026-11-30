"""兼容协议、五任务导入、异步摘要评分与远程 API 的验收。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from evaluator.datasets import Sample, load_dataset
from evaluator.db import Database
from evaluator.embeddings import EmbeddingClient, cosine
from evaluator.inference import InferenceError, LlmClient
from evaluator.mapfin_import import TASKS, import_mapfin
from evaluator.mapfin_protocol import PROTOCOL, choice_acc, strict_acc, strict_choice, strict_mcc
from evaluator.metrics import exact_match
from evaluator.normalize.build import NormalizeError
from evaluator.repository import Repository
from evaluator.runner import TaskRunner
from evaluator.scoring import match_choice, mcc


def make_sources(root: Path) -> None:
    """同一前缀的逐条选项顺序故意不同，防止归一化时被众数替代。"""
    for task in TASKS:
        directory = root / f"MapFin{task}"
        directory.mkdir(parents=True)
        for split in ("train", "valid", "test"):
            rows = [{"id": "first", "query": "same prefix", "answer": "A"}]
            if task in {"AS", "SA", "TC"}:
                rows[0].update(choices=["A", "B"], gold=0)
                rows.append({
                    "id": "second", "query": "same prefix", "answer": "B",
                    "choices": ["B", "A"], "gold": 0,
                })
            (directory / f"MapFin{task}_{split}.json").write_text(
                json.dumps(rows), encoding="utf-8"
            )


def test_protocol_preserves_reference_case_and_unicode_rules() -> None:
    sample = Sample(0, "q", "Ａ", {"choices": ["Ａ", "A", "ß"], "gold": 0})
    assert strict_choice("A", sample).label == "a"
    assert choice_acc("A", "Ａ", sample) == 0
    assert match_choice("A", sample).label == "a"
    assert strict_choice("SS", sample).label == "missing"
    assert match_choice("SS", sample).label == "ss"
    assert strict_acc(" a ", "A", sample) == 0
    assert exact_match(" a ", "A", sample) == 1
    assert strict_acc("a  b", "a b", sample) == 0
    assert strict_acc("a ", "a", sample) == 1


def test_reference_first_substring_and_empty_choice() -> None:
    sample = Sample(0, "q", "negative", {"choices": ["positive", "negative"], "gold": 1})
    assert strict_choice("not positive, negative", sample).label == "positive"
    empty = Sample(0, "q", "", {"choices": ["", "A"], "gold": 0})
    assert choice_acc("anything", "", empty) == 1  # 官方空选项也参与子串匹配。


def test_mcc_merges_all_unknown_predictions() -> None:
    pairs = [("x", "a"), ("y", "b"), ("a", "a"), ("b", "b")]
    expected = mcc([("unknown", "a"), ("unknown", "b"), ("a", "a"), ("b", "b")])
    assert strict_mcc(pairs) == pytest.approx(expected)
    assert strict_mcc([]) == 0
    assert strict_mcc([("a", "a")]) == 0
    assert strict_mcc([("b", "a"), ("a", "b")]) == -1


def test_import_all_tasks_splits_preserves_raw_data(tmp_path: Path) -> None:
    source, dest = tmp_path / "raw", tmp_path / "processed"
    make_sources(source)
    before = {path: path.read_bytes() for path in source.rglob("*.json")}
    preview = import_mapfin(source, dest, splits=("train", "valid", "test"))
    assert preview["ok"] and len(preview["datasets"]) == 15
    assert not dest.exists()
    result = import_mapfin(source, dest, splits=("train", "valid", "test"), dry_run=False)
    assert result["ok"]
    samples = load_dataset(dest, "mapfin_as_valid").samples
    assert samples[0].metadata["choices"] == ["A", "B"]
    assert samples[1].metadata["choices"] == ["B", "A"]
    assert samples[1].metadata["gold"] == 0
    assert samples[1].metadata["choices_source"] == "source"
    assert samples[0].metadata["scoring_protocol"] == PROTOCOL
    assert len(samples[0].metadata["source_sha256"]) == 64
    assert all(path.read_bytes() == content for path, content in before.items())
    with pytest.raises(NormalizeError, match="拒绝覆盖"):
        import_mapfin(source, dest, dry_run=False)


def test_import_preflight_failure_does_not_write_partial_batch(tmp_path: Path) -> None:
    source, dest = tmp_path / "raw", tmp_path / "processed"
    make_sources(source)
    path = source / "MapFinTS" / "MapFinTS_test.json"
    path.write_text('[{"query":"missing answer"}]', encoding="utf-8")
    with pytest.raises(NormalizeError):
        import_mapfin(source, dest, dry_run=False)
    assert not dest.exists()
    with pytest.raises(NormalizeError):
        import_mapfin(source, source / "out", dry_run=False)
    with pytest.raises(NormalizeError):
        import_mapfin(source, dest, limit=1, dry_run=False)


async def test_remote_openai_needs_no_openeval_health() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        assert request.headers["Authorization"] == "Bearer secret"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "remote-model"}]})
        body = json.loads(request.content)
        assert "enable_thinking" not in body
        assert body["temperature"] == 0
        return httpx.Response(200, json={"choices": [{"message": {"content": "A"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LlmClient(
            "https://remote.test/v1", client=http, api_mode="openai", api_key="secret"
        )
        assert await client.ensure_model("remote-model") == "remote-model"
        assert (await client.complete(
            model="remote-model", messages=[{"role": "user", "content": "q"}], temperature=0
        )).text == "A"
        with pytest.raises(InferenceError, match="未提供模型"):
            await client.ensure_model("unknown")
    assert "/health" not in seen


async def test_embeddings_reference_truncation_index_order_retry_cache() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(429)
        assert request.url.path == "/v1/embeddings"
        return httpx.Response(200, json={"data": [
            {"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}
        ]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = EmbeddingClient("https://embed.test/v1", client=http)
        assert await client.similarity("a" * 4001, "b") == 0
        assert calls[-1]["input"] == ["a" * 4000, "b"]
        assert await client.similarity("a" * 4001, "b") == 0
        assert len(calls) == 2
        assert await client.similarity("", "b") == 0
        assert len(calls) == 2
    assert cosine([1, 0], [-1, 0]) == -1


@pytest.mark.parametrize("vectors", [([], []), ([0], [1]), ([float("nan")], [1]), ([1], [1, 2])])
def test_invalid_embeddings_fail_explicitly(vectors) -> None:
    with pytest.raises(InferenceError):
        cosine(*vectors)


@pytest.mark.parametrize("task", TASKS)
async def test_five_task_execution(tmp_path: Path, fake_llm, task: str) -> None:
    source, dest = tmp_path / "raw", tmp_path / "processed"
    make_sources(source)
    import_mapfin(source, dest, tasks=(task,), splits=("valid",), dry_run=False)
    fake_llm.outputs = ["A", "B"] if task in {"AS", "SA", "TC"} else ["A"]

    def handler(request: httpx.Request) -> httpx.Response:
        count = len(json.loads(request.content)["input"])
        return httpx.Response(200, json={"data": [
            {"index": i, "embedding": [1, 0]} for i in range(count)
        ]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        embeddings = EmbeddingClient("https://embed.test", client=http)
        repo = Repository(Database(tmp_path / "eval.db"))
        await repo.connect()
        runner = TaskRunner(repo, fake_llm, dest, embeddings=embeddings)
        try:
            created = await repo.tasks.create(
                name="验收", model_id="Qwen3-4B", dataset_id=f"mapfin_{task.lower()}_valid",
                task_profile=f"mapfin_{task}", scoring_protocol=PROTOCOL,
            )
            assert (await repo.tasks.get(created.id)).scoring_protocol == PROTOCOL
            await runner.start()
            await runner.submit(created.id)
            for _ in range(500):
                state = await repo.tasks.get(created.id)
                if state.is_settled:
                    break
                await asyncio.sleep(0.01)
            assert state.status.value == "completed", state.error
            report = await repo.reports.get(created.id)
            assert report.metrics["scoring_protocol"] == PROTOCOL
            assert report.metrics["task_score"]["score"] == 1
            assert report.metrics["reference_metrics"]
        finally:
            await runner.shutdown()
            await repo.close()


async def test_missing_embedding_configuration_fails_before_generation(tmp_path, fake_llm) -> None:
    source, dest = tmp_path / "raw", tmp_path / "processed"
    make_sources(source)
    import_mapfin(source, dest, tasks=("TS",), splits=("valid",), dry_run=False)
    repo = Repository(Database(tmp_path / "eval.db"))
    await repo.connect()
    runner = TaskRunner(repo, fake_llm, dest)
    try:
        task = await repo.tasks.create(
            name="摘要", model_id="Qwen3-4B", dataset_id="mapfin_ts_valid",
            task_profile="mapfin_TS", scoring_protocol=PROTOCOL,
        )
        await runner._execute(task.id)
        failed = await repo.tasks.get(task.id)
        assert failed.status.value == "failed"
        assert "嵌入" in failed.error
        assert not fake_llm.calls
    finally:
        await repo.close()


def test_import_api_and_automatic_protocol_freezing(client, tmp_path, monkeypatch) -> None:
    from evaluator.config import settings

    source = tmp_path / "raw"
    make_sources(source)
    monkeypatch.setattr(settings, "mapfin_source_dir", str(source))
    assert client.post("/datasets/mapfin/import", json={}).json()["dry_run"]
    response = client.post("/datasets/mapfin/import", json={"dry_run": False})
    assert response.status_code == 200 and response.json()["ok"]
    created = client.post("/tasks", json={
        "name": "兼容任务", "model_id": "Qwen3-4B", "dataset_id": "mapfin_as_valid"
    })
    assert created.status_code == 201, created.text
    task = created.json()
    assert task["scoring_protocol"] == PROTOCOL
    assert task["metrics"] == ["mapfin_choice_match", "weighted_f1", "macro_f1", "mcc"]
    assert client.get(f"/tasks/{task['id']}").json()["task"]["scoring_protocol"] == PROTOCOL
    assert client.post("/datasets/mapfin/import", json={"dry_run": False}).status_code == 422
    assert client.post("/tasks", json={
        "name": "非法协议", "model_id": "Qwen3-4B", "dataset_id": "ds",
        "scoring_protocol": "unknown",
    }).status_code == 422
    assert client.post("/tasks", json={
        "name": "无身份", "model_id": "Qwen3-4B", "dataset_id": "ds",
        "scoring_protocol": PROTOCOL,
    }).status_code == 422


async def test_embedding_4xx_and_malformed_response_are_not_retried() -> None:
    for status, payload in (
        (401, {}),
        (200, {"data": [{"index": 0, "embedding": [1]}]}),
        (200, {"data": [{"index": 0, "embedding": "bad"},
                        {"index": 1, "embedding": [1]}]}),
    ):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(status, json=payload)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = EmbeddingClient("https://embed.test", client=http)
            with pytest.raises(InferenceError):
                await client.similarity("a", "b")
        assert len(calls) == 1


async def test_failed_compatible_sample_produces_no_official_score(tmp_path, fake_llm) -> None:
    source, dest = tmp_path / "raw", tmp_path / "processed"
    make_sources(source)
    import_mapfin(source, dest, tasks=("QA",), splits=("valid",), dry_run=False)

    async def fail(**kwargs):
        raise InferenceError("服务暂不可用")

    fake_llm.complete = fail
    repo = Repository(Database(tmp_path / "eval.db"))
    await repo.connect()
    runner = TaskRunner(repo, fake_llm, dest)
    try:
        task = await repo.tasks.create(
            name="失败任务", model_id="Qwen3-4B", dataset_id="mapfin_qa_valid",
            task_profile="mapfin_QA", scoring_protocol=PROTOCOL,
        )
        await runner._execute(task.id)
        assert (await repo.tasks.get(task.id)).status.value == "failed"
        report = (await repo.reports.get(task.id)).metrics
        assert report["complete"] is False
        assert "task_score" not in report
        assert report["n_failed"] == 1
    finally:
        await repo.close()
