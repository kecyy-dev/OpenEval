"""只有 chat 接口的远程 HF 后端兼容验证。"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from evaluator.db import Database
from evaluator.inference import LlmClient, ModelMismatchError
from evaluator.mapfin_protocol import PROTOCOL
from evaluator.models import TaskStatus
from evaluator.repository import Repository
from evaluator.runner import TaskRunner


def test_chat_only_requires_explicit_model_identity() -> None:
    with pytest.raises(ValueError, match="llm_model_id"):
        LlmClient("http://backend.test", api_mode="openai_chat")


async def test_chat_only_backend_without_models_or_usage() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        body = json.loads(request.content)
        assert "enable_thinking" not in body
        assert body["model"] == "Qwen2.5-7B-Instruct"
        return httpx.Response(200, json={"choices": [{
            "message": {"content": "4"}, "finish_reason": "stop"
        }]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LlmClient("http://backend.test/v1", api_mode="openai_chat",
                           model_id="Qwen2.5-7B-Instruct", client=http)
        assert await client.ensure_model("Qwen2.5-7B-Instruct") == "Qwen2.5-7B-Instruct"
        with pytest.raises(ModelMismatchError):
            await client.ensure_model("wrong")
        with pytest.raises(ModelMismatchError):
            await client.complete(model="wrong", messages=[{"role": "user", "content": "q"}])
        result = await client.complete(model="Qwen2.5-7B-Instruct",
                                       messages=[{"role": "user", "content": "q"}])
        assert result.text == "4" and result.total_tokens == 0
        assert seen == ["/v1/chat/completions"]


async def test_chat_only_rejects_reported_model_mismatch() -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"model": "wrong", "choices": [
            {"message": {"content": "4"}}
        ]})
    )) as http:
        client = LlmClient("http://backend.test", api_mode="openai_chat",
                           model_id="expected", client=http)
        with pytest.raises(ModelMismatchError):
            await client.complete(model="expected", messages=[{"role": "user", "content": "q"}])


async def test_chat_only_report_records_unverified_identity(tmp_path) -> None:
    directory = tmp_path / "datasets"
    directory.mkdir()
    (directory / "qa.jsonl").write_text(
        json.dumps({"query": "2+2", "answer": "4", "mapfin_task": "mapfin_QA",
                    "scoring_protocol": PROTOCOL}), encoding="utf-8"
    )
    repo = Repository(Database(tmp_path / "eval.db"))
    await repo.connect()
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "4"}}]})
    )) as http:
        client = LlmClient("http://backend.test", api_mode="openai_chat",
                           model_id="Qwen2.5-7B-Instruct", client=http)
        runner = TaskRunner(repo, client, directory)
        try:
            task = await repo.tasks.create(name="外部", model_id=client.model_id,
                                           dataset_id="qa", task_profile="mapfin_QA",
                                           scoring_protocol=PROTOCOL)
            await runner.start()
            await runner.submit(task.id)
            for _ in range(300):
                state = await repo.tasks.get(task.id)
                if state.status in {TaskStatus.COMPLETED, TaskStatus.FAILED}:
                    break
                await asyncio.sleep(0.01)
            assert state.status == TaskStatus.COMPLETED
            report = await repo.reports.get(task.id)
            assert report.metrics["inference"]["model_verification"] == "configured_only"
            assert report.metrics["task_score"]["score"] == 1
        finally:
            await runner.shutdown()
            await repo.close()


def test_qwen_last_token_pooling_supports_both_padding_sides() -> None:
    torch = pytest.importorskip("torch")
    from scripts.embedding_server import last_token_pool

    hidden = torch.arange(12).reshape(2, 3, 2)
    left = torch.tensor([[0, 1, 1], [1, 1, 1]])
    right = torch.tensor([[1, 1, 0], [1, 1, 1]])
    assert torch.equal(last_token_pool(hidden, left), hidden[:, -1])
    assert torch.equal(last_token_pool(hidden, right), torch.stack([hidden[0, 1], hidden[1, 2]]))
