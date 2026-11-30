from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from webui.services.job_service import TERMINAL, JobService, JobStore


async def settled(service: JobService, job_id: str) -> dict:
    async def wait() -> dict:
        while True:
            row = service.store.get(job_id)
            if row["status"] in TERMINAL:
                return row
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(wait(), 4)


@pytest.fixture
def service(tmp_path):
    return JobService(JobStore(str(tmp_path / "jobs.db")))


@pytest.mark.asyncio
async def test_mapping_job_preserves_source_and_links_dataset_artifact(service):
    service.evaluations = AsyncMock()
    service.evaluations._request.return_value = {
        "type": "dataset", "dataset_id": "mapped", "path": "data/datasets/mapped.jsonl", "count": 3,
    }
    payload = {"root": 0, "file": "raw.json", "record_path": "", "fingerprint": "a" * 64,
               "rules": [], "dataset_id": "mapped"}
    row = service.submit("data_mapping", payload)
    result = await settled(service, row["id"])
    assert result["status"] == "completed"
    assert result["artifact"]["dataset_id"] == "mapped"
    service.evaluations._request.assert_awaited_once_with(
        "POST", "/data-mapping/build", payload=payload, timeout=300
    )
    await service.close()


@pytest.mark.asyncio
async def test_mapping_failed_validation_is_visible_in_task_center(service):
    service.evaluations = AsyncMock()
    service.evaluations._request.return_value = {"error": "字段不完整"}
    row = service.submit("data_mapping", {"dataset_id": "mapped"})
    result = await settled(service, row["id"])
    assert result["status"] == "failed" and result["error"] == "字段不完整"
    await service.close()


@pytest.mark.asyncio
async def test_download_immediate_submission_and_durable_result(service, tmp_path):
    service.downloads = AsyncMock()
    service.downloads.start.return_value = {"id": "native-download"}
    service.downloads.task.return_value = {
        "status": "done",
        "target": "models/demo",
        "percent": 100,
    }
    payload = {"repo_id": "org/demo", "kind": "model", "source": "mirror",
               "selected_files": ["README.md"]}
    row = service.submit("download", payload)
    assert row["status"] == "pending"
    assert service.store.get(row["id"])["id"] == row["id"]
    result = await settled(service, row["id"])
    assert result["artifact"]["path"] == "models/demo"
    assert result["native_id"] == "native-download"
    assert service.store.get(row["id"])["payload"] == payload
    service.downloads.start.assert_awaited_once_with(payload)
    await service.close()
    store = JobStore(str(tmp_path / "jobs.db"))
    assert store.get(row["id"])["status"] == "completed"
    store.close()


@pytest.mark.asyncio
async def test_evaluation_retry_reuses_checkpoint(service):
    service.evaluations = AsyncMock()
    service.evaluations.create_task.return_value = {"id": "checkpoint"}
    service.evaluations.run_task.return_value = {"queued": True}
    service.evaluations.get_task.return_value = {"task": {"status": "failed", "error": "offline"}}
    original = service.submit("evaluation", {"name": "demo", "model_id": "m", "dataset_id": "d"})
    await settled(service, original["id"])
    service.evaluations.get_task.return_value = {
        "task": {"status": "completed", "progress": 100},
        "report": {"n_scored": 1},
    }
    retry = service.retry(original["id"])
    result = await settled(service, retry["id"])
    assert result["native_id"] == "checkpoint"
    assert result["parent_id"] == original["id"]
    assert result["artifact"]["metrics"] == {"n_scored": 1}
    assert service.evaluations.create_task.await_count == 1
    assert service.evaluations.run_task.await_count == 2
    await service.close()


@pytest.mark.asyncio
async def test_dependency_failure_does_not_dispatch(service):
    service.downloads = AsyncMock()
    service.downloads.start.return_value = {"error": "download rejected"}
    service.models = AsyncMock()
    first = service.submit("download", {"repo_id": "org/demo"})
    second = service.submit("deploy", {"model_name": "demo"}, depends_on=[first["id"]])
    assert (await settled(service, first["id"]))["status"] == "failed"
    assert (await settled(service, second["id"]))["status"] == "blocked"
    service.models.reload_model.assert_not_awaited()
    await service.close()


@pytest.mark.asyncio
async def test_cancel_during_dispatch_is_not_overwritten(service):
    entered, release = asyncio.Event(), asyncio.Event()
    service.downloads = AsyncMock()

    async def start(payload):
        entered.set()
        await release.wait()
        return {"id": "native"}

    service.downloads.start.side_effect = start
    service.downloads.cancel.return_value = {"cancelled": True}
    service.downloads.task.return_value = {"status": "cancelled"}
    row = service.submit("download", {"repo_id": "org/demo"})
    await entered.wait()
    await service.cancel(row["id"])
    release.set()
    assert (await settled(service, row["id"]))["status"] == "cancelled"
    service.downloads.cancel.assert_awaited_once_with("native")
    await service.close()


@pytest.mark.asyncio
async def test_cancel_queued_model_does_not_unload_current_model(service):
    service.models = AsyncMock()
    await service.model_lock.acquire()
    row = service.submit("deploy", {"model_name": "demo"})
    await asyncio.sleep(0)
    await service.cancel(row["id"])
    service.model_lock.release()
    await asyncio.sleep(0)
    service.models.reload_model.assert_not_awaited()
    service.models.unload_model.assert_not_awaited()
    await service.close()


@pytest.mark.asyncio
async def test_restore_existing_native_task_without_resubmitting(service, tmp_path):
    service.schedule = lambda _: None
    row = service.submit("download", {"repo_id": "org/demo"})
    service.store.save(row, native_id="native", status="running", started_at="yesterday")
    await service.close()
    restored = JobService(JobStore(str(tmp_path / "jobs.db")))
    restored.downloads = AsyncMock()
    restored.downloads.task.return_value = {"status": "done", "target": "models/demo"}
    await restored.restore()
    assert (await settled(restored, row["id"]))["status"] == "completed"
    restored.downloads.start.assert_not_awaited()
    await restored.close()


@pytest.mark.asyncio
async def test_model_operation_serialization(service):
    service.models = AsyncMock()
    loaded = ""

    async def reload(payload):
        nonlocal loaded
        loaded = payload["model_name"]
        await asyncio.sleep(0.01)
        return {"status": "loading"}

    async def runtime():
        return {"model": loaded, "ready": True, "busy": False}

    service.models.reload_model.side_effect = reload
    service.models.get_runtime.side_effect = runtime
    a = service.submit("deploy", {"model_name": "a"})
    b = service.submit("deploy", {"model_name": "b"})
    assert (await settled(service, a["id"]))["artifact"]["model_id"] == "a"
    assert (await settled(service, b["id"]))["artifact"]["model_id"] == "b"
    await service.close()


@pytest.mark.asyncio
async def test_report_and_external_registration_are_tasks(service):
    service.evaluations = AsyncMock()
    service.evaluations.rebuild_report.return_value = {"metrics": {"n_scored": 1}}
    row = service.submit("report", {"task_id": "eval"})
    assert (await settled(service, row["id"]))["artifact"]["task_id"] == "eval"
    row = service.submit("connect", {"model_id": "demo", "endpoint": "http://localhost:9999/v1"})
    assert (await settled(service, row["id"]))["artifact"]["status"] == "configured_only"
    assert service.store.db.execute("SELECT count(*) FROM resource").fetchone()[0] == 1
    with pytest.raises(ValueError):
        service.submit("connect", {"model_id": "demo", "endpoint": "http://user:secret@localhost"})
    await service.close()


def test_capacity_and_secrets_rejected_before_persistence(service):
    service.schedule = lambda _: None
    with pytest.raises(ValueError):
        service.submit("download", {"repo_id": "x", "token": "secret"})
    assert service.store.all() == []
    for _ in range(100):
        service.submit("download", {"repo_id": "x"})
    with pytest.raises(ValueError, match="队列已满"):
        service.submit("download", {"repo_id": "x"})
    service.store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"endpoint": "http://user:secret@example.com/v1", "model_id": "m"},
        {"endpoint": "http://example.com/v1?token=secret", "model_id": "m"},
    ],
)
async def test_credentials_are_rejected_before_persistence(service, payload):
    with pytest.raises(ValueError, match="凭据"):
        service.submit("connect", payload)
    assert service.store.all() == []
    await service.close()


@pytest.mark.asyncio
async def test_import_history_is_idempotent_and_preserves_checkpoint(service):
    service.downloads = AsyncMock()
    service.evaluations = AsyncMock()
    service.downloads.tasks.return_value = {"tasks": []}
    service.evaluations.list_tasks.return_value = {
        "tasks": [
            {
                "id": "old",
                "status": "failed",
                "name": "old evaluation",
                "model_id": "m",
                "dataset_id": "d",
            }
        ]
    }
    await service.import_history()
    await service.import_history()
    rows = service.store.all()
    assert len(rows) == 1
    assert rows[0]["native_id"] == "old"
    assert rows[0]["status"] == "failed"
    await service.close()


@pytest.mark.asyncio
async def test_chat_submission_is_durable_and_failed_response_is_not_success(service):
    service.models = AsyncMock()
    service.models.chat_completion.return_value = {"choices": [{"message": {"content": "4"}}]}
    job = service.submit("chat", {"messages": [{"role": "user", "content": "2+2"}], "model": "m"})
    result = await settled(service, job["id"])
    assert result["artifact"]["result"]["choices"][0]["message"]["content"] == "4"
    service.models.chat_completion.return_value = {"error": "offline"}
    bad = service.submit("chat", {"messages": [], "model": "m"})
    assert (await settled(service, bad["id"]))["status"] == "failed"
    await service.close()


@pytest.mark.asyncio
async def test_offline_executor_is_retried_without_resubmission(service):
    service.downloads = AsyncMock()
    service.downloads.start.return_value = {"id": "native"}
    service.downloads.task.side_effect = [{"error": "offline"}, {"status": "done", "percent": 100}]
    job = service.submit("download", {"repo_id": "demo/model"})
    result = await settled(service, job["id"])
    assert result["status"] == "completed"
    assert any(event["status"] == "disconnected" for event in result["events"])
    assert service.downloads.start.await_count == 1
    await service.close()


@pytest.mark.asyncio
async def test_cancelled_evaluation_has_checkpoint_not_fabricated_report(service):
    service.evaluations = AsyncMock()
    service.evaluations.create_task.return_value = {"id": "native"}
    service.evaluations.run_task.return_value = {"queued": True}
    service.evaluations.get_task.return_value = {"task": {"status": "cancelled"}, "report": None}
    job = service.submit("evaluation", {"name": "partial", "model_id": "m", "dataset_id": "d"})
    result = await settled(service, job["id"])
    assert result["artifact"]["type"] == "checkpoint"
    await service.close()
