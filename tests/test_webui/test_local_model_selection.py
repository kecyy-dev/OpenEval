"""未加载模型可选；加载与本地推理持锁串行，失败和取消可见。"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import pytest
from webui.services.job_service import TERMINAL, JobService, JobStore


@pytest.fixture
async def service(tmp_path):
    jobs = JobService(JobStore(str(tmp_path / "jobs.db")))
    jobs.models = AsyncMock()
    jobs.models._endpoint = "http://local.test"
    jobs.evaluations = AsyncMock()
    jobs.downloads = AsyncMock()
    yield jobs
    await jobs.close()


async def settle(service, job_id):
    async def wait():
        while service.store.get(job_id)["status"] not in TERMINAL:
            await asyncio.sleep(.01)
        return service.store.get(job_id)
    return await asyncio.wait_for(wait(), 5)


def rows():
    return [{"key": f"local:{name}", "id": name, "source": "local", "status": "not_loaded",
             "role": "generation", "valid": True, "model_path": f"/models/{name}"}
            for name in ("one", "two")]


def payload(name):
    return {"model": name, "messages": [{"role": "user", "content": "hi"}],
            "runtime_config": {"model_base_url": "http://local.test", "api_mode": "openeval",
                               "local_model_key": f"local:{name}"}}


async def test_all_scanned_models_are_listed_before_loading(service):
    service.models.get_runtime.return_value = {"ready": False}
    service.models.list_models.return_value = []
    service.models.get_model_dir.return_value = {"directory": "/models", "models": [
        {"name": name, "path": f"/models/{name}", "valid": True} for name in ("one", "two")
    ]}
    service.downloads.local.return_value = {"repos": []}
    service.evaluations._request.return_value = {}
    catalog = await service.instances()
    assert {row["id"] for row in catalog["instances"]} == {"one", "two"}
    assert all(row["status"] == "not_loaded" for row in catalog["instances"])


async def test_local_chat_switches_models_only_after_previous_chat_finishes(service):
    service.instances = AsyncMock(return_value={"instances": rows()})
    current = {"ready": False, "busy": False, "model": ""}
    events = []

    async def reload(params):
        events.append("load:" + params["model_name"])
        current.update(ready=True, model=params["model_name"])
        return {}

    async def chat(messages, config):
        name = config["model"]
        assert current["model"] == name
        events.append("start:" + name)
        await asyncio.sleep(.02)
        assert current["model"] == name
        events.append("end:" + name)
        return {"choices": [{"message": {"role": "assistant", "content": name}}]}

    service.models.get_runtime.side_effect = lambda: dict(current)
    service.models.reload_model.side_effect = reload
    service.models.chat_completion.side_effect = chat
    first = service.submit("chat", payload("one"))
    second = service.submit("chat", payload("two"))
    results = await asyncio.gather(settle(service, first["id"]), settle(service, second["id"]))
    assert [row["status"] for row in results] == ["completed", "completed"]
    assert events == ["load:one", "start:one", "end:one", "load:two", "start:two", "end:two"]


async def test_local_model_load_failure_is_reported_without_inference(service):
    service.instances = AsyncMock(return_value={"instances": rows()})
    service.models.get_runtime.side_effect = [
        {"ready": False, "busy": False},
        {"ready": False, "busy": False, "error": "weights unavailable"}
    ]
    service.models.reload_model.return_value = {}
    row = service.submit("chat", payload("one"))
    result = await settle(service, row["id"])
    assert result["status"] == "failed" and "weights unavailable" in result["error"]
    service.models.chat_completion.assert_not_awaited()


async def test_cancel_chat_stops_its_own_pending_model_load(service):
    service.instances = AsyncMock(return_value={"instances": rows()})
    current = {"ready": False, "busy": False}

    async def reload(params):
        current["busy"] = True
        return {}

    service.models.get_runtime.side_effect = lambda: dict(current)
    service.models.reload_model.side_effect = reload
    service.models.unload_model.return_value = {}
    row = service.submit("chat", payload("one"))
    for _ in range(100):
        if service.store.get(row["id"]).get("loading_local_model"):
            break
        await asyncio.sleep(.01)
    result = await service.cancel(row["id"])
    assert result["status"] == "cancelled"
    service.models.unload_model.assert_awaited_once()
    service.models.chat_completion.assert_not_awaited()


async def test_retry_failed_native_evaluation_reloads_selected_model(service):
    service.instances = AsyncMock(return_value={"instances": rows()})
    service.evaluations.get_task.return_value = {"task": {"status": "failed"}}
    service.models.get_runtime.side_effect = [
        {"ready": True, "busy": False, "model": "two"},
        {"ready": True, "busy": False, "model": "one"}
    ]
    service.models.reload_model.return_value = {}
    chat = payload("one")
    job = service.submit("evaluation", {"name": "retry", "model_id": "one", "dataset_id": "ds",
                                       "runtime_config": chat["runtime_config"]}, schedule=False)
    service.store.save(job, native_id="old", resume=True)
    assert await service._ensure_local_model(job["id"])
    service.models.reload_model.assert_awaited_once_with({
        "model_name": "one", "model_path": "/models/one", "engine": "auto"
    })


async def test_reconnected_running_native_evaluation_is_polled_without_resubmit(service):
    service.instances = AsyncMock(return_value={"instances": [
        {**row, "status": "ready"} for row in rows()
    ]})
    service.evaluations.get_task.return_value = {"task": {"status": "running"}}
    service.models.get_runtime.return_value = {"ready": True, "busy": False, "model": "one"}
    job = service.submit("evaluation", {
        "name": "resume", "model_id": "one", "dataset_id": "ds",
        "runtime_config": payload("one")["runtime_config"]
    }, schedule=False)
    service.store.save(job, native_id="active", resume=True, awaiting_run=True)
    assert await service._ensure_local_model(job["id"])
    current = service.store.get(job["id"])
    assert current["resume"] is False and current["awaiting_run"] is False
    service.models.reload_model.assert_not_awaited()
