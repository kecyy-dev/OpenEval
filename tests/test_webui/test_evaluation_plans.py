from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from webui.services.job_service import JobService, JobStore


@pytest.fixture
def service(tmp_path):
    jobs = JobService(JobStore(str(tmp_path / "jobs.db")))
    jobs.instances = AsyncMock(
        return_value={
            "instances": [
                {
                    "key": key,
                    "id": key,
                    "role": "generation",
                    "source": "external",
                    "endpoint": f"http://{key}.test/v1",
                    "api_mode": "openai",
                }
                for key in ("m1", "m2")
            ]
        }
    )
    jobs.schedule = Mock()
    jobs.evaluations = AsyncMock()
    jobs.evaluations._request.return_value = {"valid": True, "sample_count": 3}
    yield jobs
    jobs.store.close()


async def definitions(service):
    plans = service.plans
    metric = await plans.save("metrics", {"name": "my_score", "code": "def score(a,b,c): return 1"})
    cls = await plans.save("classes", {"name": "问答类", "kind": "qa", "metrics": [metric["id"]]})
    rows = [
        await plans.save("definitions", {"name": name, "class_id": cls["id"], "dataset_id": "ds"})
        for name in ("任务一", "任务二")
    ]
    suite = await plans.save(
        "suites",
        {
            "name": "综合",
            "aggregation": "weighted",
            "members": [
                {"definition_id": row["id"], "weight": weight}
                for row, weight in zip(rows, (1, 3), strict=True)
            ],
        },
    )
    return metric, cls, rows, suite


async def test_inheritance_and_model_task_matrix_deduplicates_suite_overlap(service):
    metric, cls, rows, suite = await definitions(service)
    request = {
        "request_id": "r1",
        "model_keys": ["m1", "m2"],
        "targets": [
            f"definitions:{rows[0]['id']}",
            f"suites:{suite['id']}",
        ],
    }
    prepared = await service.plans.prepare(request)
    assert prepared["count"] == 4
    assert not service.store.all()
    batch = await service.plans.launch(request)
    assert len(batch["jobs"]) == 4 and service.schedule.call_count == 4
    for job in service.store.all():
        runtime = job["payload"]["runtime_config"]
        assert runtime["metric_definitions"][metric["id"]]["code"] == metric["code"]
        assert runtime["definition_snapshot"]["task_class"]["id"] == cls["id"]
        assert runtime["batch_id"] == batch["id"]
    assert (await service.plans.launch(request))["id"] == batch["id"]
    assert len(service.store.all()) == 4
    await service.plans.save(
        "metrics",
        {"id": metric["id"], "name": metric["name"], "code": "def score(a,b,c): return 0"},
    )
    assert all(
        job["payload"]["runtime_config"]["metric_definitions"][metric["id"]]["code"]
        == metric["code"]
        for job in service.store.all()
    )


async def test_launch_accepts_evaluator_validated_configuration(service):
    """原生预检补全 backend 等字段后，正式提交仍应保留冻结配置。"""
    _, _, rows, _ = await definitions(service)

    async def validate(method, path, *, payload):
        assert (method, path) == ("POST", "/tasks/validate")
        return {"valid": True, "sample_count": 1, "configuration": {
            **payload, "backend": "auto",
        }}

    service.evaluations._request.side_effect = validate
    request = {"request_id": "validated-config", "model_keys": ["m1"],
               "targets": [f"definitions:{rows[0]['id']}"]}
    prepared = await service.plans.prepare(request)
    assert prepared["specs"][0]["payload"]["backend"] == "auto"
    batch = await service.plans.launch(request)
    assert len(batch["jobs"]) == 1
    job = service.store.get(batch["jobs"][0]["id"])
    assert job["payload"]["backend"] == "auto"
    service.schedule.assert_called_once_with(job["id"])


async def test_batch_is_atomic_when_later_job_validation_fails(service, monkeypatch):
    _, _, _, suite = await definitions(service)
    original = service.submit
    calls = 0

    def faulty(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("bad second job")
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "submit", faulty)
    with pytest.raises(ValueError):
        await service.plans.launch(
            {"request_id": "atomic", "model_keys": ["m1"], "targets": [f"suites:{suite['id']}"]}
        )
    assert service.store.all() == []
    assert service.plans.batches() == []
    assert not service.schedule.called


async def test_composite_has_no_partial_score_and_uses_weights(service):
    _, _, _, suite = await definitions(service)
    batch = await service.plans.launch(
        {"request_id": "scores", "model_keys": ["m1"], "targets": [f"suites:{suite['id']}"]}
    )
    assert service.plans.batch(batch["id"])["summaries"][0]["score"] is None
    for item, score in zip(batch["jobs"], (0.2, 0.8), strict=True):
        job = service.store.get(item["id"])
        service.store.save(
            job,
            status="completed",
            artifact={
                "type": "report",
                "metrics": {
                    "n_total": 3,
                    "n_scored": 3,
                    "n_failed": 0,
                    "n_skipped": 0,
                    "final": {"score": score},
                },
            },
        )
    result = service.plans.batch(batch["id"])["summaries"][0]
    assert result["score"] == pytest.approx(0.65)
    job = service.store.get(batch["jobs"][0]["id"])
    service.store.save(
        job, artifact={"metrics": {"n_total": 3, "n_scored": 2, "final": {"score": 1}}}
    )
    assert service.plans.batch(batch["id"])["summaries"][0]["score"] is None


async def test_no_inline_metric_scripts_in_definitions_and_failed_preflight_submits_nothing(
    service,
):
    _, cls, rows, suite = await definitions(service)
    with pytest.raises(ValueError, match="不支持"):
        await service.plans.save(
            "definitions",
            {
                "name": "bad",
                "class_id": cls["id"],
                "dataset_id": "ds",
                "code": "def score(a,b,c): return 1",
            },
        )
    service.evaluations._request.return_value = {"error": "missing dataset"}
    with pytest.raises(ValueError, match="missing dataset"):
        await service.plans.launch(
            {"request_id": "bad", "model_keys": ["m1"], "targets": [f"suites:{suite['id']}"]}
        )
    assert not service.store.all()


async def test_bad_weights_models_and_reused_request_id_are_rejected(service):
    _, _, rows, suite = await definitions(service)
    with pytest.raises(ValueError):
        await service.plans.save(
            "suites",
            {
                "name": "bad",
                "members": [
                    {"definition_id": rows[0]["id"], "weight": float("nan")},
                ],
            },
        )
    with pytest.raises(ValueError, match="模型"):
        await service.plans.launch(
            {
                "request_id": "missing",
                "model_keys": ["absent"],
                "targets": [f"suites:{suite['id']}"],
            }
        )

    await service.plans.launch(
        {"request_id": "same", "model_keys": ["m1"], "targets": [f"suites:{suite['id']}"]}
    )
    with pytest.raises(ValueError, match="不同批次"):
        await service.plans.launch(
            {"request_id": "same", "model_keys": ["m2"], "targets": [f"suites:{suite['id']}"]}
        )


async def test_executor_full_waits_without_recreating_downstream_task(service):
    service.evaluations.create_task.return_value = {"id": "native"}
    service.evaluations.run_task.side_effect = [
        {"error": "queue full", "retryable": True},
        {"queued": True},
    ]
    row = service.submit(
        "evaluation", {"name": "test", "model_id": "m1", "dataset_id": "ds"}, schedule=False
    )
    service.store.save(row, native_id="native", awaiting_run=True)
    assert await service._start_evaluation(row["id"])
    saved = service.store.get(row["id"])
    assert not saved["awaiting_run"] and saved["status"] == "running"
    assert service.evaluations.run_task.await_count == 2
    assert not service.evaluations.create_task.called


async def test_executor_wait_can_be_cancelled_and_restored(service):
    row = service.submit(
        "evaluation", {"name": "test", "model_id": "m1", "dataset_id": "ds"}, schedule=False
    )
    service.store.save(row, native_id="native", awaiting_run=True, status="waiting")
    service.evaluations.run_task.return_value = {"queued": True}
    await service._start_evaluation(row["id"])
    assert not service.store.get(row["id"])["awaiting_run"]
    service.store.save(row, cancel_requested=True, awaiting_run=True)
    service.evaluations.run_task.reset_mock()
    assert await service._start_evaluation(row["id"])
    assert not service.evaluations.run_task.called


@pytest.mark.parametrize(
    "status,message,retryable",
    [
        (409, "任务队列已满，请稍后重试", True),
        (409, "当前状态 completed 不可运行", False),
        (429, "full", True),
    ],
)
async def test_task_service_preserves_queue_backpressure_signal(
    monkeypatch, status, message, retryable
):
    from webui.services.task_service import TaskService

    original = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status, json={"detail": message})
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=transport, **kw))
    result = await TaskService().run_task("native")
    assert bool(result.get("retryable")) is retryable


async def test_default_mapfin_catalog_is_complete_and_unbound_tasks_cannot_run(service):
    plans = service.plans
    assert {row["name"] for row in plans.rows("classes")} == {"选择", "问答", "总结"}
    assert {row["preset_profile"] for row in plans.rows("definitions")} == {
        f"mapfin_{task}" for task in ("AS", "QA", "SA", "TC", "TS")
    }
    suite = plans.get("suites", "mapfinben")
    assert len(suite["members"]) == 5 and suite["aggregation"] == "mean"
    with pytest.raises(ValueError, match="尚未关联数据集"):
        await plans.prepare({"model_keys": ["m1"], "targets": ["suites:mapfinben"]})
    assert not service.store.all()


@pytest.mark.parametrize("task", ["AS", "QA", "SA", "TC", "TS"])
async def test_mapfin_defaults_keep_profile_after_dataset_binding_and_reseed(service, task):
    plans = service.plans
    definition = plans.get("definitions", f"mapfin-{task.lower()}")
    saved = await plans.save("definitions", {
        "id": definition["id"], "name": definition["name"],
        "class_id": definition["class_id"], "dataset_id": "actual-data",
    })
    assert saved["preset_profile"] == f"mapfin_{task}"
    plans.seed_defaults()
    assert plans.get("definitions", saved["id"])["dataset_id"] == "actual-data"
    # Actual payload sent to evaluator must use each task's profile, including SA/TC.
    embedding = {"key": "embed", "id": "embedding", "role": "embedding", "endpoint": "http://embedding.test"}
    service.instances.return_value["instances"].append(embedding)
    prepared = await plans.prepare({
        "model_keys": ["m1"], "targets": [f"definitions:{saved['id']}"],
        "embedding_key": "embed",
    })
    payload = prepared["specs"][0]["payload"]
    assert payload["task_profile"] == f"mapfin_{task}"
    assert payload["scoring_protocol"] == "mapfinben-v1"
    assert "task_kind" not in payload["runtime_config"]


async def test_editing_default_class_is_preserved_on_restart(service):
    plans = service.plans
    row = plans.get("classes", "default-qa")
    fields = {key: row[key] for key in (
        "id", "name", "kind", "metrics", "scoring_protocol", "score_aggregation", "max_tokens"
    )}
    saved = await plans.save("classes", {**fields, "prompt_template": "请回答：{question}"})
    plans.seed_defaults()
    assert plans.get("classes", row["id"]) == saved
    assert len(plans.rows("classes")) == 3


async def test_seeded_metrics_are_editable_and_never_overwritten(service):
    plans = service.plans
    from evaluator.metric_script_catalog import script_catalog

    info = [script_catalog()["mapfin_acc"]]
    plans.seed_metrics(info)
    original = plans.get("metrics", "mapfin_acc")
    assert "builtin" not in original
    saved = await plans.save("metrics", {
        "id": "mapfin_acc", "name": "mapfin_acc", "implementation": "python",
        "code": "def score(a,b,c): return 0.5", "description": "Edited"
    })
    plans.seed_metrics(info)
    assert plans.get("metrics", "mapfin_acc") == saved
    assert saved["version"] == 2
    cls = plans.get("classes", "default-qa")
    config = plans.class_config(cls)
    assert config["runtime_config"]["metric_definitions"]["mapfin_acc"]["code"] == saved["code"]
    assert config["scoring_protocol"] == "openeval-v1"
    assert cls["scoring_protocol"] == "mapfinben-v1"


async def test_python_entry_keeps_scope_and_prepared_metric_versions(service):
    from evaluator.metric_script_catalog import script_catalog
    from evaluator.script_metrics import script_metadata

    async def validate(method, path, *, payload):
        definitions = payload.get("definitions", {})
        return {"valid": True, "sample_count": 3, "metadata": {
            name: script_metadata(item["code"]) for name, item in definitions.items()
        }}
    service.evaluations._request.side_effect = validate
    row = await service.plans.save("metrics", {
        "name": "my_f1", "code": script_catalog()["weighted_f1"]["code"]
    })
    assert row["scope"] == "corpus" and row["implementation"] == "python"
    semantic = await service.plans.save("metrics", {
        "name": "my_semantic", "code": script_catalog()["cosine_sim"]["code"]
    })
    cls = await service.plans.save("classes", {
        "name": "semantic", "metrics": [semantic["id"]]
    })
    definition = await service.plans.save("definitions", {
        "name": "semantic", "class_id": cls["id"], "dataset_id": "ds"
    })
    with pytest.raises(ValueError, match="嵌入模型"):
        await service.plans.prepare({
            "model_keys": ["m1"], "targets": [f"definitions:{definition['id']}"]
        })


async def test_changing_default_class_metric_selection_uses_exact_selection(service):
    cls = service.plans.get("classes", "default-choice")
    cls["metrics"] = ["choice_match"]
    config = service.plans.class_config(cls)
    assert config["scoring_protocol"] == "openeval-v1"
    assert config["metrics"] == ["choice_match"]
    assert config["runtime_config"]["task_kind"] == "choice"
    definition = service.plans.get("definitions", "mapfin-sa")
    configured = service.plans.definition_config(definition, cls)
    assert configured["runtime_config"]["task_kind"] == "choice"


async def test_function_records_migrate_without_losing_custom_code_or_mapfin_protocol(service):
    import json

    from evaluator.metric_script_catalog import script_catalog

    plans = service.plans
    legacy = {"id": "mapfin_acc", "name": "mapfin_acc", "version": 4,
              "implementation": "function", "function": "mapfin_acc", "description": "My text"}
    plans.db.execute("INSERT INTO evaluation_catalog VALUES (?,?,?,?)", (
        "metrics", legacy["id"], legacy["name"], json.dumps(legacy)
    ))
    plans.seed_metrics(list(script_catalog().values()))
    migrated = plans.get("metrics", "mapfin_acc")
    assert migrated["implementation"] == "python" and migrated["code"]
    assert migrated["version"] == 5 and migrated["description"] == "My text"
    config = plans.class_config(plans.get("classes", "default-qa"))
    assert config["scoring_protocol"] == "mapfinben-v1"
    assert len(config["runtime_config"]["metric_definitions"]) == 4
    plans.seed_metrics(list(script_catalog().values()))
    assert plans.get("metrics", "mapfin_acc") == migrated
