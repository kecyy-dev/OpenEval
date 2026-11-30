from __future__ import annotations

import sys
import time
from types import ModuleType

import pytest
from evaluator import plugins
from evaluator.metrics import METRICS
from evaluator.normalize import PROFILES


@pytest.fixture(autouse=True)
def isolated_plugins():
    mappings = (METRICS, PROFILES, plugins.TASK_PLUGINS, plugins.PLUGIN_VERSIONS, plugins._OWNERS)
    snapshots = [dict(mapping) for mapping in mappings]
    yield
    for mapping, snapshot in zip(mappings, snapshots):
        mapping.clear()
        mapping.update(snapshot)


def finish(client, task_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        body = client.get(f"/tasks/{task_id}").json()
        if body["task"]["status"] in {"completed", "failed", "cancelled"}:
            return body
        time.sleep(0.01)
    pytest.fail("task timed out")


def test_plugin_hooks_metrics_corpus_and_version_snapshot(client, fake_llm):
    plugins.load_plugins(["evaluator.example_plugin"])
    fake_llm.outputs = ["答案：2", "答案：北京", "答案：append"]
    types = client.get("/task-types").json()["task_types"]
    assert next(row for row in types if row["id"] == "demo_qa")["plugin"]
    result = client.post(
        "/tasks",
        json={
            "name": "plugin",
            "dataset_id": "ds",
            "model_id": "Qwen3-4B",
            "task_profile": "demo_qa",
            "scoring_protocol": "openeval-v1",
        },
    )
    assert result.status_code == 201, result.text
    task = result.json()
    assert task["runtime_config"]["plugins"]["evaluator.example_plugin"] == "1.0.0"
    assert client.post(f"/tasks/{task['id']}/run").is_success
    body = finish(client, task["id"])
    assert body["task"]["status"] == "completed", body
    report = body["report"]
    assert report["per_metric"]["demo_answer_length"]["mean"] == 1.0
    assert report["per_corpus_metric"]["demo_corpus_accuracy"]["value"] == 1.0
    assert "只返回答案" in fake_llm.calls[0]["messages"][-1]["content"]


def test_plugin_version_mismatch_fails_before_inference(client, fake_llm):
    plugins.load_plugins(["evaluator.example_plugin"])
    result = client.post(
        "/tasks",
        json={
            "name": "version",
            "dataset_id": "ds",
            "model_id": "Qwen3-4B",
            "task_profile": "demo_qa",
        },
    )
    task = result.json()
    plugins.PLUGIN_VERSIONS["evaluator.example_plugin"] = "2.0.0"
    client.post(f"/tasks/{task['id']}/run")
    body = finish(client, task["id"])
    assert body["task"]["status"] == "failed"
    assert "版本" in body["task"]["error"]
    assert not fake_llm.calls
    rebuilt = client.post(f"/tasks/{task['id']}/report")
    assert rebuilt.status_code == 422
    assert "版本" in rebuilt.json()["detail"]


def test_registration_failure_rolls_back(monkeypatch):
    module = ModuleType("broken_plugin")
    module.PLUGIN_VERSION = "1"

    def register(registry):
        registry.metric(plugins.Metric("added", "temporary", lambda *args: 1.0))
        raise ValueError("broken")

    module.register = register
    monkeypatch.setitem(sys.modules, "broken_plugin", module)
    with pytest.raises(ValueError, match="broken"):
        plugins.load_plugins(["broken_plugin"])
    assert "added" not in METRICS
    assert "broken_plugin" not in plugins.PLUGIN_VERSIONS


def test_plugin_explicit_sample_selection_is_preserved(client):
    plugins.load_plugins(["evaluator.example_plugin"])
    response = client.post(
        "/tasks",
        json={
            "name": "selected",
            "dataset_id": "ds",
            "model_id": "Qwen3-4B",
            "task_profile": "demo_qa",
            "metrics": ["contains"],
        },
    )
    assert response.is_success, response.text
    assert response.json()["metrics"] == ["contains"]


@pytest.mark.parametrize(
    "runtime",
    [
        {"model_base_url": "file:///model"},
        {"model_base_url": "http://u:secret@localhost/v1"},
        {"model_base_url": "http://localhost", "api_mode": "unknown"},
        {"api_key": "secret"},
    ],
)
def test_invalid_runtime_rejected_before_creation(client, runtime):
    result = client.post(
        "/tasks",
        json={
            "name": "invalid",
            "dataset_id": "ds",
            "model_id": "Qwen3-4B",
            "runtime_config": runtime,
        },
    )
    assert result.status_code == 422, result.text
    assert client.get("/tasks").json()["tasks"] == []
