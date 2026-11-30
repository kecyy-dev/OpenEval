from __future__ import annotations

import time

import pytest
from evaluator.datasets import Sample
from evaluator.metrics import METRICS, resolve
from evaluator.script_metrics import run_script, script_versions, validate_scripts

CODE = "def score(prediction, reference, sample):\n    return float(prediction == reference)\n"


def test_script_metric_is_per_task_and_never_overwrites_registry():
    first = resolve(["custom_score"], {"custom_score": CODE})[0]
    other = resolve(["custom_score"], {"custom_score": "def score(a,b,c):\n    return 0.25"})[0]
    sample = Sample(idx=0, question="q", reference="4")
    assert first.fn("4", "4", sample) == 1
    assert other.fn("4", "4", sample) == 0.25
    assert "custom_score" not in METRICS
    assert script_versions({"custom_score": CODE}) != script_versions({"custom_score": CODE + "\n"})


@pytest.mark.parametrize(
    "code", ["def other(a,b,c): return 1", "def score(a): return 1", "bad syntax\n:"]
)
def test_bad_script_rejected_without_execution(code):
    with pytest.raises(ValueError):
        validate_scripts({"custom_score": code})
    with pytest.raises(ValueError):
        validate_scripts({"exact_match": CODE})


@pytest.mark.parametrize("expression", ["float('nan')", "float('inf')", "-1", "2", "True", "'1'"])
def test_script_cannot_produce_invalid_scores(expression):
    with pytest.raises(ValueError):
        run_script(f"def score(a,b,c): return {expression}", "", "", {})


def test_script_timeout_and_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-worker")
    code = ("import os\ndef score(a,b,c):\n    print('debug output')\n"
            "    return float('OPENAI_API_KEY' not in os.environ)")
    assert run_script(code, "", "", {}) == 1
    with pytest.raises(ValueError, match="3 秒"):
        run_script("def score(a,b,c):\n    while True: pass", "", "", {})


def finish(client, task_id):
    for _ in range(150):
        value = client.get(f"/tasks/{task_id}").json()
        if value["task"]["status"] in {"completed", "failed"}:
            return value
        time.sleep(0.03)
    raise AssertionError("task did not settle")


def test_validate_run_rebuild_custom_task_with_frozen_script(client):
    payload = {
        "name": "custom",
        "dataset_id": "ds",
        "model_id": "Qwen3-4B",
        "metrics": ["custom_score"],
        "scoring_protocol": "openeval-v1",
        "score_aggregation": {"method": "weighted", "weights": {"custom_score": 1}},
        "runtime_config": {"task_kind": "qa", "metric_scripts": {"custom_score": CODE}},
    }
    response = client.post("/tasks/validate", json=payload)
    assert response.status_code == 200, response.text
    assert response.json()["sample_count"] == 3
    assert client.get("/tasks").json()["total"] == 0
    created = client.post("/tasks", json=payload)
    assert created.status_code == 201, created.text
    task_id = created.json()["id"]
    client.post(f"/tasks/{task_id}/run")
    result = finish(client, task_id)
    assert result["task"]["status"] == "completed", result
    assert result["report"]["per_metric"]["custom_score"]["mean"] == 1
    assert result["report"]["runtime_config"]["metric_scripts"]["custom_score"] == CODE
    rebuilt = client.post(f"/tasks/{task_id}/report")
    assert rebuilt.status_code == 200, rebuilt.text


def test_invalid_choice_and_bad_script_fail_preflight(client):
    payload = {
        "name": "choice",
        "dataset_id": "ds",
        "model_id": "Qwen3-4B",
        "metrics": ["choice_match"],
        "scoring_protocol": "openeval-v1",
        "runtime_config": {"task_kind": "choice"},
    }
    assert client.post("/tasks/validate", json=payload).status_code == 422
    assert (
        client.post(
            "/metric-scripts/validate",
            json={
                "scripts": {"my_metric": "def wrong(): return 1"},
            },
        ).status_code
        == 422
    )
