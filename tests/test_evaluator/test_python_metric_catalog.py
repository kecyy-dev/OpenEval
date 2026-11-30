"""默认 Python 源码与原评分函数、嵌入和语料级计算保持等价。"""
from __future__ import annotations

import json
import time

import pytest
from evaluator.datasets import Sample
from evaluator.mapfin_protocol import strict_mcc
from evaluator.metric_script_catalog import original_definitions, script_catalog
from evaluator.metrics import METRICS, resolve
from evaluator.script_metrics import run_script, script_metadata, validate_definitions


@pytest.mark.parametrize("name", list(METRICS))
def test_every_registered_metric_has_executable_python_source(name):
    item = script_catalog()[name]
    code = item["code"]
    validate_definitions({name: {"code": code}})
    metadata = script_metadata(code)
    assert metadata["scope"] == item["scope"]
    assert "from evaluator" not in code
    sample = Sample(0, "question", "A", {"choices": ["A", "B"], "gold": 0})
    if name == "cosine_sim":
        assert run_script(code, "p", "r", {"embedding_vectors": [[1, 0], [-1, 0]]}) == -1
    elif metadata["scope"] == "corpus":
        pairs = [("a", "a"), ("b", "a"), ("missing", "b"), ("outside", "b")]
        assert run_script(code, [p for p, _ in pairs], [r for _, r in pairs], {}) == pytest.approx(
            METRICS[name].fn(pairs)
        )
        if name == "mcc":
            assert run_script(code, [p for p, _ in pairs], [r for _, r in pairs], {
                "scoring_protocol": "mapfinben-v1"
            }) == pytest.approx(strict_mcc(pairs))
    else:
        assert run_script(code, "No A answer", "A", sample) == METRICS[name].fn(
            "No A answer", "A", sample
        )


def test_modified_default_source_is_not_marked_original():
    code = script_catalog()["mcc"]["code"]
    assert original_definitions({"mcc": {"code": code}})
    assert not original_definitions({"mcc": {"code": code + "\n# custom\n"}})
    assert resolve(["mcc"], definitions={"mcc": {"code": code}})[0].is_corpus


def test_original_qa_runs_with_python_definitions_and_rebuilds_report(client):
    from evaluator.mapfin_protocol import protocol_metrics

    definitions = {name: {"code": script_catalog()[name]["code"]}
                   for name in protocol_metrics("mapfin_QA")}
    payload = {"name": "python qa", "model_id": "Qwen3-4B", "dataset_id": "ds",
               "task_profile": "mapfin_QA", "scoring_protocol": "mapfinben-v1",
               "metrics": list(definitions), "runtime_config": {"metric_definitions": definitions}}
    created = client.post("/tasks", json=payload)
    assert created.status_code == 201, created.text
    task_id = created.json()["id"]
    client.post(f"/tasks/{task_id}/run")
    for _ in range(150):
        result = client.get(f"/tasks/{task_id}").json()
        if result["task"]["status"] in {"completed", "failed"}:
            break
        time.sleep(.02)
    assert result["task"]["status"] == "completed", result
    assert result["report"]["task_score"]["score"] == 1
    assert client.post(f"/tasks/{task_id}/report").status_code == 200


def test_python_mcc_uses_labels_as_a_corpus_not_per_sample(client):
    response = client.post("/metric-scripts/test", json={
        "name": "mcc", "code": script_catalog()["mcc"]["code"],
        "prediction": ["b", "a"], "reference": ["a", "b"], "sample": {}
    })
    assert response.status_code == 200, response.text
    assert response.json()["score"] == -1
    assert json.loads(json.dumps(script_catalog()["mcc"]))["scope"] == "corpus"
