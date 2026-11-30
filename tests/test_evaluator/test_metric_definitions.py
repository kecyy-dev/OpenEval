"""目录指标的同名编辑、语料级函数与嵌入计算均按冻结实现运行。"""
from __future__ import annotations

import json
import time

import pytest
from evaluator.datasets import Sample
from evaluator.metrics import METRICS, ScoreAggregation, resolve, summarize
from evaluator.script_metrics import validate_definitions


def settle(client, task_id):
    for _ in range(150):
        result = client.get(f"/tasks/{task_id}").json()
        if result["task"]["status"] in {"completed", "failed"}:
            return result
        time.sleep(0.03)
    raise AssertionError("任务未完成")


def test_editing_named_metric_does_not_mutate_other_tasks():
    sample = Sample(idx=0, question="q", reference="answer")
    edited = resolve(["exact_match"], definitions={
        "exact_match": {"code": "def score(a,b,c): return 0.25"}
    })[0]
    assert edited.fn("wrong", "answer", sample) == 0.25
    assert METRICS["exact_match"].fn("wrong", "answer", sample) == 0
    assert resolve(["exact_match"])[0].fn("answer", "answer", sample) == 1


def test_function_binding_preserves_corpus_scope_and_report():
    definitions = {"renamed_f1": {"function": "weighted_f1"}}
    assert resolve(["renamed_f1"], definitions=definitions)[0].is_corpus
    rows = [{"status": "done", "score": 1, "scores": json.dumps({"exact_match": 1}),
             "extracted": json.dumps({"label": "a", "matched": True, "gold": "a"})}]
    report = summarize(rows, ["exact_match", "renamed_f1"], ScoreAggregation(),
                       definitions=definitions)
    assert report["per_corpus_metric"]["renamed_f1"] == {"value": 1, "n": 1}


@pytest.mark.parametrize("definition", [
    {"function": "unknown"}, {"function": "exact_match", "code": "bad"},
    {"code": "def wrong(a,b,c): return 1"},
])
def test_invalid_implementations_rejected(definition):
    with pytest.raises(ValueError):
        validate_definitions({"exact_match": definition})


def test_edited_metric_runs_and_rebuilds_report_with_frozen_code(client):
    code = "def score(a,b,c): return 0.25"
    payload = {"name": "edited", "dataset_id": "ds", "model_id": "Qwen3-4B",
               "metrics": ["exact_match"], "scoring_protocol": "openeval-v1",
               "runtime_config": {"task_kind": "qa", "metric_definitions": {
                   "exact_match": {"code": code}}}}
    assert client.post("/tasks/validate", json=payload).status_code == 200
    response = client.post("/tasks", json=payload)
    assert response.status_code == 201, response.text
    task_id = response.json()["id"]
    client.post(f"/tasks/{task_id}/run")
    result = settle(client, task_id)
    assert result["task"]["status"] == "completed", result
    assert result["report"]["per_metric"]["exact_match"]["mean"] == 0.25
    assert result["report"]["runtime_config"]["metric_definitions"]["exact_match"]["code"] == code
    assert client.post(f"/tasks/{task_id}/report").status_code == 200
    test = client.post("/metric-scripts/test", json={"name": "exact_match", "code": code})
    assert test.json()["score"] == 0.25


def test_renamed_embedding_function_uses_embedding_client(client, app):
    class Embeddings:
        def validate(self):
            pass

        async def similarity(self, reference, prediction):
            return 0.75

    app.state.runner._embeddings = app.state.runner._default_embeddings = Embeddings()
    payload = {"name": "embedding alias", "dataset_id": "ds", "model_id": "Qwen3-4B",
               "metrics": ["semantic_score"], "scoring_protocol": "openeval-v1",
               "runtime_config": {"task_kind": "qa", "metric_definitions": {
                   "semantic_score": {"function": "cosine_sim"}}}}
    response = client.post("/tasks", json=payload)
    assert response.status_code == 201, response.text
    task_id = response.json()["id"]
    client.post(f"/tasks/{task_id}/run")
    result = settle(client, task_id)
    assert result["task"]["status"] == "completed", result
    assert result["report"]["per_metric"]["semantic_score"]["mean"] == 0.75


def test_corpus_catalog_entry_can_be_saved_but_class_needs_sample_metric(client):
    payload = {"metrics": ["renamed_f1"], "definitions": {
        "renamed_f1": {"function": "weighted_f1"}}}
    assert client.post("/metric-scripts/validate", json=payload).status_code == 422
    assert client.post("/metric-scripts/validate", json={
        **payload, "catalog_entry": True
    }).status_code == 200
