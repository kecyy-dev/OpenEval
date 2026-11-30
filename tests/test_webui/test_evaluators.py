def test_evaluator_status(client, eval_mock):
    eval_mock.get_status.return_value = {"status": "ok"}
    resp = client.get("/api/evaluators/status")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_evaluator_info(client, eval_mock):
    eval_mock.get_info.return_value = {"service": "evaluator", "version": "0.1.0"}
    resp = client.get("/api/evaluators/info")
    assert resp.status_code == 200
    assert resp.json()["service"] == "evaluator"


def test_evaluator_logs_default(client, eval_mock):
    eval_mock.get_logs.return_value = "line1\nline2"
    resp = client.get("/api/evaluators/logs")
    assert resp.status_code == 200
    assert resp.json() == "line1\nline2"
    eval_mock.get_logs.assert_called_once_with(100, "")


def test_evaluator_logs_with_params(client, eval_mock):
    eval_mock.get_logs.return_value = "error line"
    resp = client.get("/api/evaluators/logs?tail=50&level=ERROR")
    assert resp.status_code == 200
    assert resp.json() == "error line"
    eval_mock.get_logs.assert_called_once_with(50, "ERROR")


def test_evaluator_logs_empty(client, eval_mock):
    eval_mock.get_logs.return_value = ""
    resp = client.get("/api/evaluators/logs?tail=0")
    # tail 必须 >= 1，与 models / evaluators / evaluator 三个 router 的校验一致
    assert resp.status_code == 422
    eval_mock.get_logs.assert_not_called()


def test_evaluator_logs_tail_upper_bound(client, eval_mock):
    assert client.get("/api/evaluators/logs?tail=99999").status_code == 422
    eval_mock.get_logs.assert_not_called()


def test_evaluator_datasets(client, eval_tasks_mock):
    eval_tasks_mock.datasets.return_value = {"datasets": [{"id": "ds", "sample_count": 3}]}
    resp = client.get("/api/evaluators/datasets")
    assert resp.status_code == 200
    assert resp.json()["datasets"][0]["id"] == "ds"


def test_evaluator_metrics(client, eval_tasks_mock):
    eval_tasks_mock.metrics.return_value = {
        "metrics": [{"name": "exact_match", "description": "完全相等"}],
        "aggregation_methods": ["mean"],
    }
    resp = client.get("/api/evaluators/metrics")
    assert resp.status_code == 200
    assert resp.json()["metrics"][0]["name"] == "exact_match"


def test_evaluator_prompt_templates(client, eval_tasks_mock):
    eval_tasks_mock.prompt_templates.return_value = {
        "templates": [{"id": "plain", "template": "{question}"}],
        "allowed_fields": ["question"],
    }
    resp = client.get("/api/evaluators/prompt-templates")
    assert resp.status_code == 200
    assert resp.json()["templates"][0]["id"] == "plain"
