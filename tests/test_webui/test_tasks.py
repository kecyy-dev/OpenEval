"""``/api/tasks`` BFF 路由测试。

``service`` 已在 conftest 里替换为 AsyncMock，这里只验证路由层：参数透传、
状态码与响应体形状。真正的代理行为由 ``test_task_service.py`` 覆盖。
"""

from __future__ import annotations


def envelope(**overrides):
    payload = {"tasks": [], "summary": {}, "total": 0, "active": []}
    payload.update(overrides)
    return payload


def test_list_tasks(client, task_mock):
    task_mock.list_tasks.return_value = envelope(tasks=[{"id": "1", "name": "t1"}], total=1)
    resp = client.get("/api/tasks")
    assert resp.status_code == 200
    assert resp.json()["tasks"] == [{"id": "1", "name": "t1"}]
    assert resp.json()["total"] == 1


def test_list_tasks_passes_filters(client, task_mock):
    task_mock.list_tasks.return_value = envelope()
    resp = client.get("/api/tasks?status=running&limit=10&offset=5")
    assert resp.status_code == 200
    task_mock.list_tasks.assert_called_once_with(status="running", limit=10, offset=5)


def test_list_tasks_rejects_bad_pagination(client, task_mock):
    assert client.get("/api/tasks?limit=0").status_code == 422
    assert client.get("/api/tasks?offset=-1").status_code == 422
    task_mock.list_tasks.assert_not_called()


def test_list_tasks_forwards_error(client, task_mock):
    """evaluator 不可达时 BFF 保持 200 + error，前端读error 字段。"""
    task_mock.list_tasks.return_value = envelope(error="连不上")
    resp = client.get("/api/tasks")
    assert resp.status_code == 200
    assert resp.json()["error"] == "连不上"
    assert resp.json()["tasks"] == []


def test_get_task_found(client, task_mock):
    task_mock.get_task.return_value = {"task": {"id": "1"}, "report": None}
    resp = client.get("/api/tasks/1")
    assert resp.status_code == 200
    assert resp.json()["task"]["id"] == "1"
    task_mock.get_task.assert_called_once_with("1")


def test_get_task_not_found_is_passed_through(client, task_mock):
    """evaluator 的 404 被 service 转成 ``{"error": ...}``，BFF 原样返回 200。"""
    task_mock.get_task.return_value = {"error": "任务不存在：nope"}
    resp = client.get("/api/tasks/nope")
    assert resp.status_code == 200
    assert resp.json()["error"] == "任务不存在：nope"


def test_create_task(client, task_mock):
    task_mock.create_task.return_value = {"id": "abc", "name": "created", "status": "pending"}
    resp = client.post("/api/tasks", json={"name": "test", "model_id": "m1"})
    assert resp.status_code == 200
    assert resp.json()["id"] == "abc"


def test_create_task_forwards_payload(client, task_mock):
    task_mock.create_task.return_value = {"id": "abc"}
    payload = {
        "name": "t",
        "model_id": "m",
        "dataset_id": "ds",
        "metrics": ["exact_match"],
    }
    client.post("/api/tasks", json=payload)
    task_mock.create_task.assert_called_once_with(payload)


def test_create_task_validation_error_is_passed_through(client, task_mock):
    task_mock.create_task.return_value = {"error": "未知指标 'bleu'"}
    resp = client.post("/api/tasks", json={"name": "t", "model_id": "m", "dataset_id": "ds"})
    assert resp.status_code == 200
    assert "bleu" in resp.json()["error"]


def test_run_task(client, task_mock):
    task_mock.run_task.return_value = {"task_id": "1", "queued": True}
    resp = client.post("/api/tasks/1/run")
    assert resp.status_code == 200
    assert resp.json() == {"task_id": "1", "queued": True}
    task_mock.run_task.assert_called_once_with("1")


def test_run_conflict_is_passed_through(client, task_mock):
    task_mock.run_task.return_value = {"error": "当前状态 completed 不可运行"}
    resp = client.post("/api/tasks/1/run")
    assert resp.status_code == 200
    assert "不可运行" in resp.json()["error"]


def test_cancel_task(client, task_mock):
    task_mock.cancel_task.return_value = {"task_id": "1", "cancelled": True}
    resp = client.post("/api/tasks/1/cancel")
    assert resp.status_code == 200
    assert resp.json()["cancelled"] is True
    task_mock.cancel_task.assert_called_once_with("1")


def test_cancel_when_nothing_to_cancel(client, task_mock):
    task_mock.cancel_task.return_value = {"task_id": "1", "cancelled": False}
    resp = client.post("/api/tasks/1/cancel")
    assert resp.json()["cancelled"] is False


def test_delete_task(client, task_mock):
    task_mock.delete_task.return_value = {"deleted": "1"}
    resp = client.delete("/api/tasks/1")
    assert resp.status_code == 200
    assert resp.json() == {"deleted": "1"}
    task_mock.delete_task.assert_called_once_with("1")


def test_delete_running_task_conflict(client, task_mock):
    task_mock.delete_task.return_value = {"error": "任务 1 正在运行，先取消再删除"}
    resp = client.delete("/api/tasks/1")
    assert resp.status_code == 200
    assert "先取消" in resp.json()["error"]


def test_list_results(client, task_mock):
    task_mock.task_results.return_value = {
        "results": [{"idx": 0, "score": 1.0}],
        "counts": {"done": 1},
        "total": 1,
    }
    resp = client.get("/api/tasks/1/results")
    assert resp.status_code == 200
    assert resp.json()["results"][0]["idx"] == 0
    task_mock.task_results.assert_called_once_with("1", limit=100, offset=0)


def test_list_results_forwards_error(client, task_mock):
    task_mock.task_results.return_value = {
        "results": [],
        "counts": {},
        "total": 0,
        "error": "任务不存在：nope",
    }
    resp = client.get("/api/tasks/nope/results")
    assert resp.status_code == 200
    assert resp.json()["results"] == []
    assert "nope" in resp.json()["error"]


def test_list_results_pagination(client, task_mock):
    task_mock.task_results.return_value = {"results": [], "counts": {}, "total": 0}
    client.get("/api/tasks/1/results?limit=10&offset=20")
    task_mock.task_results.assert_called_once_with("1", limit=10, offset=20)


def test_list_events(client, task_mock):
    task_mock.task_events.return_value = {"events": [{"kind": "created"}]}
    resp = client.get("/api/tasks/1/events")
    assert resp.status_code == 200
    assert resp.json()["events"][0]["kind"] == "created"
    task_mock.task_events.assert_called_once_with("1", limit=500)


def test_rebuild_report(client, task_mock):
    task_mock.rebuild_report.return_value = {"task_id": "1", "metrics": {"n_scored": 3}}
    resp = client.post("/api/tasks/1/report")
    assert resp.status_code == 200
    assert resp.json()["metrics"]["n_scored"] == 3
    task_mock.rebuild_report.assert_called_once_with("1")
