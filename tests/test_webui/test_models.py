def test_list_models(client, model_mock):
    model_mock.list_models.return_value = [{"id": "m1"}]
    resp = client.get("/api/models")
    assert resp.status_code == 200
    assert resp.json() == [{"id": "m1"}]


def test_scan_directory(client, model_mock):
    model_mock.scan_directory.return_value = {
        "directory": "/tmp/models",
        "count": 1,
        "models": [{"name": "model1"}],
    }
    resp = client.post("/api/models/scan", json={"directory": "/tmp/models"})
    assert resp.status_code == 200
    assert resp.json()["count"] == 1
    assert resp.json()["models"][0]["name"] == "model1"
    model_mock.scan_directory.assert_called_once_with("/tmp/models")


def test_scan_directory_default(client, model_mock):
    model_mock.scan_directory.return_value = {"directory": "", "count": 0, "models": []}
    resp = client.post("/api/models/scan", json={})
    assert resp.status_code == 200
    assert resp.json()["models"] == []
    model_mock.scan_directory.assert_called_once_with("")


def test_browse_directory(client, model_mock):
    model_mock.browse_directory.return_value = [{"name": "..", "is_dir": True}]
    resp = client.get("/api/models/browse?path=/tmp")
    assert resp.status_code == 200
    model_mock.browse_directory.assert_called_once_with("/tmp")


def test_browse_directory_default(client, model_mock):
    model_mock.browse_directory.return_value = []
    resp = client.get("/api/models/browse")
    assert resp.status_code == 200


def test_get_scan_directory(client, model_mock):
    model_mock.get_scan_directory.return_value = {"directory": "/tmp", "models": []}
    resp = client.get("/api/models/scan-dir")
    assert resp.status_code == 200
    assert resp.json() == {"directory": "/tmp", "models": []}


def test_set_scan_directory(client, model_mock):
    model_mock.set_scan_directory.return_value = {"directory": "/tmp", "models": []}
    resp = client.post("/api/models/scan-dir", json={"directory": "/tmp"})
    assert resp.status_code == 200
    assert resp.json()["directory"] == "/tmp"
    model_mock.set_scan_directory.assert_called_once_with("/tmp")


def test_set_scan_directory_default(client, model_mock):
    model_mock.set_scan_directory.return_value = {"directory": "", "models": []}
    resp = client.post("/api/models/scan-dir", json={})
    assert resp.status_code == 200
    model_mock.set_scan_directory.assert_called_once_with("")


def test_check_model(client, model_mock):
    model_mock.check_model.return_value = {"reachable": True, "models": []}
    resp = client.post("/api/models/check", json={"endpoint": "http://localhost:20001"})
    assert resp.status_code == 200
    assert resp.json()["reachable"] is True


def test_check_model_default(client, model_mock):
    model_mock.check_model.return_value = {"reachable": False, "error": "no endpoint"}
    resp = client.post("/api/models/check", json={})
    assert resp.status_code == 200


def test_model_status(client, model_mock):
    model_mock.status.return_value = {"status": "ok"}
    resp = client.get("/api/models/status")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_model_health(client, model_mock):
    model_mock.get_health.return_value = {"status": "ok", "provider": "test"}
    resp = client.get("/api/models/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_model_info(client, model_mock):
    model_mock.get_info.return_value = {"engine": {"provider": "test"}}
    resp = client.get("/api/models/info")
    assert resp.status_code == 200
    assert "engine" in resp.json()


def test_get_config(client, model_mock):
    model_mock.get_config.return_value = {"max_tokens": 2048, "temperature": 0.7}
    resp = client.get("/api/models/config")
    assert resp.status_code == 200
    assert resp.json()["max_tokens"] == 2048


def test_update_config(client, model_mock):
    model_mock.update_config.return_value = {"updated": {"max_tokens": 4096}}
    resp = client.post("/api/models/config", json={"max_tokens": 4096})
    assert resp.status_code == 200
    assert resp.json()["updated"]["max_tokens"] == 4096


def test_model_state(client, model_mock):
    model_mock.get_runtime.return_value = {
        "status": "loading",
        "busy": True,
        "ready": False,
        "model": "test-model",
        "progress": {"stage": "weights", "percent": 42.0, "message": "加载权重"},
    }
    resp = client.get("/api/models/model-state")
    assert resp.status_code == 200
    data = resp.json()
    assert data["busy"] is True
    assert data["progress"]["percent"] == 42.0


def test_reload_model(client, model_mock):
    model_mock.reload_model.return_value = {"status": "loading", "progress": {"percent": 0}}
    resp = client.post("/api/models/reload", json={"model_name": "new-model"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "loading"


def test_reload_model_default(client, model_mock):
    model_mock.reload_model.return_value = {"status": "ok"}
    resp = client.post("/api/models/reload", json={})
    assert resp.status_code == 200


def test_chat_submit(client, model_mock):
    model_mock.chat_submit.return_value = {"task_id": "chat_test123"}
    resp = client.post(
        "/api/models/chat/submit",
        json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 100},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "task_id" in data
    assert data["task_id"].startswith("chat_")


def test_chat_submit_no_messages(client, model_mock):
    model_mock.chat_submit.return_value = {"task_id": "chat_noop"}
    resp = client.post("/api/models/chat/submit", json={"messages": []})
    assert resp.status_code == 200


def test_chat_result_completed(client, model_mock):
    model_mock.get_chat_result.return_value = {
        "status": "completed",
        "result": {"choices": [{"message": {"content": "Hello"}}]},
    }
    resp = client.get("/api/models/chat/result/chat_abc123")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"


def test_chat_result_not_found(client, model_mock):
    model_mock.get_chat_result.return_value = {"status": "not_found"}
    resp = client.get("/api/models/chat/result/chat_nonexist")
    assert resp.status_code == 200
    assert resp.json()["status"] == "not_found"


def test_model_logs_default(client, model_mock):
    model_mock.get_logs.return_value = "log line"
    resp = client.get("/api/models/logs")
    assert resp.status_code == 200
    assert resp.json() == "log line"
    model_mock.get_logs.assert_called_once_with(100, "")


def test_model_logs_with_params(client, model_mock):
    model_mock.get_logs.return_value = "ERROR: oops"
    resp = client.get("/api/models/logs?tail=10&level=ERROR")
    assert resp.status_code == 200
    assert resp.json() == "ERROR: oops"
    model_mock.get_logs.assert_called_once_with(10, "ERROR")


def test_model_logs_raw_returns_metadata(client, model_mock):
    model_mock.get_log_tail.return_value = {
        "lines": ["ERROR: oops"],
        "total": 40,
        "scanned": 200,
        "truncated": True,
        "file": "logs/llm_server.log",
    }
    resp = client.get("/api/models/logs/raw?tail=10&level=ERROR")
    assert resp.status_code == 200
    data = resp.json()
    assert data["truncated"] is True
    assert data["total"] == 40
    assert data["scanned"] == 200
    model_mock.get_log_tail.assert_called_once_with(10, "ERROR")


def test_model_logs_rejects_out_of_range_tail(client, model_mock):
    assert client.get("/api/models/logs?tail=0").status_code == 422
    assert client.get("/api/models/logs/raw?tail=99999").status_code == 422
    model_mock.get_logs.assert_not_called()


def test_config_schema(client):
    resp = client.get("/api/models/config/schema")
    assert resp.status_code == 200
    data = resp.json()
    assert "fields" in data
    assert len(data["fields"]) > 0
    field_keys = [f["key"] for f in data["fields"]]
    assert "engine" in field_keys
    assert "tensor_parallel_size" in field_keys
    for f in data["fields"]:
        assert "key" in f
        assert "label" in f
        assert "type" in f
        assert "description" in f
