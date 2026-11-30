"""文件代理通过 HTTP 保留字节及错误状态，不访问 evaluator 文件系统。"""
from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from webui.routers.evaluators import router
from webui.services import dataset_file_service as service


@pytest.fixture
def proxy(monkeypatch):
    original = httpx.AsyncClient
    calls = []
    responses = []

    async def handle(request):
        await request.aread()
        calls.append(request)
        status, body, headers = responses.pop(0)
        return httpx.Response(status, content=body, headers=headers)

    def factory(*args, **kwargs):
        return original(*args, transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(service.httpx, "AsyncClient", factory)
    app = FastAPI()
    app.include_router(router, prefix="/api/evaluators")
    with TestClient(app) as client:
        yield client, calls, responses


def test_upload_proxy_preserves_utf8_bytes_and_filename(proxy):
    client, calls, responses = proxy
    raw = '\ufeff{"中文":true}\r\n'.encode()
    responses.append((201, b'{"file":"test.jsonl"}', {"content-type": "application/json"}))
    response = client.post("/api/evaluators/datasets/upload", params={"filename": "中文.jsonl"},
                           content=raw)
    assert response.status_code == 201
    assert calls[0].content == raw and calls[0].url.params["filename"] == "中文.jsonl"


def test_download_proxy_preserves_attachment_and_bytes(proxy):
    client, calls, responses = proxy
    raw = b'\xef\xbb\xbf[{"x":1}]\r\n'
    responses.append((200, raw, {"content-type": "application/octet-stream",
                                "content-disposition": "attachment; filename=test.json"}))
    response = client.get("/api/evaluators/datasets/file", params={"file": "nested/test.json"})
    assert response.content == raw and response.status_code == 200
    assert response.headers["content-disposition"] == "attachment; filename=test.json"
    assert calls[0].url.params["file"] == "nested/test.json"


@pytest.mark.parametrize("status", [409, 413, 422])
def test_upload_proxy_keeps_upstream_error(proxy, status):
    client, _, responses = proxy
    responses.append((status, b'{"detail":"rejected"}', {"content-type": "application/json"}))
    response = client.post("/api/evaluators/datasets/upload?filename=x.json", content=b'{}')
    assert response.status_code == status and response.json()["detail"] == "rejected"


def test_download_proxy_keeps_not_found_error(proxy):
    client, _, responses = proxy
    responses.append((404, b'{"detail":"missing"}', {"content-type": "application/json"}))
    response = client.get("/api/evaluators/datasets/file?file=x.json")
    assert response.status_code == 404 and response.json()["detail"] == "missing"


def test_check_proxy_forwards_source(client, eval_tasks_mock):
    payload = {"root": 0, "file": "source.json", "record_path": "/train"}
    eval_tasks_mock._request.return_value = {"total": 25, "consistent": False}
    response = client.post("/api/evaluators/datasets/check", json=payload)
    assert response.json()["total"] == 25
    eval_tasks_mock._request.assert_awaited_once_with(
        "POST", "/datasets/check", payload=payload, timeout=300)


def test_dataset_records_proxy_uses_dataset_directory_endpoint(client, eval_tasks_mock):
    payload = {"root": 0, "file": "preview.jsonl", "offset": 0, "limit": 10}
    eval_tasks_mock._request.return_value = {"records": [{"id": 1}]}
    response = client.post("/api/evaluators/datasets/records", json=payload)
    assert response.json()["records"] == [{"id": 1}]
    eval_tasks_mock._request.assert_awaited_once_with("POST", "/datasets/records", payload=payload)
