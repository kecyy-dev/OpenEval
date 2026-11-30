from __future__ import annotations

import httpx
import pytest
from fastapi import HTTPException
from webui.services.model_service import ModelService


def test_public_admin_routes_forward_only_to_model_service(client, model_mock):
    model_mock.public_api_request.return_value = {"enabled": False, "keys": []}
    assert client.get("/api/models/public-api").status_code == 200
    model_mock.public_api_request.assert_awaited_with()
    config = {"enabled": False, "host": "127.0.0.1", "port": 21004}
    assert client.post("/api/models/public-api", json=config).status_code == 200
    model_mock.public_api_request.assert_awaited_with(payload=config)
    policy = {"name": "new key"}
    assert client.post("/api/models/public-api/keys", json=policy).status_code == 201
    model_mock.public_api_request.assert_awaited_with("/keys", policy)
    key_id = "a" * 32
    assert client.post(f"/api/models/public-api/keys/{key_id}", json=policy).status_code == 200
    model_mock.public_api_request.assert_awaited_with(f"/keys/{key_id}", policy)
    assert client.post("/api/models/public-api/keys/not-a-key", json=policy).status_code == 400


@pytest.mark.parametrize("status,body,expected", [
    (400, {"detail": "需要至少一个密钥"}, "需要至少一个密钥"),
    (422, {"detail": [{"input": "sensitive-input"}]}, "配置参数不正确"),
])
async def test_proxy_errors_do_not_echo_validation_input(monkeypatch, status, body, expected):
    original = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=body))
    monkeypatch.setattr(httpx, "AsyncClient", lambda: original(transport=transport))
    with pytest.raises(HTTPException) as exc:
        await ModelService().public_api_request(payload={"enabled": True})
    assert exc.value.status_code == status
    assert exc.value.detail == expected


async def test_proxy_sends_key_policy_to_fixed_internal_endpoint(monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"updated": True})

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient",
                        lambda: original(transport=httpx.MockTransport(respond)))
    service = ModelService()
    assert await service.public_api_request("/keys/abc", {"name": "key"}) == {"updated": True}
    assert str(requests[0].url) == service._endpoint + "/public-api/keys/abc"
    assert requests[0].method == "POST"
