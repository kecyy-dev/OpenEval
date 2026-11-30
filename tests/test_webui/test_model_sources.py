"""测试后登记、来源隔离、发现与鉴权代理；不连接真实模型服务。"""

from __future__ import annotations

import json
import time
from unittest.mock import AsyncMock

import httpx
import pytest
from webui.services.job_service import JobStore
from webui.services.model_source_service import ModelSourceService, SourceError

SECRET = "test-only-key-do-not-return"


async def test_credentials_encrypted_migrated_and_missing_key_fails_closed(
    source_service, upstream,
):
    from common.secrets import PREFIX
    svc = source_service
    source = await registered(svc)
    raw = svc.db.execute('SELECT api_key FROM model_source WHERE id=?',
                         (source['id'],)).fetchone()[0]
    assert raw.startswith(PREFIX) and SECRET not in raw
    assert source['api_key_masked'].startswith(SECRET[:4])
    assert source['api_key_masked'].endswith(SECRET[-4:])
    assert SECRET not in json.dumps(source)
    svc.db.execute('UPDATE model_source SET api_key=? WHERE id=?', (SECRET,source['id']))
    svc.db.commit()
    migrated = ModelSourceService(svc.db)
    assert migrated.get(source['id'])['api_key'] == SECRET
    assert svc.db.execute('SELECT api_key FROM model_source').fetchone()[0].startswith(PREFIX)
    key = migrated.secrets.path
    key.unlink()
    with pytest.raises(ValueError, match='密钥'):
        ModelSourceService(svc.db)
    assert not key.exists()


async def test_explicit_reveal_endpoint_is_not_cached(client, upstream):
    tested = client.post('/api/model-sources/test', json={
        'name':'Test','endpoint':'http://source.test/v1','api_type':'openai','api_key':SECRET,
    })
    assert tested.status_code == 200
    registered_response = client.post('/api/model-sources',
                                       json={'test_id':tested.json()['test_id']})
    assert registered_response.status_code == 201
    source = registered_response.json()
    listing = client.get('/api/model-sources').json()
    assert SECRET not in json.dumps(listing)
    response = client.post(f"/api/model-sources/{source['id']}/key", json={})
    assert response.json() == {'api_key':SECRET}
    assert response.headers['cache-control'] == 'no-store'


@pytest.fixture
def upstream(monkeypatch):
    original = httpx.AsyncClient
    calls, failures = [], []

    def handler(request):
        calls.append(request)
        if failures:
            status, body = failures.pop(0)
            if status == "timeout":
                raise httpx.ReadTimeout("private debug", request=request)
            return httpx.Response(status, json=body)
        if request.url.path.endswith("/tags"):
            return httpx.Response(200, json={"models": [{"name": "demo"}, {"model": "embed"}]})
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "demo"}, {"id": "embed"}]})
        if request.url.path.endswith("/chat"):
            return httpx.Response(200, json={"message": {"role": "assistant", "content": "4"},
                                           "prompt_eval_count": 2, "eval_count": 1})
        if request.url.path.endswith("/embed"):
            return httpx.Response(200, json={"embeddings": [[0.5, 0.5]]})
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5, 0.5]}]})
        return httpx.Response(200, json={"choices": [{
            "message": {"role": "assistant", "content": "4"}, "finish_reason": "stop",
        }]})

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(handler),
    ))
    return calls, failures


@pytest.fixture
def source_service(tmp_path):
    store = JobStore(str(tmp_path / "jobs.db"))
    yield ModelSourceService(store.db)
    store.close()


async def registered(svc, api_type="openai", name="Test source", endpoint="http://source.test/v1"):
    test = await svc.test(name, endpoint, api_type, SECRET)
    return svc.register(test["test_id"])


async def test_test_does_not_register_and_receipt_is_single_use_and_expiring(
    source_service, upstream,
):
    svc = source_service
    with pytest.raises(SourceError, match="重新测试"):
        svc.register("invented")
    receipt = await svc.test("Test", "http://source.test", "openai", SECRET)
    assert svc.list_sources() == []
    assert SECRET not in json.dumps(receipt)
    saved = svc.register(receipt["test_id"])
    assert saved["name"] == "Test" and saved["has_key"]
    assert SECRET not in json.dumps(saved)
    with pytest.raises(SourceError):
        svc.register(receipt["test_id"])
    other = await svc.test("Other", "http://source.test", "openai", SECRET)
    svc.pending[other["test_id"]]["expires"] = time.monotonic() - 1
    with pytest.raises(SourceError, match="失效"):
        svc.register(other["test_id"])
    assert len(svc.list_sources()) == 1


@pytest.mark.parametrize("api_type,endpoint,path", [
    ("openai", "http://source.test", "/v1/models"),
    ("openai", "http://source.test/v1/", "/v1/models"),
    ("openai", "http://source.test/api/v3", "/api/v3/models"),
    ("openeval", "http://source.test", "/v1/models"),
    ("ollama", "http://source.test", "/api/tags"),
    ("ollama", "http://source.test/api", "/api/tags"),
])
async def test_discovery_uses_correct_protocol_and_auth(source_service, upstream, api_type,
                                                      endpoint, path):
    calls, _ = upstream
    await registered(source_service, api_type=api_type, endpoint=endpoint)
    assert calls[-1].url.path == path
    assert calls[-1].headers["authorization"] == f"Bearer {SECRET}"


@pytest.mark.parametrize("status,body", [
    (401, {"error": SECRET}), (403, {"error": SECRET}), (503, {"key": SECRET}),
    (302, {}), (200, {"wrong": "shape"}), (200, {"data": [{"no_id": True}]}),
    ("timeout", {}),
])
async def test_failed_tests_never_enable_registration_or_expose_key(source_service, upstream,
                                                                  status, body):
    _, failures = upstream
    failures.append((status, body))
    with pytest.raises(SourceError) as exc:
        await source_service.test("Test", "http://source.test", "openai", SECRET)
    assert SECRET not in str(exc.value)
    assert not source_service.pending and not source_service.list_sources()


@pytest.mark.parametrize("endpoint", ["ftp://source.test", "http://u:key@source.test",
                                     "https://source.test?key=x", "https://source.test#x"])
async def test_bad_address_never_sends_key(source_service, upstream, endpoint):
    calls, _ = upstream
    with pytest.raises(SourceError):
        await registered(source_service, endpoint=endpoint)
    assert not calls


async def test_selection_validated_again_and_durable_without_key_in_instances(
    source_service, upstream,
):
    svc = source_service
    source = await registered(svc)
    assert svc.instances() == []
    with pytest.raises(SourceError):
        await svc.configure(source["id"], [{"id": "missing", "role": "generation"}])
    assert svc.get(source["id"])["models"] == []
    await svc.configure(source["id"], [{"id": "demo", "role": "generation"},
                                       {"id": "embed", "role": "embedding"}])
    reloaded = ModelSourceService(svc.db)
    assert reloaded.get(source["id"])["api_key"] == SECRET
    rows = reloaded.instances()
    assert {row["role"] for row in rows} == {"generation", "embedding"}
    assert all(row["source_name"] == "Test source" for row in rows)
    assert SECRET not in json.dumps(rows + reloaded.list_sources())
    assert svc.db.execute("SELECT count(*) FROM job").fetchone()[0] == 0


@pytest.mark.parametrize("api_type", ["openai", "openeval", "ollama"])
async def test_proxy_chat_and_embeddings_use_source_key(source_service, upstream, api_type):
    svc, (calls, _) = source_service, upstream
    source = await registered(svc, api_type=api_type, endpoint="http://source.test")
    await svc.configure(source["id"], [{"id": "demo", "role": "generation"},
                                       {"id": "embed", "role": "embedding"}])
    reply = await svc.forward(source["id"], "chat/completions", {
        "model": "demo", "messages": [{"role": "user", "content": "2+2"}],
        "max_tokens": 16, "temperature": 0.2,
    })
    assert reply["choices"][0]["message"]["content"] == "4"
    assert calls[-1].headers["authorization"] == f"Bearer {SECRET}"
    body = json.loads(calls[-1].content)
    if api_type == "ollama":
        assert body["options"] == {"num_predict": 16, "temperature": 0.2}
        assert reply["usage"]["total_tokens"] == 3
    vectors = await svc.forward(source["id"], "embeddings", {"model": "embed", "input": ["hi"]})
    assert vectors["data"][0]["embedding"] == [0.5, 0.5]
    previous = len(calls)
    with pytest.raises(SourceError, match="配置"):
        await svc.forward(source["id"], "chat/completions", {"model": "embed"})
    assert len(calls) == previous


def test_route_workflow_and_legacy_instance_compatibility(client, upstream):
    svc = client.app.state.jobs
    svc.models = AsyncMock()
    svc.models.get_runtime.return_value = {}
    svc.models.list_models.return_value = []
    svc.models.get_model_dir.return_value = {"models": []}
    svc.downloads = AsyncMock()
    svc.downloads.local.return_value = {"repos": []}
    svc.evaluations = AsyncMock()
    svc.evaluations._request.return_value = {}
    assert client.post("/api/model-sources", json={"test_id": "invented"}).status_code == 400
    response = client.post("/api/model-sources/test", json={
        "name": "Production", "endpoint": "http://source.test/v1",
        "api_type": "openai", "api_key": SECRET,
    })
    assert response.status_code == 200
    assert SECRET not in response.text
    assert client.get("/api/model-sources").json() == {"sources": []}
    source = client.post("/api/model-sources", json={"test_id": response.json()["test_id"]}).json()
    source_id = source["id"]
    assert SECRET not in json.dumps(source)
    models = client.get(f"/api/model-sources/{source_id}/models").json()
    assert [model["id"] for model in models["models"]] == ["demo", "embed"]
    assert client.post(f"/api/model-sources/{source_id}/models", json={"models": [
        {"id": "demo", "role": "generation"},
    ]}).status_code == 200
    rows = client.get("/api/jobs/instances").json()["instances"]
    assert rows[0]["source_name"] == "Production" and rows[0]["id"] == "demo"
    assert SECRET not in json.dumps(rows)
    reply = client.post(f"/api/model-sources/{source_id}/v1/chat/completions", json={
        "model": "demo", "messages": [{"role": "user", "content": "hi"}],
    })
    assert reply.json()["choices"][0]["message"]["content"] == "4"
    assert upstream[0][-1].headers["authorization"] == f"Bearer {SECRET}"


async def test_same_model_in_two_sources_keeps_credentials_separate(source_service, upstream):
    svc, (calls, _) = source_service, upstream
    ids = []
    for name, key in (("A", "key-a"), ("B", "key-b")):
        tested = await svc.test(name, "http://source.test/v1", "openai", key)
        saved = svc.register(tested["test_id"])
        ids.append(saved["id"])
        await svc.configure(saved["id"], [{"id": "demo", "role": "generation"}])
    assert len({row["endpoint"] for row in svc.instances()}) == 2
    for source_id, key in zip(ids, ("key-a", "key-b"), strict=True):
        await svc.forward(source_id, "chat/completions", {"model": "demo", "messages": []})
        assert calls[-1].headers["authorization"] == f"Bearer {key}"


async def test_existing_inference_clients_can_call_authenticated_source_proxy(
    source_service, monkeypatch,
):
    from types import SimpleNamespace

    from evaluator.embeddings import EmbeddingClient
    from evaluator.inference import LlmClient
    from fastapi import FastAPI
    from webui.routers.model_sources import router
    from webui.services.model_service import ModelService

    svc = source_service
    app = FastAPI()
    app.state.jobs = SimpleNamespace(sources=svc)
    app.include_router(router, prefix="/api/model-sources")
    original = httpx.AsyncClient
    calls = []

    def handler(request):
        calls.append(request)
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        if request.method == "GET":
            data = {"data": [{"id": "demo"}, {"id": "embed"}]}
        elif request.url.path.endswith("embeddings"):
            data = {"data": [{"index": 0, "embedding": [0.5, 0.5]}]}
        else:
            data = {"model": "demo", "choices": [{"message": {
                "role": "assistant", "content": "4",
            }, "finish_reason": "stop"}]}
        return httpx.Response(200, json=data)

    class RoutingTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            transport = (httpx.MockTransport(handler) if request.url.host == "source.test"
                         else httpx.ASGITransport(app=app))
            return await transport.handle_async_request(request)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        **kw, transport=RoutingTransport(),
    ))
    source = await registered(svc)
    await svc.configure(source["id"], [{"id": "demo", "role": "generation"},
                                       {"id": "embed", "role": "embedding"}])
    base = svc.proxy_base(source["id"])
    chat = await ModelService().chat_completion([{"role": "user", "content": "2+2"}], {
        "model": "demo", "runtime_config": {"model_base_url": base, "api_mode": "openai"},
    })
    assert chat["choices"][0]["message"]["content"] == "4"
    llm = LlmClient(base, api_mode="openai")
    try:
        assert await llm.ensure_model("demo") == "demo"
        completion = await llm.complete(model="demo", messages=[{"role": "user", "content": "2+2"}])
        assert completion.text == "4"
    finally:
        await llm.aclose()
    embeddings = EmbeddingClient(base, "embed")
    try:
        assert await embeddings.similarity("hello", "hello") == pytest.approx(1)
    finally:
        await embeddings.aclose()


async def test_model_connection_tests_use_configured_role_and_minimal_requests(
    source_service, upstream,
):
    svc = source_service
    source = await registered(svc)
    await svc.configure(source["id"], [{"id": "demo", "role": "generation"},
                                       {"id": "embed", "role": "embedding"}])
    calls, failures = upstream
    reply = await svc.test_model(source["id"], "demo", "generation")
    assert reply["ok"] and reply["preview"] == "4"
    assert json.loads(calls[-1].content)["max_tokens"] == 16
    embedding = await svc.test_model(source["id"], "embed", "embedding")
    assert embedding["ok"] and "维" in embedding["preview"]
    previous = len(calls)
    assert not (await svc.test_model(source["id"], "other", "generation"))["ok"]
    assert len(calls) == previous
    failures.append((401, {"error": SECRET}))
    failed = await svc.test_model(source["id"], "demo", "generation")
    assert not failed["ok"] and SECRET not in json.dumps(failed)


async def test_unsupported_sampling_retry_preserves_input(source_service, upstream):
    svc = source_service
    source = await registered(svc)
    await svc.configure(source["id"], [{"id": "demo", "role": "generation"}])
    calls, failures = upstream
    failures.extend((400, {"error": {"code": "unsupported_parameter", "param": param,
                                     "message": SECRET}})
                    for param in ("top_p", "temperature"))
    body = {"model": "demo", "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 512, "top_p": 0.95, "temperature": 0.7}
    before = len(calls)
    reply = await svc.forward(source["id"], "chat/completions", body)
    assert len(calls) - before == 3
    assert reply["choices"][0]["message"]["content"] == "4"
    assert reply["openeval_omitted_parameters"] == ["top_p", "temperature"]
    assert SECRET not in json.dumps(reply)
    assert "top_p" in body and "temperature" in body
    assert json.loads(calls[-1].content) == {
        key: value for key, value in body.items() if key not in {"top_p", "temperature"}
    }


@pytest.mark.parametrize("status,error", [
    (401, {"code": "unsupported_parameter", "param": "top_p"}),
    (429, {"code": "unsupported_parameter", "param": "top_p"}),
    (500, {"code": "unsupported_parameter", "param": "top_p"}),
    (400, {"code": "invalid_request_error", "param": "top_p"}),
    (400, {"code": "unsupported_parameter", "param": "max_tokens"}),
    (400, {"code": "unsupported_parameter", "param": ["top_p"]}),
    (400, {"code": "unsupported_parameter", "param": "temperature"}),
])
async def test_other_source_errors_are_not_retried(source_service, upstream, status, error):
    svc = source_service
    source = await registered(svc)
    await svc.configure(source["id"], [{"id": "demo", "role": "generation"}])
    calls, failures = upstream
    failures.append((status, {"error": {**error, "message": SECRET}}))
    before = len(calls)
    with pytest.raises(SourceError) as exc:
        await svc.forward(source["id"], "chat/completions", {"model": "demo", "top_p": 0.95})
    assert len(calls) - before == 1
    assert SECRET not in str(exc.value)
