from __future__ import annotations

import asyncio
import json
import socket
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi.testclient import TestClient
from llm_server.engines.base import EngineResult
from llm_server.public_api import PublicAPI, create_public_app, finish_failed_generation
from llm_server.public_api_store import AccessError, KeyPolicy, PublicConfig, PublicStore


class Engine:
    model_name = "test-model"
    is_ready = True
    calls = 0
    fail = False

    async def count_prompt_tokens(self, messages, enable_thinking):
        return 10

    async def generate(self, messages, **kwargs):
        self.calls += 1
        self.last_limit = kwargs["max_tokens"]
        if self.fail:
            raise RuntimeError("private engine path /secret")
        return EngineResult("hello", 10, 3, 13), 0.1


@pytest.fixture
def public(tmp_path):
    store = PublicStore(tmp_path / "public.sqlite")
    policy = KeyPolicy(name="test", max_output_tokens=20)
    key = store.create_key(policy)
    engine = Engine()
    flag = {"enabled": True}
    app = create_public_app(engine, store, lambda: flag["enabled"])
    with TestClient(app) as client:
        yield client, store, key, engine, flag


def headers(key):
    return {"Authorization": f"Bearer {key['api_key']}"}


@pytest.mark.asyncio
async def test_timeout_keeps_key_concurrency_until_worker_completes(tmp_path):
    from llm_server.runtime import InferenceTimeoutError
    store = PublicStore(tmp_path / 'pending.sqlite')
    key = store.create_key(KeyPolicy(name='pending',max_concurrency=1))
    request_id = store.reserve(key['id'],100)
    gate = asyncio.Event()

    async def generated():
        await gate.wait()
        return EngineResult('done',10,3,13)

    task = asyncio.create_task(generated())
    error = InferenceTimeoutError('deadline')
    error.worker = task
    wrapped = RuntimeError('wrapped')
    wrapped.__cause__ = error
    finish_failed_generation(store, request_id, wrapped)
    with pytest.raises(AccessError):
        store.reserve(key['id'],100)
    gate.set()
    await task
    await asyncio.sleep(0)
    second = store.reserve(key['id'],100)
    assert second != request_id
    with store.connect() as db:
        row = db.execute('SELECT prompt,completion,reserved FROM request WHERE id=?',
                         (request_id,)).fetchone()
    assert tuple(row) == (10,3,0)


def chat(client, key, **fields):
    return client.post("/v1/chat/completions", headers=headers(key), json={
        "model": "test-model", "messages": [{"role": "user", "content": "hi"}], **fields,
    })


def test_requires_bearer_and_honors_switch(public):
    client, _, key, engine, flag = public
    assert client.get("/v1/models").status_code == 401
    bad = client.get("/v1/models", headers={"Authorization": "Bearer invalid"})
    assert bad.json()["error"]["code"] == "invalid_api_key"
    flag["enabled"] = False
    assert chat(client, key).status_code == 503
    assert engine.calls == 0


def test_openai_response_and_usage(public):
    client, store, key, engine, _ = public
    response = chat(client, key, max_completion_tokens=10)
    assert response.status_code == 200
    assert response.json()["object"] == "chat.completion"
    assert response.json()["usage"] == {
        "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
    }
    assert engine.last_limit == 10
    usage = store.keys()[0]["usage"]
    assert usage["requests"] == 1
    assert usage["output_tokens"] == 3
    assert usage["reserved_tokens"] == 0
    models = client.get("/v1/models", headers=headers(key))
    assert models.json()["data"][0]["id"] == "test-model"
    assert store.keys()[0]["usage"]["requests"] == 2


@pytest.mark.parametrize("fields", [
    {"stream": True}, {"max_tokens": 10, "max_completion_tokens": 11},
    {"tools": []}, {"n": 2}, {"model": "unloaded"},
])
def test_rejects_unsupported_or_over_limit_before_inference(public, fields):
    client, store, key, engine, _ = public
    assert chat(client, key, **fields).status_code == 400
    assert engine.calls == 0
    assert store.keys()[0]["usage"]["requests"] == 0


def test_public_listener_has_no_management_or_docs(public):
    client, _, key, _, _ = public
    for path in ("/model/reload", "/public-api", "/config", "/logs", "/docs", "/openapi.json"):
        assert client.get(path, headers=headers(key)).status_code == 404


def test_revocation_and_secret_not_returned_or_stored(public):
    client, store, key, _, _ = public
    listed = json.dumps(store.keys())
    assert key["api_key"] not in listed
    assert key["api_key"].encode() not in store.path.read_bytes()
    store.update_key(key["id"], KeyPolicy(name="test", enabled=False))
    assert chat(client, key).status_code == 401


def test_body_limit_and_no_request_count_or_single_output_limit(public):
    client, store, key, engine, _ = public
    oversized = client.post('/v1/chat/completions', headers=headers(key),
                            content=b' ' * (1024 * 1024 + 1))
    assert oversized.status_code == 413
    store.update_key(key['id'], KeyPolicy(name='legacy', requests_per_minute=1,
        requests_per_day=1, requests_per_period=1, max_output_tokens=1, quota_mtokens=1))
    for _ in range(3):
        assert client.get('/v1/models', headers=headers(key)).status_code == 200
    assert chat(client,key,max_tokens=50000).status_code == 200
    assert engine.last_limit == 50000
    assert store.keys()[0]['usage']['total_tokens']==13


def test_generation_failure_keeps_budget_without_leaking_details(public):
    client, store, key, engine, _ = public
    engine.fail = True
    response = chat(client, key, max_tokens=10)
    assert response.status_code == 500
    assert "/secret" not in response.text
    usage = store.keys()[0]["usage"]
    assert usage["failed"] == 1
    assert usage["reserved_tokens"] == 20
    assert usage["active"] == 0


def test_daily_token_reservations_and_recovery(tmp_path):
    store = PublicStore(tmp_path / "public.sqlite")
    key = store.create_key(KeyPolicy(name="budget", output_tokens_per_day=10,
                                     max_output_tokens=10, max_concurrency=3))
    request = store.reserve(key["id"], 8)
    with pytest.raises(AccessError) as exc:
        store.reserve(key["id"], 3)
    assert exc.value.status == 429
    store.finish(request, 0, 2)
    store.reserve(key["id"], 8)
    restarted = PublicStore(store.path)
    restarted.recover()
    with pytest.raises(AccessError):
        restarted.reserve(key["id"], 1)
    assert restarted.keys()[0]["usage"]["active"] == 0
    assert restarted.keys()[0]["usage"]["reserved_tokens"] == 8


def test_total_token_quota_and_day_reset(tmp_path):
    store = PublicStore(tmp_path/'quota.sqlite')
    key = store.create_key(KeyPolicy(name='limited', quota_mtokens=0.00002))
    request=store.reserve(key['id'],10,now=86400,prompt=10)
    store.finish(request,10,5)
    with pytest.raises(AccessError):
        store.reserve(key['id'],1,now=86401,prompt=5)
    store.finish(store.reserve(key['id'],10,now=172800,prompt=10),10,5)


def test_atomic_concurrent_reservation(tmp_path):
    store = PublicStore(tmp_path / "public.sqlite")
    key = store.create_key(KeyPolicy(name="single", max_concurrency=1))

    def reserve(_):
        try:
            return store.reserve(key["id"], 1)
        except AccessError:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        accepted = list(pool.map(reserve, range(6)))
    assert len([request for request in accepted if request]) == 1


async def test_real_listener_toggle_restore_and_bind_conflict(tmp_path):
    controller = PublicAPI(Engine(), tmp_path / "public.sqlite")
    with pytest.raises(AccessError):
        await controller.update(PublicConfig(enabled=True))
    key = controller.store.create_key(KeyPolicy(name="network"))
    from common.registry import SERVICES

    with pytest.raises(AccessError) as conflict:
        await controller.update(PublicConfig(enabled=True, port=SERVICES["webui"].port))
    assert conflict.value.code == "port_conflict"
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        port = occupied.getsockname()[1]
        with pytest.raises(AccessError) as exc:
            await controller.update(PublicConfig(enabled=True, host="127.0.0.1", port=port))
        assert exc.value.status == 409
        assert controller.config.enabled is False
    try:
        await controller.update(PublicConfig(enabled=True, host="127.0.0.1", port=port))
        assert controller.status()["running"]
        async with httpx.AsyncClient() as client:
            url = f"http://127.0.0.1:{port}"
            assert (await client.get(url + "/v1/models")).status_code == 401
            assert (await client.get(url + "/v1/models", headers=headers(key))).status_code == 200
            assert (await client.get(url + "/config", headers=headers(key))).status_code == 404
        await controller.stop()
        controller = PublicAPI(Engine(), controller.store.path)
        await controller.restore()
        assert controller.status()["running"]
        await controller.update(PublicConfig(enabled=False, host="127.0.0.1", port=port))
        assert not controller.status()["running"]
        assert not PublicStore(controller.store.path).config().enabled
    finally:
        await controller.stop()


def test_internal_management_rejects_remote_peer(app):
    with TestClient(app, client=("192.0.2.10", 1234)) as remote:
        assert remote.get("/config").status_code == 403
        assert remote.get("/v1/models").status_code == 403


def test_admin_key_and_config_endpoints(client):
    status = client.get("/public-api")
    assert status.status_code == 200
    assert status.json()["enabled"] is False
    created = client.post("/public-api/keys", json={"name": "admin-test"})
    assert created.status_code == 201
    secret = created.json()["api_key"]
    assert secret not in client.get("/public-api").text
    key_id = created.json()["id"]
    assert client.post(f"/public-api/keys/{key_id}", json={
        "name": "admin-test", "enabled": False,
    }).status_code == 200


@pytest.mark.parametrize('unit,span', [('second',1),('minute',60),('hour',3600),
                                      ('day',86400),('week',604800)])
def test_custom_period_resets_at_boundary(tmp_path, unit, span):
    store=PublicStore(tmp_path/'period.sqlite')
    key=store.create_key(KeyPolicy(name='period',requests_per_minute=None,
        quota_period_unit=unit,quota_period_count=2,quota_mtokens=.000001))
    start=span*20
    store.finish(store.reserve(key['id'],1,now=start),0,1)
    with pytest.raises(AccessError):
        store.reserve(key['id'],1,now=start+span)
    store.finish(store.reserve(key['id'],1,now=start+span*2))


def test_calendar_periods_and_unlimited_budget(tmp_path):
    from datetime import datetime, timezone

    from llm_server.public_api_store import quota_window
    now=datetime(2024,2,29,tzinfo=timezone.utc).timestamp()
    start,end=quota_window(KeyPolicy(name='month',quota_period_unit='month'),now)
    assert datetime.fromtimestamp(start,timezone.utc).day==1
    assert datetime.fromtimestamp(end,timezone.utc).month==3
    start,end=quota_window(KeyPolicy(name='year',quota_period_unit='year'),now)
    assert datetime.fromtimestamp(end,timezone.utc).year==2025
    store=PublicStore(tmp_path/'unlimited.sqlite')
    key=store.create_key(KeyPolicy(name='all',quota_period_unit='unlimited',
        requests_per_minute=None,requests_per_period=1,output_tokens_per_period=1))
    for _ in range(3):
        store.finish(store.reserve(key['id'],100),1,100)
    assert store.keys()[0]['usage']['output_tokens']==300
    assert store.keys()[0]['resets_at'] is None


def test_old_daily_keys_keep_budget_and_new_policy_survives_restart(tmp_path):
    store=PublicStore(tmp_path/'legacy.sqlite')
    policy=KeyPolicy.model_validate({'name':'old','requests_per_day':2,'output_tokens_per_day':10})
    assert policy.quota_mtokens==.00001
    assert "requests_per_day" not in policy.model_dump()
    key=store.create_key(policy)
    store.update_key(key['id'],KeyPolicy(name='hour',quota_period_unit='hour',
        quota_period_count=3,requests_per_period=None,output_tokens_per_period=None))
    restored=PublicStore(store.path).keys()[0]
    assert restored['quota_period_count']==3 and restored['quota_mtokens'] is None


def test_streaming_sse_and_usage_accounting(tmp_path):
    import asyncio
    class StreamingEngine(Engine):
        supports_streaming=True
        async def generate(self,messages,**kwargs):
            kwargs['on_text']('你')
            await asyncio.sleep(.01)
            kwargs['on_text']('好')
            return EngineResult('你好',10,2,12),.01
    store=PublicStore(tmp_path/'stream.sqlite')
    key=store.create_key(KeyPolicy(name='stream'))
    app=create_public_app(StreamingEngine(),store,lambda:True,lambda:True)
    with TestClient(app) as client:
        response=chat(client,key,stream=True,stream_options={'include_usage':True})
    assert response.status_code==200
    assert response.headers['content-type'].startswith('text/event-stream')
    lines=[line[6:] for line in response.text.splitlines() if line.startswith('data: ')]
    assert lines[-1]=='[DONE]'
    chunks=[json.loads(line) for line in lines[:-1]]
    text=''.join(c['choices'][0]['delta'].get('content','') for c in chunks if c['choices'])
    assert text=='你好'
    assert chunks[-1]['usage']['completion_tokens']==2
    assert store.keys()[0]['usage']['reserved_tokens']==0
    assert store.keys()[0]['usage']['output_tokens']==2


async def test_stream_disconnect_keeps_reservation_until_worker_finishes(tmp_path):
    import asyncio

    from llm_server.public_api import _STREAM_TASKS, PublicChatRequest, stream_response
    release=asyncio.Event()
    class SlowEngine:
        async def generate(self,*args,**kwargs):
            kwargs['on_text']('first')
            await release.wait()
            return EngineResult('first',1,1,2),.1
    store=PublicStore(tmp_path/'disconnect.sqlite')
    key=store.create_key(KeyPolicy(name='stream'))
    request_id=store.reserve(key['id'],10)
    req=PublicChatRequest(model='test',messages=[{'role':'user','content':'hi'}])
    response=stream_response(SlowEngine(),store,request_id,req)
    iterator=response.body_iterator
    await anext(iterator)
    assert 'first' in await anext(iterator)
    await iterator.aclose()
    assert store.keys()[0]['usage']['active']==1
    release.set()
    await asyncio.gather(*list(_STREAM_TASKS))
    assert store.keys()[0]['usage']['active']==0
    assert store.keys()[0]['usage']['output_tokens']==1


def test_stream_failure_does_not_leak_details_and_keeps_budget(tmp_path):
    class FailEngine(Engine):
        supports_streaming=True
        async def generate(self,*args,**kwargs):
            raise RuntimeError('/private/model/path')
    store=PublicStore(tmp_path/'stream-fail.sqlite')
    key=store.create_key(KeyPolicy(name='fail'))
    with TestClient(create_public_app(FailEngine(),store,lambda:True,lambda:True)) as client:
        response=chat(client,key,stream=True,max_tokens=10)
    assert '/private' not in response.text and '[DONE]' in response.text
    assert 'server_error' in response.text
    usage=store.keys()[0]['usage']
    assert usage['failed']==1 and usage['active']==0 and usage['reserved_tokens']==20


def test_mtokens_budget_counts_input_and_rejects_before_generation(public):
    client,store,key,engine,_=public
    store.update_key(key['id'],KeyPolicy(name='tiny',quota_mtokens=.000015))
    response=chat(client,key,max_tokens=10)
    assert response.status_code==429 and engine.calls==0
    usage=store.keys()[0]['usage']
    assert usage['total_tokens']==0 and usage['reserved_tokens']==0 and usage['active']==0
    assert chat(client,key,max_tokens=5).status_code==200
    assert store.keys()[0]['usage']['total_tokens']==13


def test_mtokens_policy_has_only_budget_and_concurrency_limits():
    policy=KeyPolicy(name='only',quota_mtokens=1.234567)
    assert policy.quota_tokens==1234567
    assert set(policy.model_dump())=={'name','enabled','quota_mtokens','quota_period_unit',
                                      'quota_period_count','max_concurrency'}
