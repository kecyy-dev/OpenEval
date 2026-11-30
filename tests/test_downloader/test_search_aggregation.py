from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
from downloader.search import search_resources


async def test_sources_are_searched_independently_and_types_are_not_merged(monkeypatch):
    original = httpx.AsyncClient
    calls = []

    def respond(request):
        calls.append((request.url.host, request.url.path))
        if request.url.host == "modelscope.cn":
            return httpx.Response(200, json={"data": {"models": [], "datasets": []}})
        return httpx.Response(200, json=[{"id": "org/same", "downloads": 3}])

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(respond)))
    monkeypatch.setattr("downloader.search.check_source", AsyncMock(
        side_effect=lambda source, *a, **k: {"value": source, "available": True, "sha": "a"*40}))
    result = await search_resources("same", 20, "https://mirror.test")
    assert len(calls) == 4
    assert not any(host == "mirror.test" for host, _ in calls)
    assert len(result["results"]) == 2
    assert {row["kind"] for row in result["results"]} == {"model", "dataset"}
    assert all(row["sources"] == ["official"] for row in result["results"])
    assert not result["warnings"]


async def test_timeout_in_official_source_keeps_mirror_results(monkeypatch):
    original = httpx.AsyncClient

    def respond(request):
        if request.url.host == "huggingface.co":
            raise httpx.ReadTimeout("test timeout", request=request)
        if request.url.host == "modelscope.cn":
            return httpx.Response(200, json={"data": {"models": [], "datasets": []}})
        return httpx.Response(200, json=[{"id": "org/available"}])

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(respond)))
    result = await search_resources("same", 20, "https://mirror.test", mirror_fallback_enabled=True)
    assert len(result["warnings"]) == 0 and len(result["results"]) == 2
    assert all(row["sources"] == ["mirror"] for row in result["results"])


async def test_mirror_fallback_only_for_failed_kind_and_never_for_empty_results(monkeypatch):
    original = httpx.AsyncClient
    calls = []
    def respond(request):
        calls.append((request.url.host, request.url.path))
        if request.url.host == 'modelscope.cn':
            return httpx.Response(200, json={'data': {'models': [], 'datasets': []}})
        if request.url.host == 'huggingface.co' and request.url.path.endswith('models'):
            return httpx.Response(503)
        return httpx.Response(200, json=[])
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: original(
        **kw, transport=httpx.MockTransport(respond)))
    result = await search_resources('absent', 20, 'https://mirror.test')
    assert len(calls) == 4 and len(result['warnings']) == 1
    calls.clear()
    result = await search_resources('absent', 20, 'https://mirror.test',
                                    mirror_fallback_enabled=True)
    assert [path for host, path in calls if host == 'mirror.test'] == ['/api/models']
    assert result['warnings'] == [] and result['unavailable'] is False
