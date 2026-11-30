"""来源探测只查元数据；未确认存在的镜像不得进入可选项。"""

from __future__ import annotations

import httpx
import pytest
from downloader import source_check


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,path", [("model", "models"), ("dataset", "datasets")])
async def test_independent_endpoints_and_selected_files(monkeypatch, kind, path):
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.host == "hf-mirror.com":
            return httpx.Response(404)
        return httpx.Response(200, json={
            "id": "org/demo", "sha": "abc", "siblings": [{"rfilename": "train.jsonl"}],
        })

    client = httpx.AsyncClient
    monkeypatch.setattr(source_check.httpx, "AsyncClient", lambda **kw: client(
        **kw, transport=httpx.MockTransport(handler),
    ))
    for source in ("official", "mirror"):
        result = await source_check.check_source(
            source, "org/demo", kind, token="test-token", revision="refs/pr/1",
            selected_files=["train.jsonl"],
        )
        assert result["available"] is (source == "official")
        assert result["status"] == ("available" if source == "official" else "missing")
    assert [r.url.host for r in requests] == ["huggingface.co", "hf-mirror.com"]
    assert all(r.url.path == f"/api/{path}/org/demo/revision/refs/pr/1" for r in requests)
    assert all(r.headers["authorization"] == "Bearer test-token" for r in requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("case,status", [
    ("missing", "missing"), ("denied", "denied"), ("timeout", "timeout"),
    ("server", "error"), ("wrong_repo", "error"), ("bad_json", "error"),
    ("empty_files", "error"), ("missing_files", "missing_files"), ("gated", "denied"),
])
async def test_unverified_source_is_never_available(monkeypatch, case, status):
    def handler(request):
        if case == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        if case in {"missing", "denied", "server"}:
            return httpx.Response({"missing": 404, "denied": 403, "server": 503}[case])
        if case == "bad_json":
            return httpx.Response(200, text="<html>not metadata</html>")
        return httpx.Response(200, json={
            "id": "org/other" if case == "wrong_repo" else "org/demo", "sha": "abc",
            "gated": case == "gated",
            "siblings": [] if case == "empty_files" else [{"rfilename": "README.md"}],
        })

    client = httpx.AsyncClient
    monkeypatch.setattr(source_check.httpx, "AsyncClient", lambda **kw: client(
        **kw, transport=httpx.MockTransport(handler),
    ))
    result = await source_check.check_source(
        "mirror", "org/demo", "model", selected_files=["weights.safetensors"],
    )
    assert result["available"] is False
    assert result["status"] == status
