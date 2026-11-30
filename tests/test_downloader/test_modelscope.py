from __future__ import annotations

import glob
import hashlib
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from downloader import modelscope
from downloader.hub import DownloadCancelledError, DownloadError
from downloader.search import search_resources
from downloader.source_check import enrich_for_comparison, equivalent


@pytest.fixture
def sdk(monkeypatch):
    content = {"config.json": b'{"model_type":"test"}', "data[1].jsonl": b'{}\n'}
    calls = []

    class API:
        def get_repo(self, repo_id, kind):
            return SimpleNamespace(repo_id=repo_id, gated=False, private=False, downloads=1)

        def list_repo_files(self, *args, **kwargs):
            return [SimpleNamespace(path=name, size=len(data), is_dir=False,
                                    sha256=hashlib.sha256(data).hexdigest(), blob_id=None)
                    for name, data in content.items()]

        def download_repo(self, repo_id, kind, **kwargs):
            calls.append((repo_id, kind, kwargs))
            target = kwargs["local_dir"]
            target.mkdir(parents=True, exist_ok=True)
            for file in kwargs["file_list"]:
                data = content[file["Path"]]
                callback = kwargs["progress_callbacks"][0](file["Path"], len(data))
                callback.update(len(data))
                (target / file["Path"]).write_bytes(data)
                callback.end()

    monkeypatch.setattr(modelscope, "client", lambda token="": API())
    return content, calls


def test_model_and_dataset_manifests_and_literal_selection(tmp_path, sdk):
    content, calls = sdk
    for kind in ("model", "dataset"):
        snapshot = modelscope.inspect("org/demo", kind)
        assert snapshot["source"] == "modelscope"
        assert snapshot["total_bytes"] == sum(map(len, content.values()))
        target = tmp_path / kind
        progress = []
        result = modelscope.download(
            repo_id="org/demo", kind=kind, target=target, manifest_hash=snapshot["sha"],
            allow_patterns=[glob.escape("data[1].jsonl")],
            report=lambda *value: progress.append(value),
        )
        assert (target / "data[1].jsonl").read_bytes() == content["data[1].jsonl"]
        assert not (target / "config.json").exists()
        assert result["files"] == 1 and result["source"] == "modelscope"
        assert progress and calls[-1][2]["file_list"][0]["Sha256"]


def test_manifest_change_and_budget_block_before_download(tmp_path, sdk):
    _, calls = sdk
    with pytest.raises(DownloadError, match="清单已变化"):
        modelscope.download(repo_id="org/demo", kind="model", target=tmp_path,
                            manifest_hash="changed")
    with pytest.raises(DownloadError, match="超过下载上限"):
        modelscope.download(repo_id="org/demo", kind="model", target=tmp_path, max_bytes=1)
    assert not calls


def test_cancel_before_and_during_transfer(tmp_path, sdk):
    stop = threading.Event()
    stop.set()
    with pytest.raises(DownloadCancelledError):
        modelscope.download(repo_id="org/demo", kind="dataset", target=tmp_path, cancel=stop)
    stop.clear()
    with pytest.raises(DownloadCancelledError):
        modelscope.download(repo_id="org/demo", kind="dataset", target=tmp_path, cancel=stop,
                            report=lambda *a: stop.set())


@pytest.mark.parametrize("path", ["../outside", "/absolute", "a\\b", "a//b", "a:stream"])
def test_remote_paths_are_not_trusted(path):
    with pytest.raises(DownloadError):
        modelscope.safe_file(path)


def manifest(source, digest="a"*64):
    return {"value": source, "available": True, "url": "https://huggingface.co",
            "sha": "b"*40 if source != "modelscope" else "c"*64,
            "files": [{"path": "model.safetensors", "size": 100,
                       "hashes": {"sha256": digest}}]}


@pytest.mark.parametrize("conflict", [False, True])
async def test_primary_sources_merge_only_verified_content(monkeypatch, conflict):
    original = httpx.AsyncClient
    requests = []

    def respond(request):
        requests.append(request)
        row = {"id": "org/same", "downloads": 3}
        if request.url.host == "modelscope.cn":
            kind = "models" if request.url.path.endswith("models") else "datasets"
            return httpx.Response(200, json={"success": True, "data": {kind: [row]}})
        return httpx.Response(200, json=[row])

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(respond)))
    probe = AsyncMock(side_effect=lambda source, *args, **kwargs: manifest(
        source, "d"*64 if source == "modelscope" and conflict else "a"*64))
    monkeypatch.setattr("downloader.search.check_source", probe)
    result = await search_resources("same", 10, "https://mirror.test", "hf-secret", "ms-secret")
    assert len(result["results"]) == (4 if conflict else 2)
    if not conflict:
        assert all(row["sources"] == ["official", "modelscope"]
                   for row in result["results"])
        assert all(row["aggregation"] == "verified_files" for row in result["results"])
    for request in requests:
        expected = "ms-secret" if request.url.host == "modelscope.cn" else "hf-secret"
        assert request.headers["authorization"] == f"Bearer {expected}"
    for call in probe.await_args_list:
        assert call.kwargs["token"] == ("ms-secret" if call.args[0] == "modelscope"
                                        else "hf-secret")


def test_missing_hashes_and_conflicting_files_do_not_merge():
    left, right = manifest("official"), manifest("modelscope")
    right["files"][0]["hashes"] = {}
    assert not equivalent(left, right)
    right = manifest("modelscope")
    right["files"].append({"path": "extra.py", "size": 10, "hashes": {"sha256": "a"*64}})
    assert not equivalent(left, right)
    left["available"] = False
    assert not equivalent(left, manifest("mirror"))


async def test_small_file_sha1_sha256_bridge_never_downloads_weights(monkeypatch):
    body = b'{"model_type":"test"}'
    sha1 = hashlib.sha1(f"blob {len(body)}\0".encode()+body).hexdigest()
    sha256 = hashlib.sha256(body).hexdigest()
    left, right = manifest("official"), manifest("modelscope")
    left["files"].append({"path": "config.json", "size": len(body), "hashes": {"git_sha1": sha1}})
    right["files"].append({"path": "config.json", "size": len(body), "hashes": {"sha256": sha256}})
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, content=body)

    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(respond)))
    assert not equivalent(left, right)
    await enrich_for_comparison([left, right], "org/bridge-test", "model", "")
    assert equivalent(left, right)
    assert len(requests) == 1 and requests[0].url.path.endswith("config.json")
