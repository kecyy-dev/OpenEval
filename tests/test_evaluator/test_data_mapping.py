from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from evaluator import data_mapping as mapping
from evaluator.datasets import DatasetError, load_dataset
from evaluator.routers.data_mapping import build_router
from fastapi import FastAPI
from fastapi.testclient import TestClient


def source(tmp_path: Path, rows: list[dict], suffix: str = ".jsonl") -> mapping.SourceRequest:
    path = tmp_path / f"raw{suffix}"
    text = json.dumps(rows) if suffix == ".json" else "\n".join(json.dumps(r) for r in rows)
    path.write_text(text, encoding="utf-8")
    return mapping.SourceRequest(root=0, file=path.name)


def request(tmp_path: Path, src: mapping.SourceRequest) -> mapping.MappingRequest:
    info = mapping.analyze([tmp_path], src)
    return mapping.MappingRequest(**src.model_dump(), fingerprint=info["fingerprint"],
                                  dataset_id="new-data", rules=[
                                      mapping.MappingRule(source="/input", target="question"),
                                      mapping.MappingRule(source="/answer", target="reference"),
                                  ])


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_complete_data_builds_loadable_new_dataset_without_changing_source(tmp_path, suffix):
    src = source(tmp_path, [{"input": "题目", "answer": 0},
                            {"input": "2", "answer": False}], suffix)
    before = (tmp_path / src.file).read_bytes()
    payload = request(tmp_path, src)
    result = mapping.preview([tmp_path], payload)
    assert result["can_build"] and result["valid"] == 2
    artifact = mapping.build([tmp_path], tmp_path, payload)
    assert artifact["count"] == 2
    assert (tmp_path / src.file).read_bytes() == before
    assert load_dataset(tmp_path, "new-data").total == 2
    assert artifact["source"]["fingerprint"] == hashlib.sha256(before).hexdigest()
    with pytest.raises(DatasetError, match="同名"):
        mapping.build([tmp_path], tmp_path, payload)


def test_json_output_keeps_field_order_and_preserves_source(tmp_path):
    src = source(tmp_path, [{"input": "q", "answer": "a"}])
    payload = request(tmp_path, src).model_copy(update={"output_format": "json"})
    payload.rules.reverse()
    before = (tmp_path / src.file).read_bytes()
    artifact = mapping.build([tmp_path], tmp_path, payload)
    assert artifact["path"].endswith(".json")
    output = json.loads(Path(artifact["path"]).read_text(encoding="utf-8"))
    assert list(output[0]) == ["reference", "question"]
    assert (tmp_path / src.file).read_bytes() == before


def test_full_file_completeness_detects_missing_after_preview_rows(tmp_path):
    src = source(tmp_path, [{"input": "q", "answer": "a"}] * 8 + [{"input": "q"}])
    info = mapping.analyze([tmp_path], src)
    assert next(row for row in info["fields"] if row["path"] == "/answer")["missing"] == 1
    payload = request(tmp_path, src)
    result = mapping.preview([tmp_path], payload)
    assert result["invalid"] == 1 and not result["can_build"]
    assert result["errors"][0]["row"] == 9
    with pytest.raises(DatasetError, match="未写入"):
        mapping.build([tmp_path], tmp_path, payload)
    assert not (tmp_path / "new-data.jsonl").exists()


@pytest.mark.parametrize("answer", [None, "", "  ", ["x"], {"x": "a"}])
def test_invalid_reference_not_silently_coerced(tmp_path, answer):
    src = source(tmp_path, [{"input": "q", "answer": answer}])
    assert mapping.preview([tmp_path], request(tmp_path, src))["invalid"] == 1


def test_container_selection_nested_fields_and_literal_special_keys(tmp_path):
    path = tmp_path / "raw.json"
    path.write_text(json.dumps({"train": [{"nested": {"q": "q"}, "a/b": ["a", "b"]}],
                                "test": [{"x": 1}]}))
    src = mapping.SourceRequest(root=0, file="raw.json")
    assert mapping.analyze([tmp_path], src)["containers"] == ["/train", "/test"]
    src.record_path = "/train"
    payload = request(tmp_path, src)
    payload.rules = [mapping.MappingRule(source="/nested/q", target="question"),
                     mapping.MappingRule(source="/a~1b", target="reference",
                                         transform="join", separator="; ")]
    assert mapping.preview([tmp_path], payload)["samples"] == [
        {"question": "q", "reference": "a; b"}]


def test_changed_source_requires_reinspection(tmp_path):
    src = source(tmp_path, [{"input": "q", "answer": "a"}])
    payload = request(tmp_path, src)
    (tmp_path / src.file).write_text('{"input":"changed","answer":"b"}')
    with pytest.raises(DatasetError, match="源文件已变化"):
        mapping.preview([tmp_path], payload)


@pytest.mark.parametrize("file", ["../outside.json", "C:/outside.json", "raw.txt"])
def test_source_path_boundaries(tmp_path, file):
    with pytest.raises(DatasetError):
        mapping.analyze([tmp_path], mapping.SourceRequest(root=0, file=file))


def test_invalid_syntax_non_object_and_empty_input(tmp_path):
    for text in ('{"input":', '1', ''):
        (tmp_path / "raw.jsonl").write_text(text)
        with pytest.raises(DatasetError):
            mapping.analyze([tmp_path], mapping.SourceRequest(root=0, file="raw.jsonl"))


def test_size_limit_and_scan(tmp_path, monkeypatch):
    source(tmp_path, [{"input": "q", "answer": "a"}])
    (tmp_path / "other.txt").write_text("not data")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested/valid.json").write_text("[]")
    rows = mapping.catalog([tmp_path], "nested")
    assert [row["file"] for row in rows["files"]] == ["nested/valid.json"]
    monkeypatch.setattr(mapping, "MAX_DATASET_BYTES", 2)
    with pytest.raises(DatasetError, match="超过"):
        mapping.analyze([tmp_path], mapping.SourceRequest(root=0, file="raw.jsonl"))


def test_destination_rules_and_output_limit(tmp_path, monkeypatch):
    src = source(tmp_path, [{"input": "q", "answer": "a"}])
    payload = request(tmp_path, src)
    payload.dataset_id = "../escape"
    with pytest.raises(DatasetError):
        mapping.preview([tmp_path], payload)
    payload.dataset_id = "new-data"
    payload.rules[1].target = "question"
    with pytest.raises(DatasetError, match="重复"):
        mapping.preview([tmp_path], payload)
    payload.rules[1].target = "answer"
    assert mapping.preview([tmp_path], payload)["can_build"]
    payload.rules[1].target = "reference"
    # 输入能读取，输出增加目标字段名后超过限制，不应留下部分目标文件。
    monkeypatch.setattr(mapping, "MAX_DATASET_BYTES", (tmp_path / src.file).stat().st_size)
    with pytest.raises(DatasetError, match="输出超过"):
        mapping.build([tmp_path], tmp_path, payload)
    assert not (tmp_path / "new-data.jsonl").exists()
    assert not list(tmp_path.glob(".mapping-*"))


def test_preview_and_build_http_validation(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr("evaluator.routers.data_mapping._roots", AsyncMock(return_value=[tmp_path]))
    src = source(tmp_path, [{"input": "q", "answer": "a"}])
    payload = request(tmp_path, src)
    app = FastAPI()
    app.state.dataset_dir = str(tmp_path)
    app.include_router(build_router())
    with TestClient(app) as client:
        response = client.post("/data-mapping/preview", json=payload.model_dump())
        assert response.status_code == 200 and response.json()["can_build"]
        invalid = client.post("/data-mapping/analyze", json={"root": -1, "file": "x"})
        assert invalid.status_code == 422
        records = client.post("/data-mapping/records", json={**src.model_dump(), "limit": 1})
        assert records.status_code == 200 and records.json()["records"] == [
            {"input": "q", "answer": "a"}]
        assert client.post("/data-mapping/records", json={
            **src.model_dump(), "limit": 1000}).status_code == 422
        result = client.post("/data-mapping/build", json=payload.model_dump())
        assert result.status_code == 200 and result.json()["count"] == 1


def test_field_builder_rules_work_together_and_sequence_is_deterministic(tmp_path):
    src = source(tmp_path, [{"input": "第一题", "answer": "a"},
                            {"input": "第二题", "answer": "b"}])
    payload = request(tmp_path, src)
    payload.rules = [
        mapping.MappingRule(target="id", kind="sequence", prefix="sample_",
                            suffix="_zh", start=7, step=2, width=3),
        mapping.MappingRule(target="question", source="/input", kind="affix",
                            prefix="请回答：", suffix="\n只输出答案。"),
        mapping.MappingRule(target="reference", source="/answer"),
        mapping.MappingRule(target="split", kind="constant", value="test"),
        mapping.MappingRule(target="weight", kind="constant", value=0),
        mapping.MappingRule(target="verified", kind="constant", value=False),
    ]
    first = mapping.preview([tmp_path], payload)
    second = mapping.preview([tmp_path], payload)
    assert first == second and first["evaluation_ready"]
    assert [row["id"] for row in first["samples"]] == ["sample_007_zh", "sample_009_zh"]
    assert first["samples"][0]["question"] == "请回答：第一题\n只输出答案。"
    assert first["samples"][0]["weight"] == 0
    assert first["samples"][0]["verified"] is False
    mapping.build([tmp_path], tmp_path, payload)
    output = (tmp_path / "new-data.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row) for row in output] == first["samples"]


def test_generic_dataset_does_not_require_question_or_reference(tmp_path):
    src = source(tmp_path, [{"input": "q", "answer": "a"}])
    payload = request(tmp_path, src)
    payload.rules = [mapping.MappingRule(target="编号", kind="sequence", prefix="record-")]
    result = mapping.preview([tmp_path], payload)
    assert result["can_build"] and not result["evaluation_ready"]
    artifact = mapping.build([tmp_path], tmp_path, payload)
    assert artifact["count"] == 1 and not artifact["evaluation_ready"]
    assert json.loads((tmp_path / "new-data.jsonl").read_text(encoding="utf-8")) == {
        "编号": "record-1"}


def test_records_preview_paginates_original_values_and_does_not_write(tmp_path):
    src = source(tmp_path, [{"id": i, "payload": {"中文": [i, False]}} for i in range(25)],
                 suffix=".json")
    result = mapping.records_preview([tmp_path], src, offset=10, limit=10)
    assert result["total"] == 25 and len(result["records"]) == 10
    assert result["records"][0] == {"id": 10, "payload": {"中文": [10, False]}}
    assert result["fields"] == ["id", "payload"]
    assert len(list(tmp_path.iterdir())) == 1


def test_affix_object_requires_explicit_json_conversion(tmp_path):
    src = source(tmp_path, [{"input": {"q": "内容"}, "answer": "a"}])
    payload = request(tmp_path, src)
    payload.rules = [mapping.MappingRule(target="prompt", source="/input", kind="affix",
                                         prefix="问题：")]
    assert mapping.preview([tmp_path], payload)["invalid"] == 1
    payload.rules[0].transform = "json"
    assert mapping.preview([tmp_path], payload)["samples"][0]["prompt"] == '问题：{"q": "内容"}'


def test_mapping_catalog_never_scans_mapfin_or_extra_source_directories(tmp_path, monkeypatch):
    from evaluator.config import settings

    downloads = tmp_path / "downloads"
    other = tmp_path / "external"
    downloads.mkdir()
    other.mkdir()
    (downloads / "local.jsonl").write_text('{"question":"q"}\n', encoding="utf-8")
    (other / "external.jsonl").write_text('{"question":"q"}\n', encoding="utf-8")
    monkeypatch.setattr(settings, "mapfin_source_dir", str(other))
    monkeypatch.setattr(settings, "mapping_source_dirs", [str(other)])
    from unittest.mock import AsyncMock

    monkeypatch.setattr(
        "evaluator.routers.data_mapping._roots", AsyncMock(return_value=[downloads])
    )
    app = FastAPI()
    app.state.dataset_dir = str(downloads)
    app.include_router(build_router())
    with TestClient(app) as client:
        result = client.get("/data-mapping/files").json()
        assert result["roots"] == [str(downloads.resolve())]
        assert [row["file"] for row in result["files"]] == ["local.jsonl"]
        with pytest.raises(DatasetError, match="无效的源目录"):
            client.post("/data-mapping/analyze", json={"root": 1, "file": "external.jsonl"})


async def test_mapping_root_follows_downloader_config_and_rejects_unavailable_service(
    tmp_path, monkeypatch
):
    import httpx
    from evaluator.routers.data_mapping import _roots
    from fastapi import HTTPException
    from starlette.requests import Request

    directory = tmp_path / "downloaded"
    requests = []
    def respond(request):
        requests.append(str(request.url))
        return httpx.Response(200, json={"dataset_dir": str(directory)})

    client_type = httpx.AsyncClient
    monkeypatch.setattr("evaluator.routers.data_mapping.httpx.AsyncClient", lambda **kwargs:
                        client_type(transport=httpx.MockTransport(respond), **kwargs))
    app = FastAPI()
    app.state.dataset_dir = str(tmp_path / "evaluation-only")
    request = Request({"type": "http", "app": app})
    assert await _roots(request) == [directory.resolve()]
    directory = tmp_path / "changed-directory"
    assert await _roots(request) == [directory.resolve()]
    assert len(requests) == 2 and all(url.endswith("/config") for url in requests)

    def unavailable(_request):
        return httpx.Response(503)
    monkeypatch.setattr("evaluator.routers.data_mapping.httpx.AsyncClient", lambda **kwargs:
                        client_type(transport=httpx.MockTransport(unavailable), **kwargs))
    with pytest.raises(HTTPException) as error:
        await _roots(request)
    assert error.value.status_code == 503
