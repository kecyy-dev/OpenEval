"""文件传输保留原字节，字段检查覆盖全部记录及异常字段位置。"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from evaluator import data_mapping, dataset_files
from evaluator.datasets import DatasetError


@pytest.mark.parametrize("filename,raw", [
    ("中文样本.json", b'\xef\xbb\xbf[ {"id": 1}, {"id": 2} ]\r\n'),
    ("samples.jsonl", b'{"id":1}\r\n\r\n{"id":2}\r\n'),
])
def test_upload_download_original_bytes_and_catalog(client, dataset_dir, filename, raw):
    response = client.post("/datasets/upload", params={"filename": filename}, content=raw)
    assert response.status_code == 201, response.text
    assert (dataset_dir / filename).read_bytes() == raw
    assert response.json()["size_bytes"] == len(raw)
    download = client.get("/datasets/file", params={"file": filename})
    assert download.status_code == 200 and download.content == raw
    assert "attachment" in download.headers["content-disposition"]
    assert filename in [f["file"] for f in client.get("/datasets").json()["local_files"]]
    assert client.post("/datasets/upload", params={"filename": filename},
                       content=b'{"replacement":true}').status_code == 409
    assert (dataset_dir / filename).read_bytes() == raw
    assert not list(dataset_dir.glob(".upload-*"))


@pytest.mark.parametrize("filename", ["../bad.json", "C:/bad.json", "bad\\file.json",
                                     "CON.json", "name.txt", " data.json", ".hidden.json"])
def test_upload_rejects_unsafe_names(client, filename):
    assert client.post("/datasets/upload", params={"filename": filename},
                       content=b'{}').status_code == 422


@pytest.mark.parametrize("filename,raw", [
    ("bad.json", b'{'), ("bad.jsonl", b'{}\nnot-json'), ("bad.jsonl", b'[]\n'),
    ("bad.json", b'NaN'), ("bad.json", b'123'), ("bad.json", b'\xff'),
    ("bad.jsonl", b'\n\n'), ("bad.jsonl", b'{"value":NaN}\n'),
])
def test_upload_rejects_invalid_data_without_publishing(client, dataset_dir, filename, raw):
    assert client.post("/datasets/upload", params={"filename": filename},
                       content=raw).status_code == 422
    assert not (dataset_dir / filename).exists()
    assert not list(dataset_dir.glob(".upload-*"))


def test_upload_bounds_actual_body_size(client, dataset_dir, monkeypatch):
    from evaluator.routers import dataset_files as router
    monkeypatch.setattr(router, "MAX_DATASET_BYTES", 8)
    response = client.post("/datasets/upload", params={"filename": "big.json"},
                           content=b'{"long":"body"}')
    assert response.status_code == 413
    assert not (dataset_dir / "big.json").exists()


def test_parallel_upload_never_overwrites(tmp_path):
    def upload(raw):
        try:
            dataset_files.save_upload(tmp_path, "same.json", raw)
            return raw
        except FileExistsError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(upload, [b'{"value":1}', b'{"value":2}']))
    winner = [value for value in results if value is not None]
    assert len(winner) == 1 and (tmp_path / "same.json").read_bytes() == winner[0]
    assert not list(tmp_path.glob(".upload-*"))


@pytest.mark.parametrize("file", ["../secret.json", "C:/secret.json", "../private.txt"])
def test_download_cannot_escape_dataset_directory(client, file):
    assert client.get("/datasets/file", params={"file": file}).status_code == 422


def test_download_missing_and_nested_file(client, dataset_dir):
    assert client.get("/datasets/file", params={"file": "missing.json"}).status_code == 404
    (dataset_dir / "nested").mkdir()
    (dataset_dir / "nested/raw.json").write_bytes(b'{"unchanged": true}')
    assert client.get("/datasets/file", params={"file": "nested/raw.json"}).content == (
        b'{"unchanged": true}')


def test_field_check_finds_late_missing_and_isolated_fields(client, dataset_dir):
    rows = [{"id": i, "answer": None, "nested": {"a/b": ""}} for i in range(24)]
    rows.append({"id": 24, "typo_answer": "only here", "nested": {}})
    path = dataset_dir / "uneven.jsonl"
    raw = "\n".join(json.dumps(row) for row in rows).encode()
    path.write_bytes(raw)
    response = client.post("/datasets/check", json={"root": 0, "file": path.name})
    assert response.status_code == 200, response.text
    report = response.json()
    fields = {field["path"]: field for field in report["fields"]}
    assert report["total"] == 25 and not report["consistent"]
    assert report["affected_rows"] == 25 and report["isolated_fields"] == 1
    assert fields["/answer"]["missing"] == 1
    assert fields["/answer"]["missing_rows"] == [25]
    assert fields["/answer"]["nulls"] == 24
    assert fields["/nested/a~1b"]["empty"] == 24
    assert fields["/typo_answer"]["isolated"]
    assert fields["/typo_answer"]["present_rows"] == [25]
    assert len(fields["/typo_answer"]["missing_rows"]) == 20
    assert fields["/id"]["missing"] == 0
    assert path.read_bytes() == raw


def test_field_check_container_single_record_and_deep_object(tmp_path):
    nested = {"leaf": 1}
    for _ in range(10):
        nested = {"node": nested}
    (tmp_path / "raw.json").write_text(json.dumps({"train": [nested], "test": [{"id": 1}]}))
    src = data_mapping.SourceRequest(root=0, file="raw.json")
    assert data_mapping.check_fields([tmp_path], src)["containers"] == ["/train", "/test"]
    src.record_path = "/train"
    report = data_mapping.check_fields([tmp_path], src)
    assert report["consistent"] and report["isolated_fields"] == 0
    assert any(field["path"].endswith("/leaf") for field in report["fields"])
    src.root = 1
    with pytest.raises(DatasetError):
        data_mapping.check_fields([tmp_path], src)


def test_field_check_null_false_and_zero_are_present(tmp_path):
    (tmp_path / "values.json").write_text('[{"x":null},{"x":false},{"x":0},{"x":""}]')
    report = data_mapping.check_fields([tmp_path], data_mapping.SourceRequest(
        root=0, file="values.json"))
    assert report["consistent"] and report["affected_rows"] == 0
    assert report["fields"][0]["nulls"] == 1 and report["fields"][0]["empty"] == 1


def test_dataset_preview_is_bounded_and_independent_of_mapping_download_root(
    client, dataset_dir, monkeypatch
):
    from unittest.mock import AsyncMock

    roots = AsyncMock(side_effect=RuntimeError("download service offline"))
    monkeypatch.setattr("evaluator.routers.data_mapping._roots", roots)
    (dataset_dir / "preview.jsonl").write_text('{"id":1}\n{"id":2}\n', encoding="utf-8")
    result = client.post("/datasets/records", json={
        "root": 0, "file": "preview.jsonl", "offset": 1, "limit": 1
    })
    assert result.status_code == 200
    assert result.json()["records"] == [{"id": 2}]
    assert result.json()["total"] == 2
    assert not roots.called
    for body in ({"root": 1}, {"file": "../private.json"}, {"limit": 51}):
        response = client.post("/datasets/records", json={
            "root": 0, "file": "preview.jsonl", **body
        })
        assert response.status_code == 422
