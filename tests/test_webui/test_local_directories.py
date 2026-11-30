"""打开目录仅使用后端已配置的目录；文件路径不能当作目录执行。"""
from __future__ import annotations

from unittest.mock import Mock

import pytest
from webui.services import local_directories


def test_directory_opener_validates_directory_before_launch(tmp_path, monkeypatch):
    launch = Mock()
    monkeypatch.setattr(local_directories.os, "startfile", launch, raising=False)
    monkeypatch.setattr(local_directories.subprocess, "Popen", launch)
    file = tmp_path / "not-a-directory.exe"
    file.write_text("data")
    for path in ("", str(file), str(tmp_path / "missing")):
        with pytest.raises(ValueError):
            local_directories.open_directory(path)
    launch.assert_not_called()
    result = local_directories.open_directory(str(tmp_path))
    assert result["path"] == str(tmp_path.resolve())
    launch.assert_called_once()


def test_open_directory_routes_use_saved_service_config(client, model_mock, eval_tasks_mock,
                                                      monkeypatch, tmp_path):
    opener = Mock(return_value={"path": str(tmp_path), "message": "opened"})
    monkeypatch.setattr(local_directories, "open_directory", opener)
    eval_tasks_mock.datasets.return_value = {"dataset_dir": str(tmp_path / "data")}
    model_mock.get_model_dir.return_value = {"directory": str(tmp_path / "models")}
    assert client.post("/api/evaluators/datasets/open-directory").status_code == 200
    assert client.post("/api/models/open-directory").status_code == 200
    assert [call.args[0] for call in opener.call_args_list] == [
        str(tmp_path / "data"), str(tmp_path / "models")
    ]
