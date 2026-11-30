"""端口配置、首次向导及跨进程配置一致性。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from common.ports import DEFAULT_PORTS, configure_ports, load_ports, validate_ports


@pytest.mark.parametrize("values", [
    {"webui": 0}, {"webui": 65536}, {"webui": True}, {"webui": "1234"},
    {"webui": 20001}, {"unknown": 1234},
])
def test_invalid_ports(values: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        validate_ports(values)


def test_first_run_and_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "data/ports.json"
    answers = iter(["bad", "0", "21080", "21080", "21001", "", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    configure_ports(path, interactive=True)
    assert load_ports(path) == {**DEFAULT_PORTS, "webui": 21080, "llm": 21001}
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("不应再次询问"))
    configure_ports(path, interactive=True)


def test_noninteractive_does_not_mark_first_run(tmp_path: Path) -> None:
    path = tmp_path / "ports.json"
    configure_ports(path, interactive=False)
    assert not path.exists()


def test_interrupted_input_does_not_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "ports.json"

    def interrupt(_: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", interrupt)
    with pytest.raises(EOFError):
        configure_ports(path, interactive=True)
    assert not path.exists()


def test_environment_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "ports.json"
    path.write_text(json.dumps({"llm": 21001}))
    monkeypatch.setenv("OPE_LLM_PORT", "22001")
    assert load_ports(path)["llm"] == 22001
    monkeypatch.setenv("OPE_LLM_PORT", "not-a-port")
    with pytest.raises(ValueError):
        load_ports(path)


def test_reconfigure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "ports.json"
    path.write_text(json.dumps(DEFAULT_PORTS))
    answers = iter(["21080", "", "", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    configure_ports(path, interactive=True, reset=True)
    assert load_ports(path)["webui"] == 21080


def test_custom_ports_reach_all_services_and_clients(tmp_path: Path) -> None:
    # 使用独立进程，避免污染其他用例导入时创建的 Settings 单例。
    code = """
from pathlib import Path
from common import ports
ports.config_path = lambda: Path('ports.json')
from common.registry import SERVICES, CORS_ORIGINS
from webui.config import settings as web
from evaluator.config import settings as evaluator
from llm_server.config import settings as llm
from downloader.config import settings as downloader
from evaluator.inference import DEFAULT_BASE_URL
assert [web.port, llm.port, evaluator.port, downloader.port] == [21080, 21001, 21002, 21003]
assert web.evaluator_endpoint == SERVICES['evaluator'].base_url
assert web.llm_server_endpoint == evaluator.llm_base_url == DEFAULT_BASE_URL
assert DEFAULT_BASE_URL == SERVICES['llm'].base_url
assert web.downloader_endpoint == evaluator.downloader_endpoint == SERVICES['downloader'].base_url
assert SERVICES['webui'].base_url in CORS_ORIGINS
"""
    (tmp_path / "ports.json").write_text(json.dumps(
        {"webui": 21080, "llm": 21001, "evaluator": 21002, "downloader": 21003}))
    env = {key: value for key, value in os.environ.items() if not key.startswith("OPE_")}
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
