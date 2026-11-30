from __future__ import annotations

import json

import pytest
from common.registry import SERVICES

BASE = "http://127.0.0.1:20001"


class FakeResponse:
    def __init__(self, payload, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload, ensure_ascii=False)

    def json(self):
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeClient:
    """替换 httpx.Client，记录调用并回放预置响应。"""

    def __init__(self, responses: dict[str, object]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, str, object]] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _respond(self, method: str, url: str, payload=None):
        self.calls.append((method, url, payload))
        for fragment, response in self.responses.items():
            if fragment in url:
                if isinstance(response, Exception):
                    raise response
                return response
        return FakeResponse({})

    def get(self, url: str, timeout=None):
        return self._respond("GET", url)

    def post(self, url: str, json=None, timeout=None):
        return self._respond("POST", url, json)


@pytest.fixture
def patch_client(monkeypatch):
    import openeval_cli.main as cli_main

    def _install(responses: dict[str, object]) -> FakeClient:
        client = FakeClient(responses)
        monkeypatch.setattr(cli_main.httpx, "Client", lambda **kw: client)
        return client

    return _install


class TestModelsCommand:
    def test_lists_loaded_marker(self, patch_client, capsys):
        patch_client(
            {
                "/v1/models": FakeResponse(
                    {
                        "data": [
                            {"id": "Qwen3-4B", "loaded": True},
                            {"id": "Other-7B", "loaded": False},
                        ]
                    }
                )
            }
        )
        from openeval_cli.main import main

        assert main(["models"]) == 0
        out = capsys.readouterr().out
        assert "* Qwen3-4B" in out
        assert "  Other-7B" in out

    def test_json_output(self, patch_client, capsys):
        patch_client({"/v1/models": FakeResponse({"data": [{"id": "m", "loaded": True}]})})
        from openeval_cli.main import main

        assert main(["models", "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == [{"id": "m", "loaded": True}]

    def test_empty_list(self, patch_client, capsys):
        patch_client({"/v1/models": FakeResponse({"data": []})})
        from openeval_cli.main import main

        assert main(["models"]) == 0
        assert "未发现任何模型" in capsys.readouterr().out

    def test_unreachable_service_returns_one(self, patch_client, capsys):
        patch_client({"/v1/models": RuntimeError("connection refused")})
        from openeval_cli.main import main

        assert main(["models"]) == 1
        assert "错误" in capsys.readouterr().err


class TestChatCommand:
    def test_sends_prompt_and_prints_answer(self, patch_client, capsys):
        patch_client(
            {
                "/health": FakeResponse({"status": "ok", "model": "Qwen3-4B"}),
                "/v1/chat/completions": FakeResponse(
                    {
                        "model": "Qwen3-4B",
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "你好"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"total_tokens": 12},
                    }
                ),
            }
        )
        from openeval_cli.main import main

        assert main(["chat", "你好"]) == 0
        captured = capsys.readouterr()
        assert "你好" in captured.out
        assert "tokens=12" in captured.err

    def test_params_are_forwarded(self, patch_client):
        client = patch_client(
            {
                "/health": FakeResponse({"status": "ok", "model": "m"}),
                "/v1/chat/completions": FakeResponse({"choices": [], "usage": {}}),
            }
        )
        from openeval_cli.main import main

        main(["chat", "hi", "-n", "256", "-t", "0.5", "--no-thinking"])
        body = next(c[2] for c in client.calls if c[0] == "POST")
        assert body["max_tokens"] == 256
        assert body["temperature"] == 0.5
        assert body["enable_thinking"] is False

    def test_requires_loaded_model(self, patch_client, capsys):
        patch_client({"/health": FakeResponse({"status": "ok"})})
        from openeval_cli.main import main

        assert main(["chat", "hi"]) == 1
        assert "尚未加载模型" in capsys.readouterr().err


class TestLogsCommand:
    def test_reads_local_log_file(self, patch_client, tmp_path, capsys, monkeypatch):
        log_file = tmp_path / "llm_server.log"
        log_file.write_text(
            "2026-01-01 10:00:00 | INFO     | svc | up\n"
            "2026-01-01 10:00:01 | ERROR    | svc | boom\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("openeval_cli.main.log_path_for", lambda key: log_file)

        from openeval_cli.main import main

        assert main(["logs", "-s", "llm"]) == 0
        assert "boom" in capsys.readouterr().out

    def test_level_filter(self, patch_client, tmp_path, capsys, monkeypatch):
        log_file = tmp_path / "llm_server.log"
        log_file.write_text(
            "2026-01-01 10:00:00 | INFO     | svc | up\n"
            "2026-01-01 10:00:01 | ERROR    | svc | boom\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("openeval_cli.main.log_path_for", lambda key: log_file)

        from openeval_cli.main import main

        assert main(["logs", "-s", "llm", "-l", "ERROR"]) == 0
        captured = capsys.readouterr()
        assert "boom" in captured.out
        assert "up" not in captured.out

    def test_empty_file_message(self, patch_client, tmp_path, capsys, monkeypatch):
        log_file = tmp_path / "llm_server.log"
        log_file.write_text("", encoding="utf-8")
        monkeypatch.setattr("openeval_cli.main.log_path_for", lambda key: log_file)

        from openeval_cli.main import main

        assert main(["logs", "-s", "llm"]) == 0
        assert "日志为空" in capsys.readouterr().out

    def test_webui_goes_through_api(self, patch_client, capsys):
        client = patch_client({"/api/models/logs": FakeResponse("webui log line")})
        from openeval_cli.main import main

        assert main(["logs", "-s", "webui"]) == 0
        assert "webui log line" in capsys.readouterr().out
        assert any(SERVICES["webui"].base_url in url for _, url, _ in client.calls)


class TestStatusCommand:
    def test_reports_mixed_availability(self, patch_client, capsys):
        patch_client(
            {
                "20080": FakeResponse({"status": "ok"}),
                "20001": FakeResponse({"status": "ok", "model": "Qwen3-4B", "ready": True}),
                "20002": RuntimeError("connection refused"),
            }
        )
        from openeval_cli.main import main

        assert main(["status"]) == 0
        out = capsys.readouterr().out
        assert "model=Qwen3-4B" in out
        assert "ready=True" in out
        assert "不可用" in out

    def test_all_down_is_failure(self, patch_client):
        patch_client({":": RuntimeError("connection refused")})
        from openeval_cli.main import main

        assert main(["status"]) == 1


class TestParser:
    def test_unknown_service_is_rejected(self):
        from openeval_cli.main import _build_parser

        with pytest.raises(SystemExit):
            _build_parser().parse_args(["logs", "-s", "nope"])

    def test_command_is_required(self):
        from openeval_cli.main import _build_parser

        with pytest.raises(SystemExit):
            _build_parser().parse_args([])

    def test_defaults(self):
        from openeval_cli.main import _build_parser

        args = _build_parser().parse_args(["logs"])
        assert args.service == "llm"
        assert args.lines == 100
        assert args.level == ""

    def test_chat_defaults_thinking_on(self):
        from openeval_cli.main import _build_parser

        args = _build_parser().parse_args(["chat", "hi"])
        assert args.prompt == "hi"
        assert args.thinking is True
        assert args.max_tokens is None

    def test_no_thinking_flag_disables_thinking(self):
        from openeval_cli.main import _build_parser

        args = _build_parser().parse_args(["chat", "hi", "--no-thinking"])
        assert args.thinking is False
