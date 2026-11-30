from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from llm_server.engines.base import EngineResult


@pytest.fixture(autouse=True)
def isolated_public_api_db(tmp_path, monkeypatch):
    from llm_server.config import settings

    monkeypatch.setattr(settings, "public_api_db", str(tmp_path / "public-api.sqlite"))


@pytest.fixture
def mock_engine():
    engine = MagicMock()
    engine.model_name = "test-model"
    engine.provider = "test-provider"
    engine.info = {
        "provider": "test-provider",
        "model_name": "test-model",
        "model_path": "/tmp/test-model",
        "engine": "mock",
        "device": "cpu",
    }
    engine.generate.return_value = EngineResult(
        text="Hello, I am a test model.",
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        finish_reason="stop",
    )
    return engine


def _build_app(mock_engine, tmp_path):
    log_file = tmp_path / "server.log"
    from llm_server.config import settings

    settings.log_file = str(log_file)

    from llm_server.engines import _available_models
    _available_models.clear()

    with patch("llm_server.server.init_model_registry"):
        from llm_server.server import create_app

        app = create_app(initial_engine=mock_engine)
        return app


@pytest.fixture
def app(mock_engine, tmp_path):
    return _build_app(mock_engine, tmp_path)


@pytest.fixture
def client(app):
    with TestClient(app) as c:
        yield c


@pytest.fixture
def failure_mock_engine():
    engine = MagicMock()
    engine.model_name = "test-model"
    engine.provider = "test-provider"
    engine.info = {
        "provider": "test-provider",
        "model_name": "test-model",
        "model_path": "/tmp/test-model",
        "engine": "mock",
        "device": "cpu",
    }
    engine.generate.side_effect = RuntimeError("Model failure")
    return engine


@pytest.fixture
def failure_app(failure_mock_engine, tmp_path):
    return _build_app(failure_mock_engine, tmp_path)


@pytest.fixture
def failure_client(failure_app):
    with TestClient(failure_app) as c:
        yield c


def _build_noop_app(tmp_path):
    log_file = tmp_path / "server.log"
    from llm_server.config import settings

    settings.log_file = str(log_file)

    from llm_server.engines import _available_models
    _available_models.clear()

    with patch("llm_server.server.init_model_registry"):
        from llm_server.server import create_app

        app = create_app()
        return app


@pytest.fixture
def noop_app(tmp_path):
    return _build_noop_app(tmp_path)


@pytest.fixture
def noop_client(noop_app):
    with TestClient(noop_app) as c:
        yield c
