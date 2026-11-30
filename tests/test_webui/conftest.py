from unittest.mock import AsyncMock, patch

import pytest

_task_service_mock = AsyncMock()
_eval_service_mock = AsyncMock()
_eval_tasks_mock = AsyncMock()
_model_service_mock = AsyncMock()
_report_service_mock = AsyncMock()

_patches = [
    patch("webui.routers.tasks.service", _task_service_mock),
    patch("webui.routers.evaluators.service", _eval_service_mock),
    # evaluators router 复用 TaskService 暴露数据集/指标/模板清单
    patch("webui.routers.evaluators.tasks", _eval_tasks_mock),
    patch("webui.routers.models.service", _model_service_mock),
    patch("webui.routers.reports.service", _report_service_mock),
]
for _p in _patches:
    _p.start()


@pytest.fixture(autouse=True)
def _reset_mocks(tmp_path, monkeypatch):
    from webui.config import settings
    monkeypatch.setattr(settings, "auth_db", str(tmp_path / "webui-auth.sqlite"))
    _task_service_mock.reset_mock()
    _eval_service_mock.reset_mock()
    _eval_tasks_mock.reset_mock()
    _model_service_mock.reset_mock()
    _report_service_mock.reset_mock()


@pytest.fixture
def task_mock():
    return _task_service_mock


@pytest.fixture
def eval_mock():
    return _eval_service_mock


@pytest.fixture
def eval_tasks_mock():
    return _eval_tasks_mock


@pytest.fixture
def model_mock():
    return _model_service_mock


@pytest.fixture
def report_mock():
    return _report_service_mock


@pytest.fixture
def client(tmp_path, monkeypatch):
    from webui.config import settings
    from webui.server import create_app
    monkeypatch.setattr(settings, "task_center_path", str(tmp_path / "task-center.db"))

    app = create_app()
    from fastapi.testclient import TestClient

    with TestClient(app) as c:
        yield c
