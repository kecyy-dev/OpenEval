"""``TaskService`` / ``ReportService`` 的代理行为测试。

不引入 respx：用 ``httpx.MockTransport`` 冒充 evaluator，覆盖四类响应 ——
200、4xx/5xx（取 detail）、连接失败、出参形状稳定性。
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from webui.config import settings
from webui.services import report_service as report_module
from webui.services import task_service as task_module
from webui.services.report_service import ReportService
from webui.services.task_service import TaskService


class Route:
    """一条预设响应。``body`` 是 JSON 负载；``raise_error`` 模拟传输层失败。"""

    def __init__(
        self,
        status_code: int = 200,
        body: Any = None,
        text: str | None = None,
        raise_error: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self.body = body
        self.text = text
        self.raise_error = raise_error
        self.calls: list[httpx.Request] = []

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.raise_error is not None:
            raise self.raise_error
        if self.text is not None:
            return httpx.Response(self.status_code, text=self.text)
        return httpx.Response(self.status_code, json=self.body)


class FakeEvaluator:
    """按 ``(method, path)`` 注册响应，并把两个 service 模块的 HTTP 客户端换成替身。"""

    def __init__(self) -> None:
        self._routes: dict[tuple[str, str], Route] = {}

    def on(
        self,
        method: str,
        path: str,
        *,
        status_code: int = 200,
        json: Any = None,
        text: str | None = None,
        raise_error: Exception | None = None,
    ) -> Route:
        route = Route(status_code, json, text, raise_error)
        self._routes[(method.upper(), path)] = route
        return route

    def unreachable(self, method: str, path: str) -> Route:
        return self.on(method, path, raise_error=httpx.ConnectError("refused"))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        key = (request.method.upper(), request.url.path)
        route = self._routes.get(key)
        if route is None:
            return httpx.Response(404, json={"detail": f"未注册 {key}"})
        return route.respond(request)

    def install(self, monkeypatch) -> None:
        # 必须先抓住原始类：monkeypatch 改的是 httpx 模块的属性，
        # 若在 factory 里再引用 httpx.AsyncClient 就会自我递归。
        real_client_cls = httpx.AsyncClient

        def factory(*_args, **_kwargs) -> httpx.AsyncClient:
            return real_client_cls(transport=httpx.MockTransport(self._handle))

        monkeypatch.setattr(task_module.httpx, "AsyncClient", factory)
        monkeypatch.setattr(report_module.httpx, "AsyncClient", factory)


@pytest.fixture(autouse=True)
def evaluator(monkeypatch) -> Iterator[FakeEvaluator]:
    fake = FakeEvaluator()
    monkeypatch.setattr(settings, "evaluator_endpoint", "http://evaluator.test", raising=False)
    monkeypatch.setattr(TaskService, "_endpoint", "http://evaluator.test", raising=False)
    monkeypatch.setattr(ReportService, "_endpoint", "http://evaluator.test", raising=False)
    fake.install(monkeypatch)
    yield fake


@pytest.fixture
def tasks() -> TaskService:
    return TaskService()


@pytest.fixture
def reports() -> ReportService:
    return ReportService()


class TestTaskServiceSuccess:
    async def test_list_tasks_returns_envelope(self, tasks, evaluator) -> None:
        evaluator.on(
            "GET",
            "/tasks",
            json={"tasks": [{"id": "1"}], "summary": {"pending": 1}, "total": 1, "active": []},
        )
        result = await tasks.list_tasks()
        assert result["tasks"] == [{"id": "1"}]
        assert result["total"] == 1

    async def test_list_tasks_sends_filters(self, tasks, evaluator) -> None:
        route = evaluator.on("GET", "/tasks", json={"tasks": []})
        await tasks.list_tasks(status="running", limit=10, offset=5)
        params = route.calls[0].url.params
        assert params["status"] == "running"
        assert params["limit"] == "10"
        assert params["offset"] == "5"

    async def test_list_tasks_omits_blank_status(self, tasks, evaluator) -> None:
        route = evaluator.on("GET", "/tasks", json={"tasks": []})
        await tasks.list_tasks()
        assert "status" not in route.calls[0].url.params

    async def test_get_task(self, tasks, evaluator) -> None:
        evaluator.on("GET", "/tasks/1", json={"task": {"id": "1"}, "report": None})
        assert (await tasks.get_task("1"))["task"]["id"] == "1"

    async def test_create_task_posts_json(self, tasks, evaluator) -> None:
        route = evaluator.on("POST", "/tasks", status_code=201, json={"id": "abc"})
        assert (await tasks.create_task({"name": "t"}))["id"] == "abc"
        assert route.calls[0].content == b'{"name":"t"}'

    async def test_run_task(self, tasks, evaluator) -> None:
        evaluator.on("POST", "/tasks/1/run", status_code=202, json={"queued": True})
        assert (await tasks.run_task("1"))["queued"] is True

    async def test_cancel_task(self, tasks, evaluator) -> None:
        evaluator.on("POST", "/tasks/1/cancel", json={"cancelled": True})
        assert (await tasks.cancel_task("1"))["cancelled"] is True

    async def test_delete_task(self, tasks, evaluator) -> None:
        evaluator.on("DELETE", "/tasks/1", json={"deleted": "1"})
        assert (await tasks.delete_task("1"))["deleted"] == "1"

    async def test_task_results(self, tasks, evaluator) -> None:
        evaluator.on(
            "GET", "/tasks/1/results", json={"results": [{"idx": 0}], "counts": {"done": 1}}
        )
        assert (await tasks.task_results("1"))["counts"] == {"done": 1}

    async def test_task_events(self, tasks, evaluator) -> None:
        evaluator.on("GET", "/tasks/1/events", json={"events": [{"kind": "created"}]})
        assert (await tasks.task_events("1"))["events"][0]["kind"] == "created"

    async def test_rebuild_report(self, tasks, evaluator) -> None:
        evaluator.on("POST", "/tasks/1/report", json={"metrics": {"n_scored": 3}})
        assert (await tasks.rebuild_report("1"))["metrics"]["n_scored"] == 3

    async def test_catalog_endpoints(self, tasks, evaluator) -> None:
        evaluator.on("GET", "/datasets", json={"datasets": [{"id": "ds"}]})
        evaluator.on("GET", "/metrics", json={"metrics": [{"name": "exact_match"}]})
        evaluator.on("GET", "/prompt-templates", json={"templates": []})

        assert (await tasks.datasets())["datasets"][0]["id"] == "ds"
        assert (await tasks.metrics())["metrics"][0]["name"] == "exact_match"
        assert (await tasks.prompt_templates())["templates"] == []


class TestTaskServiceDegradation:
    async def test_http_error_detail_is_forwarded(self, tasks, evaluator) -> None:
        evaluator.on("GET", "/tasks/1", status_code=404, json={"detail": "任务不存在：1"})
        assert (await tasks.get_task("1"))["error"] == "任务不存在：1"

    async def test_conflict_detail_is_forwarded(self, tasks, evaluator) -> None:
        evaluator.on(
            "POST", "/tasks/1/run", status_code=409, json={"detail": "当前状态 completed 不可运行"}
        )
        assert "不可运行" in (await tasks.run_task("1"))["error"]

    async def test_non_json_error_body(self, tasks, evaluator) -> None:
        evaluator.on("GET", "/tasks/1", status_code=500, text="<html>500</html>")
        assert "error" in await tasks.get_task("1")

    async def test_connection_failure(self, tasks, evaluator) -> None:
        evaluator.unreachable("GET", "/tasks")
        assert "无法连接评测服务" in (await tasks.list_tasks())["error"]

    async def test_list_shape_is_stable_on_failure(self, tasks, evaluator) -> None:
        """失败时也要能解出 tasks/summary/total，前端不必写两套解析。"""
        evaluator.unreachable("GET", "/tasks")
        result = await tasks.list_tasks()
        assert result["tasks"] == []
        assert result["summary"] == {}
        assert result["total"] == 0
        assert result["active"] == []

    async def test_results_shape_is_stable_on_failure(self, tasks, evaluator) -> None:
        evaluator.on("GET", "/tasks/1/results", status_code=404, json={"detail": "任务不存在：1"})
        result = await tasks.task_results("1")
        assert result["results"] == []
        assert result["counts"] == {}
        assert "1" in result["error"]

    async def test_events_shape_is_stable_on_failure(self, tasks, evaluator) -> None:
        evaluator.unreachable("GET", "/tasks/1/events")
        assert (await tasks.task_events("1"))["events"] == []

    async def test_catalog_shapes_are_stable_on_failure(self, tasks, evaluator) -> None:
        evaluator.unreachable("GET", "/datasets")
        evaluator.unreachable("GET", "/metrics")
        evaluator.unreachable("GET", "/prompt-templates")
        assert (await tasks.datasets())["datasets"] == []
        assert (await tasks.metrics())["metrics"] == []
        assert (await tasks.prompt_templates())["templates"] == []


class TestReportService:
    async def test_list_reports(self, reports, evaluator) -> None:
        evaluator.on("GET", "/reports", json={"reports": [{"task_id": "1"}]})
        assert (await reports.list_reports())["reports"][0]["task_id"] == "1"

    async def test_list_reports_pagination(self, reports, evaluator) -> None:
        route = evaluator.on("GET", "/reports", json={"reports": []})
        await reports.list_reports(limit=10, offset=20)
        params = route.calls[0].url.params
        assert params["limit"] == "10"
        assert params["offset"] == "20"

    async def test_get_report(self, reports, evaluator) -> None:
        evaluator.on("GET", "/reports/1", json={"task_id": "1", "metrics": {"accuracy": 0.9}})
        assert (await reports.get_report("1"))["metrics"]["accuracy"] == 0.9

    async def test_missing_report_forwards_detail(self, reports, evaluator) -> None:
        evaluator.on(
            "GET", "/reports/1", status_code=404, json={"detail": "任务 1 还没有报告"}
        )
        assert "还没有报告" in (await reports.get_report("1"))["error"]

    async def test_list_shape_is_stable_on_failure(self, reports, evaluator) -> None:
        evaluator.unreachable("GET", "/reports")
        result = await reports.list_reports()
        assert result["reports"] == []
        assert "无法连接评测服务" in result["error"]
