"""``/api/reports`` BFF 路由测试。``service`` 由 conftest 替换为 AsyncMock。"""

from __future__ import annotations


def test_list_reports(client, report_mock):
    report_mock.list_reports.return_value = {
        "reports": [{"task_id": "1", "task_name": "report1"}]
    }
    resp = client.get("/api/reports")
    assert resp.status_code == 200
    assert resp.json()["reports"][0]["task_name"] == "report1"


def test_list_reports_passes_pagination(client, report_mock):
    report_mock.list_reports.return_value = {"reports": []}
    client.get("/api/reports?limit=10&offset=20")
    report_mock.list_reports.assert_called_once_with(limit=10, offset=20)


def test_list_reports_empty(client, report_mock):
    report_mock.list_reports.return_value = {"reports": []}
    resp = client.get("/api/reports")
    assert resp.status_code == 200
    assert resp.json() == {"reports": []}


def test_list_reports_forwards_error(client, report_mock):
    report_mock.list_reports.return_value = {"reports": [], "error": "连不上"}
    resp = client.get("/api/reports")
    assert resp.status_code == 200
    assert resp.json()["error"] == "连不上"


def test_list_reports_rejects_bad_pagination(client, report_mock):
    assert client.get("/api/reports?limit=0").status_code == 422
    assert client.get("/api/reports?offset=-1").status_code == 422
    report_mock.list_reports.assert_not_called()


def test_get_report(client, report_mock):
    report_mock.get_report.return_value = {"task_id": "1", "metrics": {"accuracy": 0.95}}
    resp = client.get("/api/reports/1")
    assert resp.status_code == 200
    assert resp.json()["metrics"]["accuracy"] == 0.95
    report_mock.get_report.assert_called_once_with("1")


def test_get_report_missing_is_passed_through(client, report_mock):
    report_mock.get_report.return_value = {"error": "任务 1 还没有报告"}
    resp = client.get("/api/reports/1")
    assert resp.status_code == 200
    assert "还没有报告" in resp.json()["error"]
