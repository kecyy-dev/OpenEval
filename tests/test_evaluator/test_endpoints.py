"""evaluator HTTP 端点测试。

lifespan 注入的是FakeLlmClient，因此这些用例不触网、不加载模型。
"""

from __future__ import annotations

import json

import pytest


def create_payload(**overrides):
    payload = {"name": "t1", "model_id": "Qwen3-4B", "dataset_id": "ds"}
    payload.update(overrides)
    return payload


def create_task(client, **overrides) -> dict:
    resp = client.post("/tasks", json=create_payload(**overrides))
    assert resp.status_code == 201, resp.text
    return resp.json()


def run_task(client, task_id: str) -> dict:
    resp = client.post(f"/tasks/{task_id}/run")
    assert resp.status_code == 202, resp.text
    return resp.json()


def wait_until(client, task_id: str, predicate, timeout: float = 5.0) -> dict:
    """轮询任务直到 ``predicate(task_json)`` 成立。"""
    import time

    deadline = time.monotonic() + timeout
    data: dict = {}
    while time.monotonic() < deadline:
        data = client.get(f"/tasks/{task_id}").json()
        if predicate(data["task"]):
            return data
        time.sleep(0.02)
    raise AssertionError(f"任务 {task_id} 未在 {timeout}s 内达到预期状态，最后状态：{data}")


# ── 基础端点 ──────────────────────────────────────────────


class TestHealth:
    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "service": "evaluator"}


class TestInfo:
    def test_info(self, client):
        resp = client.get("/info")
        assert resp.status_code == 200
        data = resp.json()
        assert data["service"] == "evaluator"
        assert data["version"] == "0.2.0"

    def test_info_includes_runner_snapshot(self, client):
        data = client.get("/info").json()
        assert data["runner"]["running"] is True
        assert data["runner"]["active"] == []
        assert "dataset_dir" in data


class TestLogs:
    def test_startup_writes_to_log_file(self, client, log_file):
        assert "Evaluator server ready" in log_file.read_text(encoding="utf-8")

    def test_logs_missing_file_returns_empty(self, client, tmp_path):
        from evaluator.config import settings

        settings.log_file = str(tmp_path / "missing.log")
        resp = client.get("/logs")
        assert resp.status_code == 200
        assert resp.json() == ""

    def test_logs_with_content(self, client, write_log):
        write_log("line1\nline2\nline3\n")
        resp = client.get("/logs")
        assert resp.status_code == 200
        assert resp.json() == "line1\nline2\nline3"

    def test_logs_empty_file(self, client, write_log):
        write_log("")
        resp = client.get("/logs")
        assert resp.status_code == 200
        assert resp.json() == ""

    def test_logs_tail_param(self, client, write_log):
        write_log("\n".join(f"line{i}" for i in range(20)))
        resp = client.get("/logs?tail=5")
        assert resp.status_code == 200
        assert len(resp.json().splitlines()) == 5

    def test_logs_level_filter(self, client, write_log):
        write_log("INFO: starting\nERROR: failed\nWARNING: warn\nERROR: crashed\n")
        resp = client.get("/logs?level=ERROR")
        assert resp.status_code == 200
        lines = resp.json().splitlines()
        assert lines == ["ERROR: failed", "ERROR: crashed"]

    def test_logs_unknown_level_is_ignored(self, client, write_log):
        write_log("INFO: starting\nERROR: failed\n")
        resp = client.get("/logs?level=WARN")
        assert resp.status_code == 200
        assert resp.json() == "INFO: starting\nERROR: failed"

    def test_logs_rejects_out_of_range_tail(self, client, log_file):
        assert client.get("/logs?tail=0").status_code == 422
        assert client.get("/logs?tail=99999").status_code == 422


class TestShutdown:
    def test_shutdown(self, client):
        resp = client.post("/shutdown")
        assert resp.status_code == 200
        assert resp.json() == {"status": "shutting_down"}


# ── 目录类端点 ────────────────────────────────────────────


class TestCatalogEndpoints:
    def test_datasets_lists_available(self, client):
        resp = client.get("/datasets")
        assert resp.status_code == 200
        data = resp.json()
        assert [d["id"] for d in data["datasets"]] == ["ds"]
        assert data["datasets"][0]["sample_count"] == 3
        assert data["dataset_dir"]

    def test_metrics_catalog(self, client):
        data = client.get("/metrics").json()
        names = [m["name"] for m in data["metrics"]]
        assert names == [
            "mapfin_acc",
            "mapfin_choice_match",
            "cosine_sim",
            "exact_match",
            "contains",
            "number_match",
            "norm_exact",
            "token_f1",
            "match_correct",
            "choice_match",
            "weighted_f1",
            "macro_f1",
            "mcc",
        ]
        assert all(m["description"] for m in data["metrics"])
        assert all(m["scope"] in {"sample", "corpus"} for m in data["metrics"])
        assert data["by_scope"]["corpus"] == ["weighted_f1", "macro_f1", "mcc"]
        assert "exact_match" in data["by_scope"]["sample"]
        assert data["aggregation_methods"] == ["first", "mean", "weighted"]

    def test_dataset_profiles_catalog(self, client):
        data = client.get("/dataset-profiles").json()
        ids = {p["id"] for p in data["profiles"]}
        assert ids == {"mapfin_AS", "mapfin_SA", "mapfin_TC", "mapfin_QA", "mapfin_TS"}
        by_id = {p["id"]: p for p in data["profiles"]}
        assert by_id["mapfin_AS"]["kind"] == "classification"
        assert by_id["mapfin_AS"]["task_score_metrics"] == [
            "choice_match",
            "weighted_f1",
            "macro_f1",
            "mcc",
        ]
        assert by_id["mapfin_QA"]["kind"] == "qa"

    def test_datasets_catalog_reports_task_identity(self, client, dataset_dir):
        data = client.get("/datasets").json()
        entry = next(d for d in data["datasets"] if d["id"] == "ds")
        assert entry["profile"] is None
        assert entry["kind"] is None
        assert entry["has_choices"] is False

    def test_datasets_catalog_detects_normalized_dataset(self, client, dataset_dir):
        (dataset_dir / "mapfin_as.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {
                        "id": f"q{i}",
                        "query": "指令",
                        "answer": "A",
                        "choices": ["A", "B"],
                        "gold": 0,
                        "mapfin_task": "mapfin_AS",
                    }
                )
                for i in range(2)
            )
            + "\n",
            encoding="utf-8",
        )
        data = client.get("/datasets").json()
        entry = next(d for d in data["datasets"] if d["id"] == "mapfin_as")
        assert entry["profile"] == "mapfin_AS"
        assert entry["kind"] == "classification"
        assert entry["has_choices"] is True

    def test_prompt_templates_catalog(self, client):
        data = client.get("/prompt-templates").json()
        assert {t["id"] for t in data["templates"]} == {"plain", "qa", "cot"}
        assert data["allowed_fields"] == ["question"]


# ── 建任务 ────────────────────────────────────────────────


class TestCreateTask:
    def test_create_returns_201_with_defaults(self, client):
        task = create_task(client)
        assert task["status"] == "pending"
        assert task["progress"] == 0.0
        assert task["total"] == -1
        assert task["metrics"] == ["exact_match"]
        assert task["score_aggregation"] == {"method": "mean"}
        assert task["prompt_template"] == "{question}"
        assert task["enable_thinking"] is True

    def test_id_is_hex_without_dashes(self, client):
        """前端按后端 uuid4().hex 生成链接，带横线会 404。"""
        task = create_task(client)
        assert "-" not in task["id"]
        assert len(task["id"]) == 32

    def test_eval_config_is_frozen(self, client):
        task = create_task(
            client,
            prompt_template="答：{question}",
            metrics=["exact_match", "number_match"],
            score_aggregation={"method": "weighted", "weights": {"exact_match": 0.6}},
            max_tokens=256,
            temperature=0.3,
            top_p=0.85,
            enable_thinking=False,
        )
        assert task["prompt_template"] == "答：{question}"
        assert task["metrics"] == ["exact_match", "number_match"]
        assert task["score_aggregation"]["method"] == "weighted"
        assert task["max_tokens"] == 256
        assert task["temperature"] == 0.3
        assert task["top_p"] == 0.85
        assert task["enable_thinking"] is False

    def test_empty_template_becomes_plain(self, client):
        assert create_task(client, prompt_template="")["prompt_template"] == "{question}"

    def test_duplicate_metrics_are_deduped(self, client):
        task = create_task(client, metrics=["exact_match", "exact_match"])
        assert task["metrics"] == ["exact_match"]

    @pytest.mark.parametrize(
        "overrides",
        [
            {"dataset_id": "nope"},
            {"dataset_id": "../secret"},
            {"metrics": ["bleu"]},
            {"metrics": []},
            {"metrics": ["weighted_f1"]},
            {"prompt_template": "{answer}"},
            {"prompt_template": "常量"},
            {"task_profile": "mapfin_XX"},
            {"score_aggregation": {"method": "median"}},
            {"score_aggregation": {"method": "weighted"}},
            {"score_aggregation": {"method": "mean", "weights": {"exact_match": 1.0}}},
        ],
    )
    def test_invalid_input_is_422(self, client, overrides):
        assert client.post("/tasks", json=create_payload(**overrides)).status_code == 422

    def test_task_profile_is_frozen_into_task(self, client):
        response = client.post("/tasks", json=create_payload(task_profile="mapfin_AS"))
        assert response.status_code == 201
        assert response.json()["task_profile"] == "mapfin_AS"

    def test_task_profile_defaults_to_empty(self, client):
        assert client.post("/tasks", json=create_payload()).json()["task_profile"] == ""

    @pytest.mark.parametrize(
        "overrides",
        [
            {"name": ""},
            {"model_id": ""},
            {"dataset_id": ""},
            {"max_tokens": 0},
            {"temperature": -1},
            {"top_p": 0},
            {"top_p": 1.5},
        ],
    )
    def test_schema_violations_are_422(self, client, overrides):
        assert client.post("/tasks", json=create_payload(**overrides)).status_code == 422

    def test_missing_body_is_422(self, client):
        assert client.post("/tasks", json={}).status_code == 422


# ── 任务列表与详情 ────────────────────────────────────────


class TestListTasks:
    def test_empty_list(self, client):
        data = client.get("/tasks").json()
        assert data["tasks"] == []
        assert data["total"] == 0
        assert data["summary"]["pending"] == 0

    def test_created_task_appears(self, client):
        task = create_task(client)
        data = client.get("/tasks").json()
        assert [t["id"] for t in data["tasks"]] == [task["id"]]
        assert data["summary"]["pending"] == 1
        assert data["active"] == []

    def test_status_filter(self, client):
        keep = create_task(client, name="keep")
        create_task(client, name="drop")
        client.post(f"/tasks/{keep['id']}/run")
        wait_until(client, keep["id"], lambda t: t["status"] == "completed")

        running = client.get("/tasks?status=completed").json()
        assert [t["id"] for t in running["tasks"]] == [keep["id"]]
        assert running["summary"]["completed"] == 1
        assert running["summary"]["pending"] == 1

    def test_invalid_status_filter_is_422(self, client):
        assert client.get("/tasks?status=bogus").status_code == 422

    def test_pagination_bounds(self, client):
        assert client.get("/tasks?limit=0").status_code == 422
        assert client.get("/tasks?limit=1001").status_code == 422
        assert client.get("/tasks?offset=-1").status_code == 422

    def test_limit_and_offset(self, client):
        for i in range(5):
            create_task(client, name=f"t{i}")
        page = client.get("/tasks?limit=2&offset=1").json()
        assert len(page["tasks"]) == 2
        assert page["total"] == 5


class TestTaskDetail:
    def test_detail_includes_report_and_counts(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")

        data = client.get(f"/tasks/{task['id']}").json()
        assert data["task"]["progress"] == 100.0
        assert data["report"]["n_scored"] == 3
        assert data["result_counts"] == {"done": 3}
        assert data["active"] is False

    def test_detail_of_missing_task_is_404(self, client):
        assert client.get("/tasks/nope").status_code == 404

    def test_progress_is_percentage_not_ratio(self, client):
        """前端直接把 progress 拼进 width:X%，必须已是 0~100。"""
        task = create_task(client)
        data = client.get(f"/tasks/{task['id']}").json()
        assert 0.0 <= data["task"]["progress"] <= 100.0


# ── 运行 ──────────────────────────────────────────────────


class TestRunTask:
    def test_run_returns_202_and_completes(self, client):
        task = create_task(client, metrics=["exact_match"])
        body = run_task(client, task["id"])
        assert body["queued"] is True
        assert body["task_id"] == task["id"]

        data = wait_until(client, task["id"], lambda t: t["status"] == "completed")
        assert data["task"]["total"] == 3
        assert data["report"]["final"]["score"] == 1.0

    def test_run_is_idempotent_while_active(self, client):
        task = create_task(client)
        first = run_task(client, task["id"])
        second = run_task(client, task["id"])
        assert first["queued"] is True
        assert second["queued"] is False

    def test_completed_task_cannot_rerun_is_409(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")
        resp = client.post(f"/tasks/{task['id']}/run")
        assert resp.status_code == 409
        assert "不可运行" in resp.json()["detail"]

    def test_run_missing_task_is_404(self, client):
        assert client.post("/tasks/nope/run").status_code == 404

    def test_model_mismatch_fails_task_with_readable_error(self, client):
        task = create_task(client, model_id="some-other-model")
        run_task(client, task["id"])
        data = wait_until(client, task["id"], lambda t: t["status"] == "failed")
        assert "模型不匹配" in data["task"]["error"]

    def test_prompt_reaches_the_model(self, client, fake_llm):
        task = create_task(client, prompt_template="问：{question}")
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")
        assert fake_llm.calls[0]["messages"] == [{"role": "user", "content": "问：1+1=?"}]


# ── 取消与删除 ────────────────────────────────────────────


class TestCancelTask:
    def test_cancel_unknown_task_is_404(self, client):
        assert client.post("/tasks/nope/cancel").status_code == 404

    def test_cancel_pending_task_works(self, client):
        """前端对 pending 显示取消按钮，故必须真能取消。"""
        task = create_task(client)
        resp = client.post(f"/tasks/{task['id']}/cancel")
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is True
        assert client.get(f"/tasks/{task['id']}").json()["task"]["status"] == "cancelled"

    def test_cancel_completed_task_reports_false(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")
        resp = client.post(f"/tasks/{task['id']}/cancel")
        assert resp.json()["cancelled"] is False

    def test_cancel_failed_task_reports_false(self, client):
        task = create_task(client, model_id="some-other-model")
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "failed")
        resp = client.post(f"/tasks/{task['id']}/cancel")
        assert resp.json()["cancelled"] is False
        assert client.get(f"/tasks/{task['id']}").json()["task"]["status"] == "failed"

    def test_cancel_running_task(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        resp = client.post(f"/tasks/{task['id']}/cancel")
        assert resp.status_code == 200
        assert "cancelled" in resp.json()


class TestDeleteTask:
    def test_delete_removes_task(self, client):
        task = create_task(client)
        resp = client.delete(f"/tasks/{task['id']}")
        assert resp.status_code == 200
        assert resp.json() == {"deleted": task["id"]}
        assert client.get(f"/tasks/{task['id']}").status_code == 404

    def test_delete_missing_is_404(self, client):
        assert client.delete("/tasks/nope").status_code == 404

    def test_delete_cascades_results(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")
        client.delete(f"/tasks/{task['id']}")
        assert client.get(f"/reports/{task['id']}").status_code == 404

    def test_delete_active_task_is_409(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        resp = client.delete(f"/tasks/{task['id']}")
        assert resp.status_code == 409
        assert "先取消" in resp.json()["detail"]


# ── 结果与事件 ────────────────────────────────────────────


class TestResults:
    def test_empty_results_for_new_task(self, client):
        task = create_task(client)
        data = client.get(f"/tasks/{task['id']}/results").json()
        assert data["results"] == []
        assert data["total"] == 0

    def test_results_include_scores(self, client):
        task = create_task(client, metrics=["exact_match", "contains"])
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")

        data = client.get(f"/tasks/{task['id']}/results").json()
        assert data["total"] == 3
        first = data["results"][0]
        assert first["idx"] == 0
        assert first["status"] == "done"
        assert first["scores"] == {"exact_match": 1.0, "contains": 1.0}
        assert first["score"] == 1.0
        assert first["output"] == "2"

    def test_results_pagination(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")
        page = client.get(f"/tasks/{task['id']}/results?limit=2&offset=1").json()
        assert [r["idx"] for r in page["results"]] == [1, 2]

    def test_results_of_missing_task_is_404(self, client):
        assert client.get("/tasks/nope/results").status_code == 404


class TestEvents:
    def test_event_timeline(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")

        data = client.get(f"/tasks/{task['id']}/events").json()
        kinds = [e["kind"] for e in data["events"]]
        assert kinds[0] == "created"
        assert kinds[1] == "started"
        assert kinds.count("sample_done") == 3
        assert kinds[-1] == "completed"

    def test_event_detail_is_parsed_json(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")
        events = client.get(f"/tasks/{task['id']}/events").json()["events"]
        sample = next(e for e in events if e["kind"] == "sample_done")
        assert set(sample["detail"]) == {"idx", "score"}

    def test_events_of_missing_task_is_404(self, client):
        assert client.get("/tasks/nope/events").status_code == 404


# ── 报告 ──────────────────────────────────────────────────


class TestReports:
    def test_report_download_contains_outputs_scores_configuration_and_performance(self, client):
        import io
        import zipfile

        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")
        response = client.get(f"/reports/{task['id']}/download")
        assert response.status_code == 200
        assert "attachment" in response.headers["content-disposition"]
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            expected = {"report.json", "configuration.json", "results.json", "predictions.jsonl"}
            assert expected <= set(archive.namelist())
            rows = json.loads(archive.read("results.json"))
            assert len(rows) == 3 and rows[0]["generation"]["generation_seconds"] >= 0
            assert "prediction" in rows[0] and "scores" in rows[0]
            report = json.loads(archive.read("report.json"))
            assert report["metrics"]["performance"]["measured_samples"] == 3

    def test_choice_metric_test_uses_reference_instead_of_stale_gold(self, client):
        body = {"name": "mapfin_choice_match", "code":
                'def score(prediction, reference, sample):\n'
                '    return float(sample["metadata"]["gold"] == 1)\n',
                "prediction": "B", "reference": "B",
                "sample": {"metadata": {"choices": ["A", "B"], "gold": 0}}}
        response = client.post("/metric-scripts/test", json=body)
        assert response.status_code == 200 and response.json()["score"] == 1
        body["reference"] = "C"
        assert client.post("/metric-scripts/test", json=body).status_code == 400

    def test_list_empty(self, client):
        assert client.get("/reports").json()["reports"] == []

    def test_report_after_completion(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")

        listed = client.get("/reports").json()["reports"]
        assert [r["task_id"] for r in listed] == [task["id"]]
        detail = client.get(f"/reports/{task['id']}").json()
        assert detail["task_name"] == task["name"]
        assert detail["metrics"]["n_scored"] == 3

    def test_report_of_unfinished_task_is_404(self, client):
        task = create_task(client)
        assert client.get(f"/reports/{task['id']}").status_code == 404
        assert "还没有报告" in client.get(f"/reports/{task['id']}").json()["detail"]

    def test_report_of_missing_task_is_404(self, client):
        assert client.get("/reports/nope").status_code == 404

    def test_rebuild_report_is_idempotent(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")

        first = client.post(f"/tasks/{task['id']}/report").json()["metrics"]
        second = client.post(f"/tasks/{task['id']}/report").json()["metrics"]
        assert first["final"] == second["final"]

    def test_rebuild_report_after_results_change(self, client):
        task = create_task(client)
        run_task(client, task["id"])
        wait_until(client, task["id"], lambda t: t["status"] == "completed")

        before = client.get(f"/reports/{task['id']}").json()["metrics"]
        after = client.post(f"/tasks/{task['id']}/report").json()["metrics"]
        assert after["final"] == before["final"]
        assert after["n_scored"] == 3


# ── 断点续评 ──────────────────────────────────────────────


class TestResume:
    def test_failed_task_resumes_after_dataset_is_fixed(self, client, app):
        """完整的"失败 -> 修数据 -> 续评 -> 出报告"闭环，全程只走公开 API。

        用损坏的数据集把任务打成 ``failed``（真实代码路径），修好后重跑。
        这比直接改库构造状态更可信，也不依赖状态机里不存在的边。
        """
        from pathlib import Path

        dataset_dir = Path(app.state.dataset_dir)
        broken = dataset_dir / "broken.jsonl"
        broken.write_text("{ 这不是合法 JSON\n", encoding="utf-8")

        task = create_task(client, dataset_id="broken", name="续评测试")
        run_task(client, task["id"])
        failed = wait_until(client, task["id"], lambda t: t["status"] == "failed")
        assert "非法 JSON" in failed["task"]["error"]
        assert client.get(f"/reports/{task['id']}").status_code == 404

        broken.write_text(
            "\n".join(
                json.dumps(row, ensure_ascii=False)
                for row in ({"question": "1+1=?", "answer": "2"},)
            )
            + "\n",
            encoding="utf-8",
        )

        assert client.post(f"/tasks/{task['id']}/run").status_code == 202
        wait_until(client, task["id"], lambda t: t["status"] == "completed")
        report = client.get(f"/reports/{task['id']}").json()
        assert report["metrics"]["n_scored"] == 1

        kinds = [
            e["kind"] for e in client.get(f"/tasks/{task['id']}/events").json()["events"]
        ]
        assert "resumed" in kinds, "第二次运行应记resumed 事件"
