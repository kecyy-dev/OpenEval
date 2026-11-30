"""evaluator 仓储层测试。每个用例用独立的 tmp_path 库，不碰真实 data/eval.db。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import aiosqlite
import pytest
from evaluator.db import (
    SCHEMA_VERSION,
    Database,
    DatabaseError,
    SchemaTooNewError,
    connect,
    get_user_version,
    migrate,
)
from evaluator.models import (
    ALLOWED_TRANSITIONS,
    RESUMABLE_STATUSES,
    SETTLED_STATUSES,
    EventKind,
    ResultStatus,
    Task,
    TaskStatus,
    utcnow_iso,
)
from evaluator.repository import (
    IllegalTransitionError,
    Repository,
    RepositoryError,
    TaskNotFoundError,
    ensure_transition,
)

# ── fixtures ────────────────────────────────────────────


@pytest.fixture
async def db(tmp_path: Path):
    database = Database(tmp_path / "eval.db")
    await database.connect()
    yield database
    await database.close()


@pytest.fixture
async def repo(db: Database) -> Repository:
    repository = Repository(db)
    await repository.connect()
    return repository


@pytest.fixture
async def task(repo: Repository) -> Task:
    return await repo.tasks.create(name="t1", model_id="m1", dataset_id="ds1")


# ── 迁移 ─────────────────────────────────────────────────


class TestMigration:
    async def test_fresh_db_gets_schema(self, tmp_path: Path) -> None:
        conn = await connect(tmp_path / "new.db")
        try:
            assert await get_user_version(conn) == SCHEMA_VERSION
        finally:
            await conn.close()

    async def test_migration_is_idempotent(self, tmp_path: Path) -> None:
        path = tmp_path / "idem.db"
        for _ in range(3):
            conn = await connect(path)
            try:
                assert await get_user_version(conn) == SCHEMA_VERSION
            finally:
                await conn.close()

    async def test_all_tables_exist(self, db: Database) -> None:
        cursor = await db.connection().execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
        tables = {r[0] for r in await cursor.fetchall()}
        await cursor.close()
        assert {"task", "task_result", "task_event", "report", "setting"} <= tables

    async def test_newer_schema_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "future.db"
        conn = await connect(path)
        await conn.close()
        raw = sqlite3.connect(str(path))
        raw.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 5}")
        raw.commit()
        raw.close()

        with pytest.raises(SchemaTooNewError, match="高于当前代码"):
            await connect(path)

    async def test_partial_migration_is_resumed(self, tmp_path: Path) -> None:
        """user_version=0 但表已存在时仍应安全执行（幂等 DDL）。"""
        path = tmp_path / "partial.db"
        conn = await connect(path)
        await conn.close()
        raw = sqlite3.connect(str(path))
        raw.execute("PRAGMA user_version = 0")
        raw.commit()
        raw.close()

        conn = await connect(path)
        try:
            assert await get_user_version(conn) == SCHEMA_VERSION
        finally:
            await conn.close()

    async def test_wal_and_foreign_keys_enabled(self, db: Database) -> None:
        cursor = await db.connection().execute("PRAGMA foreign_keys")
        assert (await cursor.fetchone())[0] == 1
        await cursor.close()
        cursor = await db.connection().execute("PRAGMA journal_mode")
        assert (await cursor.fetchone())[0].lower() == "wal"
        await cursor.close()

    async def test_missing_migration_step_raises(self) -> None:
        conn = await aiosqlite.connect(":memory:")
        conn.row_factory = aiosqlite.Row
        import evaluator.db as db_module

        original = dict(db_module.MIGRATIONS)
        db_module.MIGRATIONS.pop(0)
        try:
            with pytest.raises(DatabaseError, match="缺少从版本 0"):
                await migrate(conn)
        finally:
            db_module.MIGRATIONS.clear()
            db_module.MIGRATIONS.update(original)
            await conn.close()


class TestDatabaseLifecycle:
    async def test_connect_is_idempotent(self, tmp_path: Path) -> None:
        database = Database(tmp_path / "x.db")
        first = await database.connect()
        second = await database.connect()
        assert first is second
        await database.close()

    async def test_connection_before_connect_raises(self, tmp_path: Path) -> None:
        database = Database(tmp_path / "y.db")
        with pytest.raises(DatabaseError, match="尚未连接"):
            database.connection()

    async def test_reconnect_after_close(self, tmp_path: Path) -> None:
        database = Database(tmp_path / "z.db")
        await database.connect()
        await database.close()
        assert database.is_connected is False
        await database.connect()
        assert database.is_connected is True
        await database.close()

    async def test_parent_directory_is_created(self, tmp_path: Path) -> None:
        target = tmp_path / "deep" / "nested" / "eval.db"
        async with Database(target):
            assert target.is_file()


# ── 状态机 ───────────────────────────────────────────────


class TestTransitionRules:
    def test_allowed_transitions_cover_all_states(self) -> None:
        assert set(ALLOWED_TRANSITIONS) == set(TaskStatus)

    def test_settled_states_cannot_be_cancelled_again(self) -> None:
        """已结束的状态不再允许取消，只有completed 完全没有出口。"""
        for status in SETTLED_STATUSES:
            assert TaskStatus.CANCELLED not in ALLOWED_TRANSITIONS[status]
        assert ALLOWED_TRANSITIONS[TaskStatus.COMPLETED] == frozenset()

    def test_self_transition_only_allowed_for_running(self) -> None:
        for status in TaskStatus:
            has_self = status in ALLOWED_TRANSITIONS[status]
            assert has_self == (status is TaskStatus.RUNNING)

    def test_resumable_statuses_match_transition_table(self) -> None:
        """每个可续评状态都必须有到 running 的出口，反之亦然。"""
        for status in TaskStatus:
            can_resume = TaskStatus.RUNNING in ALLOWED_TRANSITIONS[status]
            assert can_resume == (status in RESUMABLE_STATUSES)

    @pytest.mark.parametrize(
        ("current", "target"),
        [
            (TaskStatus.PENDING, TaskStatus.RUNNING),
            (TaskStatus.PENDING, TaskStatus.CANCELLED),
            (TaskStatus.RUNNING, TaskStatus.RUNNING),
            (TaskStatus.RUNNING, TaskStatus.COMPLETED),
            (TaskStatus.RUNNING, TaskStatus.FAILED),
            (TaskStatus.RUNNING, TaskStatus.CANCELLED),
            (TaskStatus.FAILED, TaskStatus.RUNNING),
            (TaskStatus.CANCELLED, TaskStatus.RUNNING),
        ],
    )
    def test_legal(self, current: TaskStatus, target: TaskStatus) -> None:
        ensure_transition("t", current, target)

    @pytest.mark.parametrize(
        ("current", "target"),
        [
            (TaskStatus.PENDING, TaskStatus.COMPLETED),
            (TaskStatus.PENDING, TaskStatus.FAILED),
            (TaskStatus.PENDING, TaskStatus.PENDING),
            (TaskStatus.RUNNING, TaskStatus.PENDING),
            (TaskStatus.COMPLETED, TaskStatus.RUNNING),
            (TaskStatus.COMPLETED, TaskStatus.FAILED),
            (TaskStatus.COMPLETED, TaskStatus.CANCELLED),
            (TaskStatus.CANCELLED, TaskStatus.CANCELLED),
            (TaskStatus.CANCELLED, TaskStatus.PENDING),
            (TaskStatus.CANCELLED, TaskStatus.COMPLETED),
            (TaskStatus.CANCELLED, TaskStatus.FAILED),
            (TaskStatus.FAILED, TaskStatus.COMPLETED),
            (TaskStatus.FAILED, TaskStatus.CANCELLED),
            (TaskStatus.FAILED, TaskStatus.PENDING),
        ],
    )
    def test_illegal(self, current: TaskStatus, target: TaskStatus) -> None:
        with pytest.raises(IllegalTransitionError):
            ensure_transition("t", current, target)

    def test_error_message_mentions_both_states(self) -> None:
        with pytest.raises(IllegalTransitionError, match="completed"):
            ensure_transition("t1", TaskStatus.PENDING, TaskStatus.COMPLETED)


# ── task CRUD ────────────────────────────────────────────


class TestTaskCrud:
    async def test_create_defaults(self, task: Task) -> None:
        assert task.status is TaskStatus.PENDING
        assert task.backend == "auto"
        assert task.total == -1
        assert task.progress == 0.0
        assert task.started_at is None
        assert task.finished_at is None

    async def test_create_defaults_freeze_eval_config(self, task: Task) -> None:
        """创建时未指定评测参数，应落成与 schema 默认一致的冻结值。"""
        assert task.prompt_template == ""
        assert task.metrics == ("exact_match",)
        assert task.score_aggregation == {"method": "mean"}
        assert task.max_tokens is None
        assert task.temperature is None
        assert task.top_p is None
        assert task.enable_thinking is True

    async def test_create_persists_eval_config(self, repo: Repository) -> None:
        created = await repo.tasks.create(
            name="cfg",
            model_id="m1",
            dataset_id="ds1",
            prompt_template="答：{question}",
            metrics=["exact_match", "number_match"],
            score_aggregation={"method": "weighted", "weights": {"exact_match": 0.7}},
            max_tokens=512,
            temperature=0.2,
            top_p=0.9,
            enable_thinking=False,
        )
        reloaded = await repo.tasks.get(created.id)
        assert reloaded.prompt_template == "答：{question}"
        assert reloaded.metrics == ("exact_match", "number_match")
        assert reloaded.score_aggregation["method"] == "weighted"
        assert reloaded.max_tokens == 512
        assert reloaded.temperature == 0.2
        assert reloaded.top_p == 0.9
        assert reloaded.enable_thinking is False

    async def test_to_public_includes_eval_config(self, repo: Repository) -> None:
        created = await repo.tasks.create(
            name="pub", model_id="m", dataset_id="d", metrics=("contains",)
        )
        public = created.to_public()
        assert public["metrics"] == ["contains"]
        assert public["score_aggregation"] == {"method": "mean"}
        assert public["enable_thinking"] is True

    async def test_ids_by_status(self, repo: Repository, task: Task) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        assert await repo.tasks.ids_by_status(TaskStatus.RUNNING) == [task.id]
        assert await repo.tasks.ids_by_status(TaskStatus.COMPLETED) == []

    async def test_create_records_event(self, repo: Repository, task: Task) -> None:
        events = await repo.tasks.events(task.id)
        assert [e.kind for e in events] == [EventKind.CREATED]

    async def test_get_missing_raises(self, repo: Repository) -> None:
        with pytest.raises(TaskNotFoundError):
            await repo.tasks.get("nope")

    async def test_exists(self, repo: Repository, task: Task) -> None:
        assert await repo.tasks.exists(task.id) is True
        assert await repo.tasks.exists("nope") is False

    async def test_ids_are_unique(self, repo: Repository) -> None:
        a = await repo.tasks.create(name="a", model_id="m", dataset_id="d")
        b = await repo.tasks.create(name="b", model_id="m", dataset_id="d")
        assert a.id != b.id

    async def test_list_filters_by_status(self, repo: Repository) -> None:
        keep = await repo.tasks.create(name="keep", model_id="m", dataset_id="d")
        await repo.tasks.create(name="drop", model_id="m", dataset_id="d")
        await repo.tasks.transition(keep.id, TaskStatus.RUNNING)

        running = await repo.tasks.list(status=TaskStatus.RUNNING)
        assert [t.id for t in running] == [keep.id]
        assert len(await repo.tasks.list()) == 2

    async def test_count(self, repo: Repository, task: Task) -> None:
        await repo.tasks.create(name="x", model_id="m", dataset_id="d")
        assert await repo.tasks.count() == 2
        assert await repo.tasks.count(status=TaskStatus.PENDING) == 2
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        assert await repo.tasks.count(status=TaskStatus.PENDING) == 1

    async def test_set_total(self, repo: Repository, task: Task) -> None:
        await repo.tasks.set_total(task.id, 10)
        assert (await repo.tasks.get(task.id)).total == 10

    async def test_set_total_rejects_negative(self, repo: Repository, task: Task) -> None:
        with pytest.raises(RepositoryError):
            await repo.tasks.set_total(task.id, -2)

    async def test_to_public_scales_progress(self) -> None:
        from dataclasses import replace

        t = Task(
            id="1",
            name="n",
            status=TaskStatus.RUNNING,
            model_id="m",
            dataset_id="d",
            progress=0.5,
        )
        assert t.to_public()["progress"] == 50.0
        assert replace(t, progress=1.0).to_public()["progress"] == 100.0


class TestTransition:
    async def test_running_sets_started_at(self, repo: Repository, task: Task) -> None:
        moved = await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        assert moved.status is TaskStatus.RUNNING
        assert moved.started_at is not None
        assert moved.finished_at is None

    async def test_resume_keeps_first_started_at(self, repo: Repository, task: Task) -> None:
        first = await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.tasks.transition(task.id, TaskStatus.FAILED, error="boom")
        resumed = await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        assert resumed.started_at == first.started_at
        assert resumed.error is None, "重新运行应清掉上次的错误"

    async def test_completed_sets_finished_at(self, repo: Repository, task: Task) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        done = await repo.tasks.transition(task.id, TaskStatus.COMPLETED)
        assert done.finished_at is not None

    async def test_failed_records_error(self, repo: Repository, task: Task) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        failed = await repo.tasks.transition(task.id, TaskStatus.FAILED, error="boom")
        assert failed.error == "boom"

    async def test_illegal_transition_is_rejected(self, repo: Repository, task: Task) -> None:
        with pytest.raises(IllegalTransitionError):
            await repo.tasks.transition(task.id, TaskStatus.COMPLETED)
        assert (await repo.tasks.get(task.id)).status is TaskStatus.PENDING

    async def test_transition_on_missing_task(self, repo: Repository) -> None:
        with pytest.raises(TaskNotFoundError):
            await repo.tasks.transition("nope", TaskStatus.RUNNING)

    async def test_events_record_transitions(self, repo: Repository, task: Task) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.tasks.transition(task.id, TaskStatus.FAILED, error="x")
        kinds = [e.kind for e in await repo.tasks.events(task.id)]
        assert kinds == [EventKind.CREATED, EventKind.STARTED, EventKind.FAILED]

    async def test_resume_event_kind(self, repo: Repository, task: Task) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        kinds = [e.kind for e in await repo.tasks.events(task.id)]
        assert kinds[-1] is EventKind.RESUMED

    @pytest.mark.parametrize(
        "intermediate", [TaskStatus.RUNNING, TaskStatus.FAILED, TaskStatus.CANCELLED]
    )
    async def test_any_second_attempt_logs_resumed(
        self, repo: Repository, task: Task, intermediate: TaskStatus
    ) -> None:
        """只要不是首次启动，就该记 resumed —— 排查"这任务跑过几轮"靠它。"""
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.tasks.transition(task.id, intermediate)
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        kinds = [e.kind for e in await repo.tasks.events(task.id)]
        assert kinds[1] is EventKind.STARTED
        assert kinds[-1] is EventKind.RESUMED

    @pytest.mark.parametrize(
        ("target", "expected"),
        [
            (TaskStatus.COMPLETED, EventKind.COMPLETED),
            (TaskStatus.FAILED, EventKind.FAILED),
            (TaskStatus.CANCELLED, EventKind.CANCELLED),
        ],
    )
    async def test_terminal_event_kinds(
        self, repo: Repository, task: Task, target: TaskStatus, expected: EventKind
    ) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.tasks.transition(task.id, target)
        assert [e.kind for e in await repo.tasks.events(task.id)][-1] is expected


class TestCancelThenResume:
    """取消后仍可续评：状态机的核心承诺。"""

    async def test_cancelled_can_resume(self, repo: Repository, task: Task) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        cancelled = await repo.tasks.transition(task.id, TaskStatus.CANCELLED)
        assert cancelled.status is TaskStatus.CANCELLED
        assert cancelled.is_resumable is True
        assert cancelled.is_settled is True

        resumed = await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        assert resumed.status is TaskStatus.RUNNING
        assert resumed.finished_at is None, "重新运行不应留着上次的结束时间"

    async def test_cancelled_keeps_finished_results(
        self, repo: Repository, task: Task
    ) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.results.upsert(task.id, 0, ResultStatus.DONE, score=1.0)
        await repo.tasks.transition(task.id, TaskStatus.CANCELLED)

        assert await repo.results.done_indices(task.id) == {0}
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        assert await repo.results.done_indices(task.id) == {0}, "续评不得丢失已完成样本"

    async def test_completed_is_not_resumable(self, repo: Repository, task: Task) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        done = await repo.tasks.transition(task.id, TaskStatus.COMPLETED)
        assert done.is_resumable is False
        with pytest.raises(IllegalTransitionError):
            await repo.tasks.transition(task.id, TaskStatus.RUNNING)


class TestDelete:
    async def test_delete_removes_task(self, repo: Repository, task: Task) -> None:
        await repo.tasks.delete(task.id)
        with pytest.raises(TaskNotFoundError):
            await repo.tasks.get(task.id)

    async def test_delete_missing_raises(self, repo: Repository) -> None:
        with pytest.raises(TaskNotFoundError):
            await repo.tasks.delete("nope")

    async def test_cascade_removes_children(self, repo: Repository, task: Task) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        await repo.results.upsert(task.id, 0, ResultStatus.DONE, output="x", score=1.0)
        await repo.reports.save(task.id, task.name, {"acc": 1.0})

        await repo.tasks.delete(task.id)

        assert await repo.results.list(task.id) == []
        assert await repo.reports.get(task.id) is None
        assert await repo.tasks.events(task.id) == []


# ── 结果与进度 ───────────────────────────────────────────


class TestResults:
    async def test_upsert_is_idempotent(self, repo: Repository, task: Task) -> None:
        await repo.results.upsert(task.id, 0, ResultStatus.DONE, output="a", score=1.0)
        await repo.results.upsert(task.id, 0, ResultStatus.DONE, output="a", score=1.0)
        assert len(await repo.results.list(task.id)) == 1

    async def test_upsert_overwrites(self, repo: Repository, task: Task) -> None:
        await repo.results.upsert(task.id, 0, ResultStatus.FAILED, error="x")
        await repo.results.upsert(task.id, 0, ResultStatus.DONE, output="ok", score=1.0)
        row = await repo.results.get(task.id, 0)
        assert row["status"] == "done"
        assert row["error"] is None

    async def test_done_indices(self, repo: Repository, task: Task) -> None:
        await repo.results.upsert(task.id, 0, ResultStatus.DONE)
        await repo.results.upsert(task.id, 1, ResultStatus.FAILED)
        assert await repo.results.done_indices(task.id) == {0}

    async def test_counts(self, repo: Repository, task: Task) -> None:
        await repo.results.upsert(task.id, 0, ResultStatus.DONE)
        await repo.results.upsert(task.id, 1, ResultStatus.FAILED)
        await repo.results.upsert(task.id, 2, ResultStatus.SKIPPED)
        assert await repo.results.counts(task.id) == {"done": 1, "failed": 1, "skipped": 1}

    async def test_finished_at_set_for_terminal_results(self, repo: Repository, task: Task) -> None:
        await repo.results.upsert(task.id, 0, ResultStatus.DONE)
        assert (await repo.results.get(task.id, 0))["finished_at"] is not None

    async def test_pending_has_no_finished_at(self, repo: Repository, task: Task) -> None:
        await repo.results.upsert(task.id, 0, ResultStatus.PENDING)
        assert (await repo.results.get(task.id, 0))["finished_at"] is None

    async def test_scores_roundtrip(self, repo: Repository, task: Task) -> None:
        await repo.results.upsert(
            task.id,
            0,
            ResultStatus.DONE,
            output="2",
            score=0.5,
            scores={"exact_match": 1.0, "contains": 0.0},
        )
        row = (await repo.results.list_paged(task.id))[0]
        assert row["scores"] == {"exact_match": 1.0, "contains": 0.0}
        assert row["score"] == 0.5, "score 是聚合后的最终分，与逐指标分数并存"

    async def test_scores_default_to_none(self, repo: Repository, task: Task) -> None:
        await repo.results.upsert(task.id, 0, ResultStatus.DONE, score=1.0)
        assert (await repo.results.list_paged(task.id))[0]["scores"] is None

    async def test_upsert_overwrites_scores(self, repo: Repository, task: Task) -> None:
        await repo.results.upsert(task.id, 0, ResultStatus.DONE, scores={"a": 1.0})
        await repo.results.upsert(task.id, 0, ResultStatus.DONE, scores={"a": 0.0})
        assert (await repo.results.list_paged(task.id))[0]["scores"] == {"a": 0.0}

    async def test_list_paged_slices_by_idx(self, repo: Repository, task: Task) -> None:
        for i in range(5):
            await repo.results.upsert(task.id, i, ResultStatus.DONE, score=float(i))
        page = await repo.results.list_paged(task.id, limit=2, offset=1)
        assert [r["idx"] for r in page] == [1, 2]

    async def test_scored_rows_only_returns_done(self, repo: Repository, task: Task) -> None:
        await repo.results.upsert(task.id, 0, ResultStatus.DONE, score=1.0)
        await repo.results.upsert(task.id, 1, ResultStatus.FAILED, error="x")
        await repo.results.upsert(task.id, 2, ResultStatus.SKIPPED)
        rows = await repo.results.scored_rows(task.id)
        assert [r["idx"] for r in rows] == [0]


class TestProgress:
    async def test_zero_without_results(self, repo: Repository, task: Task) -> None:
        assert (await repo.tasks.get(task.id)).progress == 0.0

    async def test_partial(self, repo: Repository, task: Task) -> None:
        await repo.tasks.set_total(task.id, 4)
        for i in range(2):
            await repo.results.upsert(task.id, i, ResultStatus.DONE)
        assert (await repo.tasks.get(task.id)).progress == 0.5

    async def test_complete(self, repo: Repository, task: Task) -> None:
        await repo.tasks.set_total(task.id, 2)
        for i in range(2):
            await repo.results.upsert(task.id, i, ResultStatus.DONE)
        assert (await repo.tasks.get(task.id)).progress == 1.0

    async def test_failed_counts_as_finished(self, repo: Repository, task: Task) -> None:
        await repo.tasks.set_total(task.id, 2)
        await repo.results.upsert(task.id, 0, ResultStatus.DONE)
        await repo.results.upsert(task.id, 1, ResultStatus.FAILED)
        assert (await repo.tasks.get(task.id)).progress == 1.0

    async def test_unknown_total_uses_seen_samples(self, repo: Repository) -> None:
        t = await repo.tasks.create(name="x", model_id="m", dataset_id="d")
        await repo.results.upsert(t.id, 0, ResultStatus.DONE)
        assert (await repo.tasks.get(t.id)).progress == 1.0

    async def test_never_exceeds_one(self, repo: Repository, task: Task) -> None:
        await repo.tasks.set_total(task.id, 2)
        for i in range(5):
            await repo.results.upsert(task.id, i, ResultStatus.DONE)
        assert (await repo.tasks.get(task.id)).progress == 1.0


# ── 报告与配置 ───────────────────────────────────────────


class TestReports:
    async def test_save_and_get(self, repo: Repository, task: Task) -> None:
        await repo.reports.save(task.id, task.name, {"accuracy": 0.82})
        report = await repo.reports.get(task.id)
        assert report is not None
        assert report.metrics == {"accuracy": 0.82}

    async def test_save_overwrites(self, repo: Repository, task: Task) -> None:
        await repo.reports.save(task.id, task.name, {"a": 1})
        await repo.reports.save(task.id, task.name, {"a": 2})
        assert (await repo.reports.get(task.id)).metrics == {"a": 2}

    async def test_missing_report(self, repo: Repository) -> None:
        assert await repo.reports.get("nope") is None

    async def test_list(self, repo: Repository) -> None:
        for i in range(3):
            t = await repo.tasks.create(name=f"t{i}", model_id="m", dataset_id="d")
            await repo.reports.save(t.id, t.name, {"i": i})
        assert len(await repo.reports.list()) == 3

    async def test_metrics_survive_unicode(self, repo: Repository, task: Task) -> None:
        await repo.reports.save(task.id, task.name, {"说明": "准确率"})
        assert (await repo.reports.get(task.id)).metrics["说明"] == "准确率"


class TestSettings:
    async def test_set_and_get(self, repo: Repository) -> None:
        await repo.settings.set("llm_server", "temperature", 0.7)
        assert await repo.settings.get("llm_server", "temperature") == 0.7

    async def test_missing_returns_default(self, repo: Repository) -> None:
        assert await repo.settings.get("llm_server", "absent", default=1) == 1

    async def test_scopes_are_isolated(self, repo: Repository) -> None:
        await repo.settings.set("llm_server", "k", "a")
        await repo.settings.set("webui", "k", "b")
        assert await repo.settings.get("llm_server", "k") == "a"
        assert await repo.settings.get("webui", "k") == "b"

    async def test_overwrite(self, repo: Repository) -> None:
        await repo.settings.set("llm_server", "k", 1)
        await repo.settings.set("llm_server", "k", 2)
        assert await repo.settings.get("llm_server", "k") == 2

    async def test_all_for(self, repo: Repository) -> None:
        await repo.settings.set("llm_server", "a", 1)
        await repo.settings.set("llm_server", "b", 2)
        assert await repo.settings.all_for("llm_server") == {"a": 1, "b": 2}

    async def test_delete(self, repo: Repository) -> None:
        await repo.settings.set("llm_server", "k", 1)
        await repo.settings.delete("llm_server", "k")
        assert await repo.settings.get("llm_server", "k") is None

    async def test_structured_values(self, repo: Repository) -> None:
        await repo.settings.set("llm_server", "engine", {"backend": "hf", "dtype": "fp16"})
        stored = await repo.settings.get("llm_server", "engine")
        assert stored["backend"] == "hf"
        assert stored["dtype"] == "fp16"


class TestTimestamps:
    def test_utcnow_iso_is_timezone_aware(self) -> None:
        from datetime import datetime

        assert datetime.fromisoformat(utcnow_iso()).tzinfo is not None

    async def test_created_and_updated_differ_after_transition(
        self, repo: Repository, task: Task
    ) -> None:
        await repo.tasks.transition(task.id, TaskStatus.RUNNING)
        refreshed = await repo.tasks.get(task.id)
        assert refreshed.created_at == task.created_at
        assert refreshed.updated_at >= task.updated_at


class TestCheckConstraint:
    async def test_invalid_status_is_blocked_by_db(self, repo: Repository) -> None:
        """CHECK 约束兜底：即使仓储层被绕过，非法值也进不去。"""
        with pytest.raises(sqlite3.IntegrityError):
            await repo.db.connection().execute(
                "INSERT INTO task (id, name, status, model_id, dataset_id, backend, "
                "total, created_at, updated_at) VALUES ('x','n','bogus','m','d','auto',-1,?,?)",
                (utcnow_iso(), utcnow_iso()),
            )

    async def test_invalid_result_status_blocked(self, repo: Repository, task: Task) -> None:
        with pytest.raises(sqlite3.IntegrityError):
            await repo.db.connection().execute(
                "INSERT INTO task_result (task_id, idx, status) VALUES (?,0,'bogus')",
                (task.id,),
            )


class TestConcurrency:
    async def test_parallel_writes_are_serialised(self, repo: Repository, task: Task) -> None:
        """写锁应让并发 upsert 全部落库，不出现 database is locked。"""
        import asyncio

        await asyncio.gather(
            *(repo.results.upsert(task.id, i, ResultStatus.DONE) for i in range(20))
        )
        assert len(await repo.results.list(task.id)) == 20


# ── lifespan 集成 ────────────────────────────────────────


class TestLifespan:
    def test_repository_is_attached_to_state(self, client) -> None:
        from evaluator.repository import Repository

        assert isinstance(client.app.state.repository, Repository)

    def test_database_is_open_while_serving(self, client) -> None:
        assert client.app.state.repository.db.is_connected is True

    async def test_migration_ran_on_startup(self, client, tmp_path: Path) -> None:
        """启动时已建表并置好 user_version，/tasks 阶段无需再迁移。"""
        assert (tmp_path / "eval.db").is_file()
        assert await get_user_version(client.app.state.repository.db.connection()) == SCHEMA_VERSION

    def test_database_is_closed_after_shutdown(self, app, tmp_path: Path) -> None:
        from fastapi.testclient import TestClient

        with TestClient(app) as c:
            assert c.app.state.repository.db.is_connected is True
        assert app.state.repository.db.is_connected is False

    async def test_data_survives_reconnect(self, tmp_path: Path) -> None:
        """重开连接后数据仍在 —— 确认落盘而非仅在内存。"""
        path = tmp_path / "persist.db"

        first = Repository(Database(path))
        await first.connect()
        task = await first.tasks.create(name="persist", model_id="m", dataset_id="d")
        await first.close()

        second = Repository(Database(path))
        await second.connect()
        try:
            reloaded = await second.tasks.get(task.id)
            assert reloaded.name == "persist"
            assert reloaded.status is TaskStatus.PENDING
        finally:
            await second.close()
