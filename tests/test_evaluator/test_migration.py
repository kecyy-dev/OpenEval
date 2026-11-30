"""v1 → 当前版本的迁移测试。

用真实的 v1 DDL 造一个旧库，再验证迁移后新列有默认值、旧数据不丢。
造旧库时用 ``SCHEMA_V1`` 本身而不是硬编码 DDL，这样 v1 若有变动测试会跟着对齐。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from evaluator.db import SCHEMA_V1, SCHEMA_VERSION, connect, get_user_version
from evaluator.models import ResultStatus, TaskStatus
from evaluator.repository import Database, Repository

#: v1 时 task 的 INSERT 语句，列名与当时一致（不含 v2 新增列）。
_V1_INSERT = (
    "INSERT INTO task (id, name, status, model_id, dataset_id, backend, total, "
    "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?)"
)


@pytest.fixture
def v1_db(tmp_path: Path) -> Path:
    """按 v1 DDL 建库，塞一条历史任务与一条历史结果。"""
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(SCHEMA_V1)
        conn.execute("PRAGMA user_version = 1")
        conn.execute(
            _V1_INSERT,
            (
                "legacy",
                "旧任务",
                "pending",
                "Qwen3-4B",
                "example",
                "auto",
                3,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
            ),
        )
        conn.execute(
            "INSERT INTO task_result (task_id, idx, status, output, score) "
            "VALUES ('legacy', 0, 'done', '2', 1.0)"
        )
        conn.commit()
    finally:
        conn.close()
    return path


@pytest.fixture
async def repo(v1_db: Path) -> AsyncIterator[Repository]:
    """打开旧库（连接时自动迁移）并连上仓储层。"""
    repository = Repository(Database(v1_db))
    await repository.connect()
    yield repository
    await repository.close()


async def _columns(conn, table: str) -> set[str]:
    cursor = await conn.execute(f"PRAGMA table_info({table})")
    rows = await cursor.fetchall()
    await cursor.close()
    return {r["name"] for r in rows}


class TestUpgradeFromV1:
    async def test_version_reaches_current(self, v1_db: Path) -> None:
        conn = await connect(v1_db)
        try:
            assert await get_user_version(conn) == SCHEMA_VERSION == 7
        finally:
            await conn.close()

    async def test_new_columns_exist(self, v1_db: Path) -> None:
        conn = await connect(v1_db)
        try:
            task_cols = await _columns(conn, "task")
            result_cols = await _columns(conn, "task_result")
        finally:
            await conn.close()
        assert {
            "prompt_template",
            "metrics",
            "score_aggregation",
            "max_tokens",
            "temperature",
            "top_p",
            "enable_thinking",
            "task_profile",
        } <= task_cols
        assert {"scores", "extracted"} <= result_cols

    async def test_existing_row_gets_defaults(self, repo: Repository) -> None:
        task = await repo.tasks.get("legacy")
        assert task.prompt_template == ""
        assert task.metrics == ("exact_match",)
        assert task.score_aggregation == {"method": "mean"}
        assert task.max_tokens is None
        assert task.temperature is None
        assert task.top_p is None
        assert task.enable_thinking is True
        assert task.task_profile == ""
        assert task.scoring_protocol == "openeval-v1"

    async def test_existing_data_survives(self, repo: Repository) -> None:
        task = await repo.tasks.get("legacy")
        assert task.id == "legacy"
        assert task.name == "旧任务"
        assert task.model_id == "Qwen3-4B"
        assert task.dataset_id == "example"
        assert task.total == 3
        assert task.status is TaskStatus.PENDING

    async def test_old_result_keeps_score_and_nulls_json_columns(
        self, repo: Repository
    ) -> None:
        assert await repo.results.done_indices("legacy") == {0}
        rows = await repo.results.list_paged("legacy")
        assert rows[0]["scores"] is None
        assert rows[0]["extracted"] is None
        assert rows[0]["score"] == 1.0, "旧的单一 score 必须原样保留"

    async def test_upgrade_is_idempotent(self, v1_db: Path) -> None:
        for _ in range(3):
            conn = await connect(v1_db)
            try:
                assert await get_user_version(conn) == SCHEMA_VERSION
            finally:
                await conn.close()

    async def test_reopening_upgraded_db_keeps_version(self, v1_db: Path) -> None:
        """反复开关连接不应重复跑 ALTER TABLE 而报错。"""
        for _ in range(2):
            repository = Repository(Database(v1_db))
            await repository.connect()
            try:
                assert (await repository.tasks.get("legacy")).name == "旧任务"
            finally:
                await repository.close()


class TestWritesAfterUpgrade:
    async def test_new_task_accepts_new_columns(self, repo: Repository) -> None:
        created = await repo.tasks.create(
            name="after",
            model_id="m",
            dataset_id="d",
            metrics=["exact_match", "contains"],
            score_aggregation={"method": "weighted", "weights": {"contains": 0.4}},
            prompt_template="答：{question}",
            max_tokens=256,
            temperature=0.1,
            top_p=0.8,
            enable_thinking=False,
            task_profile="mapfin_AS",
        )
        reloaded = await repo.tasks.get(created.id)
        assert reloaded.metrics == ("exact_match", "contains")
        assert reloaded.score_aggregation["weights"] == {"contains": 0.4}
        assert reloaded.prompt_template == "答：{question}"
        assert reloaded.max_tokens == 256
        assert reloaded.enable_thinking is False
        assert reloaded.task_profile == "mapfin_AS"

    async def test_scores_column_roundtrips(self, repo: Repository) -> None:
        await repo.results.upsert(
            "legacy", 0, ResultStatus.DONE, score=0.5, scores={"exact_match": 1.0}
        )
        row = await repo.results.get("legacy", 0)
        assert json.loads(row["scores"]) == {"exact_match": 1.0}

    async def test_extracted_column_roundtrips(self, repo: Repository) -> None:
        await repo.results.upsert(
            "legacy",
            1,
            ResultStatus.DONE,
            score=1.0,
            extracted={"label": "b", "matched": True, "gold": "b"},
        )
        row = await repo.results.get("legacy", 1)
        assert json.loads(row["extracted"]) == {
            "label": "b",
            "matched": True,
            "gold": "b",
        }

    async def test_upsert_overwrites_extracted_on_rerun(self, repo: Repository) -> None:
        await repo.results.upsert(
            "legacy", 0, ResultStatus.DONE, extracted={"label": "x", "matched": False}
        )
        await repo.results.upsert(
            "legacy", 0, ResultStatus.DONE, extracted={"label": "y", "matched": True}
        )
        row = await repo.results.get("legacy", 0)
        assert json.loads(row["extracted"])["label"] == "y"

    async def test_old_and_new_tasks_coexist(self, repo: Repository) -> None:
        await repo.tasks.create(name="new", model_id="m", dataset_id="d")
        assert await repo.tasks.count() == 2
