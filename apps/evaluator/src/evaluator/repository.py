"""仓储层：五张表的读写与状态机校验。

设计要点：

- **状态转移显式校验**。SQLite 的 CHECK 只能约束取值，无法表达"从A不能到B"
  这类跨行规则，故在仓储层用 ``ALLOWED_TRANSITIONS`` 判断并抛
  ``IllegalTransitionError``。
- **progress 不落库**，每次查询按 ``task_result`` 的 done 数计算，避免与
  实际进度不一致（``total`` 未知时按已见样本数计算）。
- **写操作经 ``Database.lock``** 串行化，SQLite 同时只允许一个写事务。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from .db import Database
from .models import (
    ALLOWED_TRANSITIONS,
    EventKind,
    Report,
    ResultStatus,
    Task,
    TaskEvent,
    TaskStatus,
    new_id,
    utcnow_iso,
)

logger = logging.getLogger("evaluator.repository")


#: 进入后即写 finished_at 的状态。
_FINAL_STATUSES = frozenset({TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED})


class RepositoryError(RuntimeError):
    """仓储层失败。"""


class TaskNotFoundError(RepositoryError):
    def __init__(self, task_id: str) -> None:
        super().__init__(f"任务不存在：{task_id}")
        self.task_id = task_id


class ReportNotFoundError(RepositoryError):
    def __init__(self, task_id: str) -> None:
        super().__init__(f"任务 {task_id} 还没有报告 —— 任务跑完后才会生成")
        self.task_id = task_id


class IllegalTransitionError(RepositoryError):
    def __init__(self, task_id: str, current: TaskStatus, target: TaskStatus) -> None:
        super().__init__(f"任务 {task_id} 不能从 {current.value} 变为 {target.value}")
        self.task_id = task_id
        self.current = current
        self.target = target


def ensure_transition(task_id: str, current: TaskStatus, target: TaskStatus) -> None:
    """校验状态转移是否合法，非法则抛 ``IllegalTransitionError``。"""
    if target not in ALLOWED_TRANSITIONS[current]:
        raise IllegalTransitionError(task_id, current, target)


def _load_json(raw: Any, default: Any) -> Any:
    """宽松解析数据库里的 JSON 列；脏数据退回默认值而不是让整个查询炸掉。"""
    if raw is None:
        return default
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("JSON 列内容非法，已退回默认值：%r", raw)
        return default
    return parsed if parsed is not None else default


def result_to_public(row: Any) -> dict[str, Any]:
    """样本结果的 HTTP 出参。JSON 列解成 dict。"""
    return {
        "task_id": row["task_id"],
        "idx": row["idx"],
        "status": row["status"],
        "output": row["output"],
        "score": row["score"],
        "error": row["error"],
        "finished_at": row["finished_at"],
        "scores": _load_json(row["scores"], None),
        "extracted": _load_json(row["extracted"], None),
        "input_snapshot": _load_json(row["input_snapshot"], None),
        "input_hash": row["input_hash"],
        "generation": _load_json(row["generation"], None),
    }


def _row_to_task(row: Any, progress: float = 0.0) -> Task:
    metrics = _load_json(row["metrics"], ["exact_match"])
    if not isinstance(metrics, list):
        metrics = ["exact_match"]
    aggregation = _load_json(row["score_aggregation"], {"method": "mean"})
    if not isinstance(aggregation, dict):
        aggregation = {"method": "mean"}
    return Task(
        id=row["id"],
        name=row["name"],
        status=TaskStatus(row["status"]),
        model_id=row["model_id"],
        dataset_id=row["dataset_id"],
        backend=row["backend"],
        total=row["total"],
        error=row["error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        progress=progress,
        prompt_template=row["prompt_template"] or "",
        metrics=tuple(str(m) for m in metrics),
        score_aggregation=aggregation,
        max_tokens=row["max_tokens"],
        temperature=row["temperature"],
        top_p=row["top_p"],
        enable_thinking=bool(row["enable_thinking"]),
        task_profile=row["task_profile"] or "",
        scoring_protocol=row["scoring_protocol"],
        runtime_config=json.loads(row["runtime_config"]),
    )


class TaskRepository:
    """``task`` 表 + 派生字段 ``progress``。"""

    def __init__(self, db: Database) -> None:
        self._db = db

    # ── 读 ──────────────────────────────────────────────

    async def get(self, task_id: str) -> Task:
        conn = self._db.connection()
        cursor = await conn.execute("SELECT * FROM task WHERE id = ?", (task_id,))
        row = await cursor.fetchone()
        await cursor.close()
        if row is None:
            raise TaskNotFoundError(task_id)
        return _row_to_task(row, await self._progress_of(task_id))

    async def exists(self, task_id: str) -> bool:
        conn = self._db.connection()
        cursor = await conn.execute("SELECT 1 FROM task WHERE id = ?", (task_id,))
        row = await cursor.fetchone()
        await cursor.close()
        return row is not None

    async def list(
        self,
        status: TaskStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Task]:
        """按创建时间倒序列出任务。"""
        conn = self._db.connection()
        if status is None:
            cursor = await conn.execute(
                "SELECT * FROM task ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
        else:
            cursor = await conn.execute(
                "SELECT * FROM task WHERE status = ? "
                "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (status.value, limit, offset),
            )
        rows = await cursor.fetchall()
        await cursor.close()
        return [await self.get(r["id"]) for r in rows]

    async def count(self, status: TaskStatus | None = None) -> int:
        conn = self._db.connection()
        if status is None:
            cursor = await conn.execute("SELECT COUNT(*) FROM task")
        else:
            cursor = await conn.execute(
                "SELECT COUNT(*) FROM task WHERE status = ?", (status.value,)
            )
        row = await cursor.fetchone()
        await cursor.close()
        return int(row[0]) if row else 0

    async def ids_by_status(self, status: TaskStatus) -> list[str]:
        """按状态取任务 id，供启动时抢救残留任务等批量场景使用。"""
        conn = self._db.connection()
        cursor = await conn.execute("SELECT id FROM task WHERE status = ?", (status.value,))
        rows = await cursor.fetchall()
        await cursor.close()
        return [r["id"] for r in rows]

    async def _progress_of(self, task_id: str) -> float:
        """按已完成样本数计算进度；``total`` 未知时以已见样本数为分母。"""
        conn = self._db.connection()
        cursor = await conn.execute(
            "SELECT COUNT(*) AS total_results, "
            "  SUM(CASE WHEN status IN ('done','failed','skipped') THEN 1 ELSE 0 END) AS finished "
            "FROM task_result WHERE task_id = ?",
            (task_id,),
        )
        row = await cursor.fetchone()
        await cursor.close()
        if row is None or int(row["total_results"] or 0) == 0:
            return 0.0
        total_results = int(row["total_results"])
        finished = int(row["finished"] or 0)
        cursor = await conn.execute("SELECT total FROM task WHERE id = ?", (task_id,))
        task_row = await cursor.fetchone()
        await cursor.close()
        declared_total = int(task_row["total"]) if task_row and task_row["total"] >= 0 else 0
        denominator = max(declared_total, total_results)
        return min(1.0, finished / denominator)

    # ── 写 ──────────────────────────────────────────────

    async def create(
        self,
        *,
        name: str,
        model_id: str,
        dataset_id: str,
        backend: str = "auto",
        prompt_template: str = "",
        metrics: tuple[str, ...] | list[str] = ("exact_match",),
        score_aggregation: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        enable_thinking: bool = True,
        task_profile: str = "",
        scoring_protocol: str = "openeval-v1",
        runtime_config: dict[str, Any] | None = None,
    ) -> Task:
        """建任务并写 ``created`` 事件。

        prompt 模板、生成参数与指标配置在此冻结落库，使任务可复现。
        """
        now = utcnow_iso()
        task_id = new_id()
        aggregation = score_aggregation or {"method": "mean"}
        conn = self._db.connection()
        async with self._db.lock:
            await conn.execute(
                "INSERT INTO task (id, name, status, model_id, dataset_id, backend, "
                "total, created_at, updated_at, prompt_template, metrics, "
                "score_aggregation, max_tokens, temperature, top_p, enable_thinking, "
                "task_profile, scoring_protocol, runtime_config) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    task_id,
                    name,
                    TaskStatus.PENDING.value,
                    model_id,
                    dataset_id,
                    backend,
                    -1,
                    now,
                    now,
                    prompt_template,
                    json.dumps(list(metrics), ensure_ascii=False),
                    json.dumps(aggregation, ensure_ascii=False),
                    max_tokens,
                    temperature,
                    top_p,
                    int(enable_thinking),
                    task_profile,
                    scoring_protocol,
                    json.dumps(runtime_config or {}, ensure_ascii=False),
                ),
            )
            await conn.execute(
                "INSERT INTO task_event (task_id, kind, detail, created_at) VALUES (?,?,?,?)",
                (
                    task_id,
                    EventKind.CREATED.value,
                    json.dumps({"backend": backend}, ensure_ascii=False),
                    now,
                ),
            )
            await conn.commit()
        logger.info(
            "任务已创建 %s (%s / %s / metrics=%s)",
            task_id,
            model_id,
            dataset_id,
            ",".join(metrics),
        )
        return await self.get(task_id)

    async def set_total(self, task_id: str, total: int) -> None:
        """执行开始后回填样本总数。"""
        if total < 0:
            raise RepositoryError(f"样本总数不能为负：{total}")
        conn = self._db.connection()
        async with self._db.lock:
            await conn.execute(
                "UPDATE task SET total = ?, updated_at = ? WHERE id = ?",
                (total, utcnow_iso(), task_id),
            )
            await conn.commit()

    async def transition(
        self,
        task_id: str,
        target: TaskStatus,
        *,
        error: str | None = None,
        event: EventKind | None = None,
        detail: dict[str, Any] | None = None,
    ) -> Task:
        """执行状态转移。非法转移抛 ``IllegalTransitionError``。"""
        conn = self._db.connection()
        async with self._db.lock:
            cursor = await conn.execute("SELECT * FROM task WHERE id = ?", (task_id,))
            row = await cursor.fetchone()
            await cursor.close()
            if row is None:
                raise TaskNotFoundError(task_id)

            current = TaskStatus(row["status"])
            ensure_transition(task_id, current, target)

            now = utcnow_iso()
            sets = ["status = ?", "updated_at = ?"]
            params: list[Any] = [target.value, now]

            if target is TaskStatus.RUNNING:
                # 断点续评保留首次 started_at，清掉上次的错误与结束时间
                sets.append("started_at = COALESCE(started_at, ?)")
                params.append(now)
                sets.append("error = NULL")
                sets.append("finished_at = NULL")
            elif target in _FINAL_STATUSES:
                sets.append("finished_at = ?")
                params.append(now)
                sets.append("error = ?")
                params.append(error)

            params.append(task_id)
            await conn.execute(f"UPDATE task SET {', '.join(sets)} WHERE id = ?", params)

            kind = event or _default_event(target, current)
            await conn.execute(
                "INSERT INTO task_event (task_id, kind, detail, created_at) VALUES (?,?,?,?)",
                (
                    task_id,
                    kind.value,
                    json.dumps(detail, ensure_ascii=False) if detail else None,
                    now,
                ),
            )
            await conn.commit()

        logger.info("任务 %s 状态 %s -> %s", task_id, current.value, target.value)
        return await self.get(task_id)

    async def delete(self, task_id: str) -> None:
        """删除任务；``task_result`` / ``task_event`` / ``report`` 级联删除。"""
        conn = self._db.connection()
        async with self._db.lock:
            cursor = await conn.execute("DELETE FROM task WHERE id = ?", (task_id,))
            deleted = cursor.rowcount
            await cursor.close()
            await conn.commit()
        if not deleted:
            raise TaskNotFoundError(task_id)
        logger.info("任务已删除 %s", task_id)

    async def append_event(
        self, task_id: str, kind: EventKind, detail: dict[str, Any] | None = None
    ) -> None:
        """追加一条事件。执行器用它记录样本级进度。"""
        conn = self._db.connection()
        async with self._db.lock:
            await conn.execute(
                "INSERT INTO task_event (task_id, kind, detail, created_at) VALUES (?,?,?,?)",
                (
                    task_id,
                    kind.value,
                    json.dumps(detail, ensure_ascii=False) if detail else None,
                    utcnow_iso(),
                ),
            )
            await conn.commit()

    async def events(self, task_id: str, limit: int = 200) -> list[TaskEvent]:
        conn = self._db.connection()
        cursor = await conn.execute(
            "SELECT * FROM task_event WHERE task_id = ? ORDER BY id ASC LIMIT ?",
            (task_id, limit),
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return [
            TaskEvent(
                id=r["id"],
                task_id=r["task_id"],
                kind=EventKind(r["kind"]),
                detail=r["detail"],
                created_at=r["created_at"],
            )
            for r in rows
        ]


def _default_event(target: TaskStatus, current: TaskStatus) -> EventKind:
    if target is TaskStatus.RUNNING:
        # 从已有一次尝试的状态进来 = 续评；从 pending 进来才是首次启动
        return (
            EventKind.STARTED
            if current is TaskStatus.PENDING
            else EventKind.RESUMED
        )
    return {
        TaskStatus.COMPLETED: EventKind.COMPLETED,
        TaskStatus.FAILED: EventKind.FAILED,
        TaskStatus.CANCELLED: EventKind.CANCELLED,
    }.get(target, EventKind.STARTED)


class ResultRepository:
    """``task_result`` 表 —— 断点续评的最小单位。"""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def upsert(
        self,
        task_id: str,
        idx: int,
        status: ResultStatus,
        *,
        output: str | None = None,
        score: float | None = None,
        error: str | None = None,
        scores: dict[str, float] | None = None,
        extracted: dict[str, Any] | None = None,
        input_snapshot: dict[str, Any] | None = None,
        input_hash: str | None = None,
        generation: dict[str, Any] | None = None,
    ) -> None:
        """写入或更新单条结果。``(task_id, idx)`` 主键保证幂等。

        ``extracted`` 是抽取结果（预测标签 + 正确标签），语料级指标靠它重建
        混淆矩阵。它与 ``scores`` 分开存：一个是标签，一个是分数，混在一张
        JSON map 里会让「逐样本的分数」这个约定失效。
        """
        conn = self._db.connection()
        async with self._db.lock:
            await conn.execute(
                "INSERT INTO task_result (task_id, idx, status, output, score, error, "
                "finished_at, scores, extracted, input_snapshot, input_hash, generation) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(task_id, idx) DO UPDATE SET "
                "status = excluded.status, output = excluded.output, score = excluded.score, "
                "error = excluded.error, finished_at = excluded.finished_at, "
                "scores = excluded.scores, extracted = excluded.extracted, "
                "input_snapshot = COALESCE(excluded.input_snapshot, task_result.input_snapshot), "
                "input_hash = COALESCE(excluded.input_hash, task_result.input_hash), "
                "generation = COALESCE(excluded.generation, task_result.generation)",
                (
                    task_id,
                    idx,
                    status.value,
                    output,
                    score,
                    error,
                    utcnow_iso() if status is not ResultStatus.PENDING else None,
                    json.dumps(scores, ensure_ascii=False) if scores is not None else None,
                    json.dumps(extracted, ensure_ascii=False) if extracted is not None else None,
                    json.dumps(input_snapshot, ensure_ascii=False)
                    if input_snapshot is not None
                    else None,
                    input_hash,
                    json.dumps(generation, ensure_ascii=False) if generation is not None else None,
                ),
            )
            await conn.commit()

    async def get(self, task_id: str, idx: int) -> Any:
        conn = self._db.connection()
        cursor = await conn.execute(
            "SELECT * FROM task_result WHERE task_id = ? AND idx = ?", (task_id, idx)
        )
        row = await cursor.fetchone()
        await cursor.close()
        return row

    async def list(self, task_id: str) -> list[Any]:
        conn = self._db.connection()
        cursor = await conn.execute(
            "SELECT * FROM task_result WHERE task_id = ? ORDER BY idx ASC", (task_id,)
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return rows

    async def list_paged(
        self, task_id: str, limit: int = 100, offset: int = 0
    ) -> list[dict[str, Any]]:
        """分页取样本结果，并把 ``scores`` JSON 列解成dict。"""
        conn = self._db.connection()
        cursor = await conn.execute(
            "SELECT * FROM task_result WHERE task_id = ? ORDER BY idx ASC LIMIT ? OFFSET ?",
            (task_id, limit, offset),
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return [result_to_public(r) for r in rows]

    async def scored_rows(self, task_id: str) -> list[Any]:
        """取全部 ``done`` 行。报告要同时统计失败数，故它用的是 ``list``。"""
        conn = self._db.connection()
        cursor = await conn.execute(
            "SELECT * FROM task_result WHERE task_id = ? AND status = 'done' "
            "ORDER BY idx ASC",
            (task_id,),
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return rows

    async def done_indices(self, task_id: str) -> set[int]:
        """已完成的样本序号，断点续评据此跳过。"""
        conn = self._db.connection()
        cursor = await conn.execute(
            "SELECT idx FROM task_result WHERE task_id = ? AND status = 'done'", (task_id,)
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return {int(r["idx"]) for r in rows}

    async def counts(self, task_id: str) -> dict[str, int]:
        conn = self._db.connection()
        cursor = await conn.execute(
            "SELECT status, COUNT(*) AS n FROM task_result WHERE task_id = ? GROUP BY status",
            (task_id,),
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return {r["status"]: int(r["n"]) for r in rows}


class ReportRepository:
    """``report`` 表。"""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def save(self, task_id: str, task_name: str, metrics: dict[str, Any]) -> Report:
        now = utcnow_iso()
        payload = json.dumps(metrics, ensure_ascii=False)
        conn = self._db.connection()
        async with self._db.lock:
            await conn.execute(
                "INSERT INTO report (task_id, task_name, metrics, created_at) VALUES (?,?,?,?) "
                "ON CONFLICT(task_id) DO UPDATE SET task_name = excluded.task_name, "
                "metrics = excluded.metrics, created_at = excluded.created_at",
                (task_id, task_name, payload, now),
            )
            await conn.commit()
        return Report(task_id=task_id, task_name=task_name, metrics=metrics, created_at=now)

    async def get(self, task_id: str) -> Report | None:
        conn = self._db.connection()
        cursor = await conn.execute("SELECT * FROM report WHERE task_id = ?", (task_id,))
        row = await cursor.fetchone()
        await cursor.close()
        if row is None:
            return None
        return _row_to_report(row)

    async def list(self, limit: int = 100, offset: int = 0) -> list[Report]:
        conn = self._db.connection()
        cursor = await conn.execute(
            "SELECT * FROM report ORDER BY created_at DESC, task_id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return [_row_to_report(r) for r in rows]


def _row_to_report(row: Any) -> Report:
    return Report(
        task_id=row["task_id"],
        task_name=row["task_name"],
        metrics=json.loads(row["metrics"]),
        created_at=row["created_at"],
    )


class SettingRepository:
    """``setting`` 表：按 scope 隔离的 KV 存储。"""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def set(self, scope: str, key: str, value: Any) -> None:
        conn = self._db.connection()
        async with self._db.lock:
            await conn.execute(
                "INSERT INTO setting (scope, key, value, updated_at) VALUES (?,?,?,?) "
                "ON CONFLICT(scope, key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (scope, key, json.dumps(value, ensure_ascii=False), utcnow_iso()),
            )
            await conn.commit()

    async def get(self, scope: str, key: str, default: Any = None) -> Any:
        conn = self._db.connection()
        cursor = await conn.execute(
            "SELECT value FROM setting WHERE scope = ? AND key = ?", (scope, key)
        )
        row = await cursor.fetchone()
        await cursor.close()
        if row is None:
            return default
        return json.loads(row["value"])

    async def all_for(self, scope: str) -> dict[str, Any]:
        conn = self._db.connection()
        cursor = await conn.execute("SELECT key, value FROM setting WHERE scope = ?", (scope,))
        rows = await cursor.fetchall()
        await cursor.close()
        return {r["key"]: json.loads(r["value"]) for r in rows}

    async def delete(self, scope: str, key: str) -> None:
        conn = self._db.connection()
        async with self._db.lock:
            await conn.execute(
                "DELETE FROM setting WHERE scope = ? AND key = ?", (scope, key)
            )
            await conn.commit()

    async def set_many(self, scope: str, values: dict[str, Any]) -> None:
        for key, value in values.items():
            await self.set(scope, key, value)


class Repository:
    """仓储门面，聚合四个子仓储。"""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.tasks = TaskRepository(db)
        self.results = ResultRepository(db)
        self.reports = ReportRepository(db)
        self.settings = SettingRepository(db)

    async def connect(self) -> None:
        await self.db.connect()

    async def close(self) -> None:
        await self.db.close()


__all__ = [
    "IllegalTransitionError",
    "ReportNotFoundError",
    "ReportRepository",
    "Repository",
    "RepositoryError",
    "ResultRepository",
    "SettingRepository",
    "TaskNotFoundError",
    "TaskRepository",
    "ensure_transition",
]
