"""SQLite 连接管理与 schema 迁移。

单库单写：evaluator 独占写入，WebUI 只经 HTTP 访问（见 docs/schema.md）。
用 ``PRAGMA user_version`` 做单向迁移，不引入 Alembic —— 单文件四张表，
收益不抵复杂度。破坏性变更直接删库重建（``data/`` 已 gitignore）。
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from pathlib import Path

import aiosqlite

logger = logging.getLogger("evaluator.db")

SCHEMA_VERSION = 7

SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS task (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    status      TEXT NOT NULL
                CHECK (status IN ('pending','running','completed','failed','cancelled')),
    model_id    TEXT NOT NULL,
    dataset_id  TEXT NOT NULL,
    backend     TEXT NOT NULL DEFAULT 'auto',
    total       INTEGER NOT NULL DEFAULT -1,
    error       TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    started_at  TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_task_status_created ON task (status, created_at DESC);

CREATE TABLE IF NOT EXISTS task_result (
    task_id     TEXT NOT NULL REFERENCES task(id) ON DELETE CASCADE,
    idx         INTEGER NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('pending','done','failed','skipped')),
    output      TEXT,
    score       REAL,
    error       TEXT,
    finished_at TEXT,
    PRIMARY KEY (task_id, idx)
);
CREATE INDEX IF NOT EXISTS idx_result_score ON task_result (task_id, score DESC);

CREATE TABLE IF NOT EXISTS task_event (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id    TEXT NOT NULL REFERENCES task(id) ON DELETE CASCADE,
    kind       TEXT NOT NULL,
    detail     TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_event_task ON task_event (task_id, id);

CREATE TABLE IF NOT EXISTS report (
    task_id    TEXT PRIMARY KEY REFERENCES task(id) ON DELETE CASCADE,
    task_name  TEXT NOT NULL,
    metrics    TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS setting (
    scope      TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (scope, key)
);
"""

#: v1 -> v2：把 prompt 模板、生成参数、指标列表与聚合方式冻结到任务上，
#: 让评测结果可复现；``task_result`` 增 ``scores`` 存逐指标分数，
#: ``score`` 只保留按聚合方式算出的最终分。
#:
#: SQLite 的 ``ADD COLUMN`` 要求 DEFAULT 为常量，故 JSON 默认值写成字面量。
#: 新列追加在表尾，现有代码用具名 INSERT 与 ``row["key"]`` 读取，无需改写语句。
SCHEMA_V2 = """
ALTER TABLE task ADD COLUMN prompt_template   TEXT NOT NULL DEFAULT '';
ALTER TABLE task ADD COLUMN metrics           TEXT NOT NULL DEFAULT '["exact_match"]';
ALTER TABLE task ADD COLUMN score_aggregation TEXT NOT NULL DEFAULT '{"method":"mean"}';
ALTER TABLE task ADD COLUMN max_tokens        INTEGER;
ALTER TABLE task ADD COLUMN temperature       REAL;
ALTER TABLE task ADD COLUMN top_p             REAL;
ALTER TABLE task ADD COLUMN enable_thinking   INTEGER NOT NULL DEFAULT 1;
ALTER TABLE task_result ADD COLUMN scores     TEXT;
"""

#: v2 -> v3：让 MapFinBen 的评测口径落地。
#:
#: - ``task_result.extracted`` 存逐样本的抽取结果（预测标签 + 正确标签）。
#:   weighted-F1 / MCC 这类语料级指标要靠它重建混淆矩阵 —— 把语料级分数逐样本
#:   存下来没有意义（每个样本都等于全体的分数），不存又算不出来。
#: - ``task.task_profile`` 覆盖数据集自带的 ``mapfin_task``，让「用 MapFinBen
#:   的口径评一个普通数据集」成为可能。空串 = 按数据集自动识别。
SCHEMA_V3 = """
ALTER TABLE task_result ADD COLUMN extracted   TEXT;
ALTER TABLE task ADD COLUMN task_profile        TEXT NOT NULL DEFAULT '';
"""

#: user_version -> 迁移 DDL 列表。按序执行。
SCHEMA_V4 = """
ALTER TABLE task ADD COLUMN scoring_protocol TEXT NOT NULL DEFAULT 'openeval-v1';
"""

SCHEMA_V5 = "ALTER TABLE task ADD COLUMN runtime_config TEXT NOT NULL DEFAULT '{}';"
SCHEMA_V6 = """
ALTER TABLE task_result ADD COLUMN input_snapshot TEXT;
ALTER TABLE task_result ADD COLUMN input_hash TEXT;
"""
SCHEMA_V7 = "ALTER TABLE task_result ADD COLUMN generation TEXT;"
MIGRATIONS: dict[int, str] = {
    0: SCHEMA_V1,
    1: SCHEMA_V2,
    2: SCHEMA_V3,
    3: SCHEMA_V4,
    4: SCHEMA_V5,
    5: SCHEMA_V6,
    6: SCHEMA_V7,
}


class DatabaseError(RuntimeError):
    """数据库层面的失败。"""


class SchemaTooNewError(DatabaseError):
    """库的版本比当前代码新，拒绝写入以免破坏。"""


async def connect(path: Path | str) -> aiosqlite.Connection:
    """打开连接并执行迁移。可重复调用（幂等）。"""
    db_path = Path(path)
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = await aiosqlite.connect(str(db_path))
    conn.row_factory = aiosqlite.Row
    # WAL 允许读写并行；foreign_keys 必须显式开启，SQLite 默认关闭。
    await conn.execute("PRAGMA foreign_keys = ON")
    await conn.execute("PRAGMA journal_mode = WAL")
    await conn.execute("PRAGMA busy_timeout = 5000")
    await migrate(conn)
    await conn.commit()
    return conn


def _split_statements(ddl: str) -> list[str]:
    """按分号切分 DDL，跳过空语句。

    用 ``sqlite3.complete_statement`` 判断语句是否结束，避免把字符串字面量里的
    分号误当作分隔符（``DEFAULT '{"method":"mean"}'`` 就有这种风险）。
    """
    statements: list[str] = []
    buffer = ""
    for line in ddl.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            stripped = buffer.strip()
            if stripped:
                statements.append(stripped)
            buffer = ""
    tail = buffer.strip()
    if tail:
        statements.append(tail)
    return statements


async def _apply_ddl(conn: aiosqlite.Connection, ddl: str) -> None:
    """逐条执行 DDL，使迁移可安全重放。

    ``CREATE TABLE IF NOT EXISTS`` 天然幂等，但 ``ALTER TABLE ADD COLUMN`` 没有
    ``IF NOT EXISTS`` 变体。若迁移执行到一半进程被杀，``user_version`` 尚未推进，
    重启后重放同一条DDL 会报 "duplicate column name"。这说明该列已经建好，
    跳过即可 —— 逐条执行让"迁移到一半"的库能自愈。
    """
    for statement in _split_statements(ddl):
        try:
            await conn.execute(statement)
        except sqlite3.OperationalError as exc:
            if "duplicate column name" in str(exc).lower():
                logger.warning("迁移跳过已存在的列：%.60s", statement)
                continue
            raise


async def migrate(conn: aiosqlite.Connection) -> int:
    """按 ``user_version`` 顺序应用迁移，返回最终版本。"""
    cursor = await conn.execute("PRAGMA user_version")
    row = await cursor.fetchone()
    current = int(row[0]) if row else 0
    await cursor.close()

    if current > SCHEMA_VERSION:
        raise SchemaTooNewError(
            f"数据库版本 {current} 高于当前代码支持的 {SCHEMA_VERSION}，"
            "拒绝写入。请升级代码或删除数据库重建。"
        )

    for version in range(current, SCHEMA_VERSION):
        ddl = MIGRATIONS.get(version)
        if ddl is None:
            raise DatabaseError(f"缺少从版本 {version} 到 {version + 1} 的迁移")
        logger.info("应用迁移 %s -> %s", version, version + 1)
        await _apply_ddl(conn, ddl)
        await conn.commit()
        # PRAGMA 不支持参数绑定，version 来自内部常量而非用户输入。
        await conn.execute(f"PRAGMA user_version = {version + 1}")
        await conn.commit()

    return SCHEMA_VERSION


async def get_user_version(conn: aiosqlite.Connection) -> int:
    cursor = await conn.execute("PRAGMA user_version")
    row = await cursor.fetchone()
    await cursor.close()
    return int(row[0]) if row else 0


class Database:
    """持有单连接并串行化写入。

    SQLite 同一时刻只允许一个写事务。这里用一把锁把仓储层的写操作排队，
    避免 ``database is locked``；读操作走同一连接以复用 WAL 快照。
    """

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def is_connected(self) -> bool:
        return self._conn is not None

    async def connect(self) -> aiosqlite.Connection:
        if self._conn is None:
            self._conn = await connect(self._path)
        return self._conn

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def lock(self) -> asyncio.Lock:
        """写操作的串行化锁。"""
        return self._lock

    def connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise DatabaseError("尚未连接，请先await db.connect()")
        return self._conn

    async def __aenter__(self) -> Database:
        await self.connect()
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.close()
