"""对外 API 的持久化配置、密钥哈希及事务配额。"""
from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from common.registry import DEFAULT_PUBLIC_API_PORT
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PublicConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    streaming_enabled: bool = False
    host: str = Field(default="0.0.0.0", pattern=r"^(0\.0\.0\.0|127\.0\.0\.1)$")
    port: int = Field(default=DEFAULT_PUBLIC_API_PORT, ge=1, le=65535, strict=True)


class KeyPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    enabled: bool = True
    quota_period_unit: Literal[
        'second','minute','hour','day','week','month','year','unlimited'] = 'day'
    quota_period_count: int = Field(default=1, ge=1, le=1000, strict=True)
    quota_mtokens: float | None = Field(default=0.1, ge=0.000001, le=1000000000,
                                       multiple_of=0.000001, allow_inf_nan=False)

    @model_validator(mode='before')
    @classmethod
    def migrate_legacy_policy(cls, value: Any) -> Any:
        if isinstance(value, dict):
            value = dict(value)
            if 'quota_mtokens' not in value:
                tokens = value.get('output_tokens_per_period',
                                   value.get('output_tokens_per_day',100000))
                value['quota_mtokens'] = None if tokens is None else tokens / 1000000
            for name in ('requests_per_minute','requests_per_day','requests_per_period',
                         'output_tokens_per_day','output_tokens_per_period','max_output_tokens'):
                value.pop(name, None)
        return value

    @property
    def quota_tokens(self) -> int | None:
        if self.quota_mtokens is None or self.quota_period_unit == 'unlimited':
            return None
        return int(Decimal(str(self.quota_mtokens)) * 1000000)

    max_concurrency: int = Field(default=1, ge=1, le=100, strict=True)


def quota_window(policy: KeyPolicy, now: float) -> tuple[float, float | None]:
    unit, count = policy.quota_period_unit, policy.quota_period_count
    seconds = {'second':1,'minute':60,'hour':3600,'day':86400,'week':604800}
    if unit == 'unlimited':
        return 0, None
    if unit in seconds:
        interval = seconds[unit] * count
        start = (now // interval) * interval
        return start, start + interval
    date = datetime.fromtimestamp(now, timezone.utc)
    months = count * (12 if unit == 'year' else 1)
    index = ((date.year - 1970) * 12 + date.month - 1) // months * months
    def timestamp(value: int) -> float:
        year, month = divmod(value, 12)
        return datetime(1970 + year, month + 1, 1, tzinfo=timezone.utc).timestamp()
    return timestamp(index), timestamp(index + months)


class AccessError(Exception):
    def __init__(self, status: int, message: str, code: str) -> None:
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


class PublicStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS api_key (
                    id TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL, prefix TEXT NOT NULL,
                    policy TEXT NOT NULL, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS request (
                    id TEXT PRIMARY KEY, key_id TEXT NOT NULL, started REAL NOT NULL,
                    day INTEGER NOT NULL, status TEXT NOT NULL, reserved INTEGER NOT NULL,
                    prompt INTEGER NOT NULL DEFAULT 0, completion INTEGER NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS request_key_time ON request(key_id, started);
                CREATE INDEX IF NOT EXISTS request_key_day ON request(key_id, day);
            """)
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def config(self) -> PublicConfig:
        if not self.path.exists():
            return PublicConfig()
        with self.connect() as db:
            row = db.execute("SELECT value FROM config WHERE id=1").fetchone()
            return PublicConfig.model_validate_json(row[0]) if row else PublicConfig()

    def save_config(self, config: PublicConfig) -> None:
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO config VALUES (1,?)", (config.model_dump_json(),))

    def create_key(self, policy: KeyPolicy) -> dict[str, Any]:
        secret = "sk-ope-" + secrets.token_urlsafe(32)
        key_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO api_key VALUES (?,?,?,?,?)", (
                key_id, hashlib.sha256(secret.encode()).hexdigest(), secret[:12],
                policy.model_dump_json(), time.time(),
            ))
        return {"id": key_id, "api_key": secret, **policy.model_dump()}

    def update_key(self, key_id: str, policy: KeyPolicy) -> None:
        with self.connect() as db:
            if not db.execute("UPDATE api_key SET policy=? WHERE id=?",
                              (policy.model_dump_json(), key_id)).rowcount:
                raise AccessError(404, "密钥不存在", "not_found")

    def keys(self) -> list[dict[str, Any]]:
        now = time.time()
        with self.connect() as db:
            result = []
            for key in db.execute("SELECT id,prefix,policy,created FROM api_key ORDER BY created"):
                policy = KeyPolicy.model_validate_json(key['policy'])
                start, end = quota_window(policy, now)
                rows = db.execute("""SELECT COUNT(*),COALESCE(SUM(prompt),0),
                    COALESCE(SUM(completion),0),COALESCE(SUM(reserved),0),
                    COALESCE(SUM(status='running'),0),COALESCE(SUM(status='failed'),0)
                    FROM request WHERE key_id=? AND started>=? AND started<?""",
                    (key["id"], start, end or 1e20)).fetchone()
                result.append({"id": key["id"], "prefix": key["prefix"],
                               "created_at": key["created"], **policy.model_dump(),
                               "period_started_at": start, "resets_at": end,
                               "usage": dict(zip(("requests", "prompt_tokens", "output_tokens",
                                                  "reserved_tokens", "active", "failed"),
                                                 rows))})
            for item in result:
                item['usage']['total_tokens'] = (item['usage']['prompt_tokens']
                                                  + item['usage']['output_tokens'])
                item['usage']['active'] = db.execute(
                    "SELECT COUNT(*) FROM request WHERE key_id=? AND status='running'",
                    (item['id'],)).fetchone()[0]
            return result

    def authenticate(self, authorization: str) -> tuple[str, KeyPolicy]:
        scheme, _, secret = authorization.partition(" ")
        if scheme.lower() != "bearer" or not secret or len(secret) > 512:
            raise AccessError(401, "需要有效的 Bearer API Key", "invalid_api_key")
        digest = hashlib.sha256(secret.encode()).hexdigest()
        with self.connect() as db:
            key = db.execute("SELECT id,policy FROM api_key WHERE digest=?", (digest,)).fetchone()
        if not key:
            raise AccessError(401, "API Key 无效或已停用", "invalid_api_key")
        policy = KeyPolicy.model_validate_json(key["policy"])
        if not policy.enabled:
            raise AccessError(401, "API Key 无效或已停用", "invalid_api_key")
        return key["id"], policy

    def reserve(self, key_id: str, output: int, now: float | None = None,
                *, prompt: int = 0) -> str:
        now = time.time() if now is None else now
        day = int(now // 86400)
        with self.connect() as db:
            row = db.execute("SELECT policy FROM api_key WHERE id=?", (key_id,)).fetchone()
            if not row:
                raise AccessError(401, "API Key 无效", "invalid_api_key")
            policy = KeyPolicy.model_validate_json(row[0])
            if not policy.enabled:
                raise AccessError(401, "API Key 已停用", "invalid_api_key")
            if output < 0 or prompt < 0:
                raise AccessError(400, "Token 数不能为负数", "invalid_request_error")
            start, end = quota_window(policy, now)
            tokens = db.execute("""SELECT COALESCE(SUM(prompt+completion+reserved),0)
                FROM request WHERE key_id=? AND started>=? AND started<?""",
                (key_id, start, end or 1e20)).fetchone()[0]
            active = db.execute("SELECT COUNT(*) FROM request WHERE key_id=? AND status='running'",
                                (key_id,)).fetchone()[0]
            if ((policy.quota_tokens is not None and tokens + prompt + output > policy.quota_tokens)
                    or active >= policy.max_concurrency):
                raise AccessError(429, "已达到密钥的额度或并发限制", "rate_limit_exceeded")
            request_id = uuid.uuid4().hex
            db.execute("INSERT INTO request(id,key_id,started,day,status,reserved) "
                       "VALUES (?,?,?,?,'running',?)",
                       (request_id, key_id, now, day, prompt + output))
            return request_id

    def reserve_prompt(self, request_id: str, prompt: int) -> None:
        with self.connect() as db:
            request = db.execute("SELECT * FROM request WHERE id=?", (request_id,)).fetchone()
            if not request or request['status'] != 'running':
                raise AccessError(400, '请求预扣记录无效', 'invalid_request_error')
            row = db.execute('SELECT policy FROM api_key WHERE id=?',
                             (request['key_id'],)).fetchone()
            policy = KeyPolicy.model_validate_json(row[0])
            if not policy.enabled:
                raise AccessError(401, 'API Key 已停用', 'invalid_api_key')
            start, end = quota_window(policy, request['started'])
            tokens = db.execute("""SELECT COALESCE(SUM(prompt+completion+reserved),0)
                FROM request WHERE key_id=? AND started>=? AND started<?""",
                (request['key_id'], start, end or 1e20)).fetchone()[0]
            if policy.quota_tokens is not None and tokens + prompt > policy.quota_tokens:
                raise AccessError(429, '输入与输出所需额度不足', 'rate_limit_exceeded')
            db.execute('UPDATE request SET reserved=reserved+? WHERE id=?', (prompt,request_id))

    def finish(self, request_id: str, prompt: int = 0, completion: int = 0,
               *, failed: bool = False, uncertain: bool = False) -> None:
        with self.connect() as db:
            # 未知消耗保留预扣，防止超时、断连或重启绕过每日预算。
            db.execute("UPDATE request SET status=?,prompt=?,completion=?,"
                       "reserved=CASE WHEN ? THEN reserved ELSE 0 END WHERE id=?",
                       ("failed" if failed else "completed", prompt, completion,
                        uncertain, request_id))

    def recover(self) -> None:
        if self.path.exists():
            with self.connect() as db:
                db.execute("UPDATE request SET status='failed' WHERE status='running'")
