"""外部来源登记、模型发现与带鉴权的协议适配；密钥不进入任务快照。"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from common.secrets import PREFIX, SecretBox, mask_secret

from ..config import settings

API_TYPES = {"openai", "openeval", "ollama"}


class SourceError(ValueError):
    """可直接展示的来源错误，禁止附带远端响应或请求头。"""


class ModelSourceService:
    def __init__(self, db: sqlite3.Connection) -> None:
        self.db = db
        self.pending: dict[str, dict[str, Any]] = {}
        db.execute("""CREATE TABLE IF NOT EXISTS model_source (
            id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            endpoint TEXT NOT NULL, api_type TEXT NOT NULL, api_key TEXT NOT NULL,
            created_at TEXT NOT NULL, models TEXT NOT NULL DEFAULT '[]')""")
        db.commit()
        database = next((row[2] for row in db.execute("PRAGMA database_list")
                         if row[1] == "main"), "")
        self.secrets = SecretBox(Path(database).with_suffix(".secrets.key") if database else None)
        # New rows are encrypted; legacy values migrate atomically at service startup.
        stored = db.execute("SELECT id,api_key FROM model_source").fetchall()
        # Never generate a replacement key when existing ciphertext needs the original key.
        for _, value in stored:
            if value.startswith(PREFIX):
                self.secrets.decrypt(value)
        for source_id, value in stored:
            if value and not value.startswith(PREFIX):
                db.execute("UPDATE model_source SET api_key=? WHERE id=?",
                           (self.secrets.encrypt(value), source_id))
        db.commit()

    def get(self, source_id: str) -> dict[str, Any]:
        row = self.db.execute(
            "SELECT id,name,endpoint,api_type,api_key,created_at,models "
            "FROM model_source WHERE id=?",
            (source_id,),
        ).fetchone()
        if not row:
            raise SourceError("模型来源不存在")
        result = dict(zip(("id", "name", "endpoint", "api_type", "api_key", "created_at", "models"),
                          row, strict=True))
        result["models"] = json.loads(result["models"])
        result["api_key"] = self.secrets.decrypt(result["api_key"])
        return result

    @staticmethod
    def public(source: dict[str, Any]) -> dict[str, Any]:
        return {key: source[key] for key in
                ("id", "name", "endpoint", "api_type", "created_at", "models")} | {
                    "has_key": bool(source["api_key"]),
                    "api_key_masked": mask_secret(source["api_key"]),
                }

    def list_sources(self) -> list[dict[str, Any]]:
        return [self.public(self.get(row[0])) for row in self.db.execute(
            "SELECT id FROM model_source ORDER BY created_at,id",
        ).fetchall()]

    @staticmethod
    def normalize(name: str, endpoint: str, api_type: str, api_key: str) -> dict[str, str]:
        name, endpoint, api_key = name.strip(), endpoint.strip().rstrip("/"), api_key.strip()
        if not name or len(name) > 100:
            raise SourceError("请填写 1～100 字的来源名称")
        try:
            url = httpx.URL(endpoint)
        except (httpx.InvalidURL, ValueError) as exc:
            raise SourceError("请输入有效的 HTTP(S) API 地址") from exc
        if (url.scheme not in {"http", "https"} or not url.host or url.username or url.password
                or url.query or url.fragment):
            raise SourceError("API 地址须为 HTTP(S) 地址，不能包含账号、密码、查询参数或片段")
        if api_type not in API_TYPES:
            raise SourceError("请选择支持的 API 类型")
        if len(api_key) > 4096 or any(not 32 <= ord(char) < 127 for char in api_key):
            raise SourceError("API Key 格式无效")
        if api_type == "openai" and not api_key:
            raise SourceError("请输入 API Key；无鉴权服务可选择其他 API 类型")
        return {"name": name, "endpoint": str(url).rstrip("/"),
                "api_type": api_type, "api_key": api_key}

    @staticmethod
    def prefix(source: dict[str, Any]) -> str:
        base = source["endpoint"]
        if source["api_type"] == "ollama":
            return base.removesuffix("/api").removesuffix("/v1") + "/api"
        if source["api_type"] == "openeval" or httpx.URL(base).path in {"", "/"}:
            return base if base.endswith("/v1") else base + "/v1"
        return base

    async def request(
        self, source: dict[str, Any], method: str, path: str, body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {source['api_key']}"} if source["api_key"] else {}
        payload = dict(body) if body is not None else None
        omitted: list[str] = []
        try:
            # 禁止重定向，避免密钥随非预期请求转发。
            async with httpx.AsyncClient(follow_redirects=False) as client:
                while True:
                    response = await client.request(
                        method, self.prefix(source) + path, headers=headers,
                        **({"json": payload} if payload is not None else {}),
                        timeout=20 if method == "GET" else 300,
                    )
                    # 仅在接口明确拒绝采样参数、尚未生成答案时重试。
                    # 不根据模型名称猜能力，也不重试鉴权、限流或生成失败。
                    unsupported = self.unsupported_sampling_parameter(response)
                    if (source["api_type"] != "openai" or method != "POST"
                            or path != "/chat/completions" or payload is None
                            or unsupported not in payload or unsupported in omitted):
                        break
                    payload.pop(unsupported)
                    omitted.append(unsupported)
            if not response.is_success:
                if response.status_code in {401, 403}:
                    raise SourceError("鉴权失败，请检查 API Key 与访问权限")
                raise SourceError(f"来源返回 HTTP {response.status_code}，请检查地址与 API 类型")
            data = response.json()
            if not isinstance(data, dict):
                raise SourceError("来源返回的数据格式无效")
            if omitted:
                data["openeval_omitted_parameters"] = omitted
            return data
        except httpx.TimeoutException as exc:
            raise SourceError("连接或请求超时，请稍后重试") from exc
        except httpx.RequestError as exc:
            raise SourceError("无法连接来源，请检查 API 地址与网络") from exc
        except (ValueError, TypeError) as exc:
            if isinstance(exc, SourceError):
                raise
            raise SourceError("来源未返回有效的 JSON 数据，请检查 API 类型") from exc

    @staticmethod
    def unsupported_sampling_parameter(response: httpx.Response) -> str | None:
        """只读取结构化错误中的安全字段，不回显远端错误或敏感信息。"""
        if response.status_code != 400:
            return None
        try:
            error = response.json().get("error")
        except (ValueError, AttributeError):
            return None
        if (isinstance(error, dict) and error.get("code") == "unsupported_parameter"
                and error.get("param") in ("top_p", "temperature")):
            return error["param"]
        return None

    async def discover(self, source: dict[str, Any]) -> list[dict[str, str]]:
        ollama = source["api_type"] == "ollama"
        data = await self.request(source, "GET", "/tags" if ollama else "/models")
        rows = data.get("models" if ollama else "data")
        if not isinstance(rows, list):
            raise SourceError("接口未返回有效的模型列表，请检查 API 类型")
        found: dict[str, dict[str, str]] = {}
        for row in rows:
            if not isinstance(row, dict):
                raise SourceError("模型列表格式无效")
            model_id = (row.get("model") or row.get("name")) if ollama else row.get("id")
            if not isinstance(model_id, str) or not model_id.strip() or len(model_id) > 500:
                raise SourceError("模型列表缺少有效的模型 ID")
            found[model_id] = {"id": model_id, "owned_by": str(row.get("owned_by") or "")[:200]}
        return list(found.values())

    async def test(self, name: str, endpoint: str, api_type: str, api_key: str) -> dict[str, Any]:
        source = self.normalize(name, endpoint, api_type, api_key)
        if self.db.execute("SELECT 1 FROM model_source WHERE name=?", (source["name"],)).fetchone():
            raise SourceError("该来源名称已存在，请使用其他名称")
        models = await self.discover(source)
        now = time.monotonic()
        self.pending = {key: value for key, value in self.pending.items() if value["expires"] > now}
        if len(self.pending) >= 64:
            raise SourceError("待确认的测试过多，请稍后重试")
        receipt = uuid.uuid4().hex
        self.pending[receipt] = {"source": source, "expires": now + 600}
        return {"test_id": receipt, "model_count": len(models), "expires_in": 600,
                "message": "连接与模型列表接口测试通过"}

    def register(self, test_id: str) -> dict[str, Any]:
        receipt = self.pending.get(test_id)
        if not receipt or receipt["expires"] <= time.monotonic():
            raise SourceError("测试结果已失效，请重新测试后确认")
        source = receipt["source"] | {
            "id": uuid.uuid4().hex, "created_at": datetime.now(timezone.utc).isoformat(),
            "models": [],
        }
        try:
            self.db.execute("INSERT INTO model_source VALUES (?,?,?,?,?,?,?)", (
                source["id"], source["name"], source["endpoint"], source["api_type"],
                self.secrets.encrypt(source["api_key"]), source["created_at"], "[]",
            ))
            self.db.commit()
        except sqlite3.IntegrityError as exc:
            self.db.rollback()
            raise SourceError("该来源名称已存在，请重新登记") from exc
        self.pending.pop(test_id)
        return self.public(source)

    async def configure(self, source_id: str, models: list[dict[str, str]]) -> dict[str, Any]:
        source = self.get(source_id)
        ids = {row["id"] for row in await self.discover(source)}
        unique = {(row["id"], row["role"]) for row in models}
        if not unique or len(unique) > 500:
            raise SourceError("请选择 1～500 个模型")
        if any(model_id not in ids or role not in {"generation", "embedding"}
               for model_id, role in unique):
            raise SourceError("所选模型已不在来源列表中或用途无效，请刷新模型列表")
        source["models"] = [{"id": model_id, "role": role} for model_id, role in sorted(unique)]
        self.db.execute("UPDATE model_source SET models=? WHERE id=?", (
            json.dumps(source["models"]), source_id,
        ))
        self.db.commit()
        return self.public(source)

    async def test_model(self, source_id: str, model_id: str, role: str) -> dict[str, Any]:
        started = time.monotonic()
        try:
            result = await asyncio.wait_for(self.forward(source_id,
                "embeddings" if role == "embedding" else "chat/completions", {
                    "model": model_id,
                    **({"input": ["connection test"]} if role == "embedding" else {
                        "messages": [{"role": "user", "content": "Reply with OK."}],
                        "max_tokens": 16, "stream": False,
                    }),
                }), timeout=30)
            if role == "embedding":
                vector = result.get("data", [{}])[0].get("embedding")
                if (not isinstance(vector, list) or not vector or any(
                    isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x)
                    for x in vector
                )):
                    raise SourceError("接口未返回有效的嵌入向量")
                preview = f"返回 {len(vector)} 维嵌入向量"
            else:
                preview = result["choices"][0]["message"]["content"]
                if preview is None or preview == "":
                    preview = "接口调用成功，本次短请求未返回可见文本"
                elif not isinstance(preview, str):
                    raise SourceError("接口未返回有效的文本回复")
            return {"ok": True, "message": "模型调用成功", "preview": preview[:200],
                    "elapsed_ms": round((time.monotonic() - started) * 1000)}
        except asyncio.TimeoutError:
            return {"ok": False, "message": "模型连接测试超过 30 秒", "elapsed_ms": 30000}
        except (KeyError, IndexError, TypeError):
            return {"ok": False, "message": "接口返回格式无效",
                    "elapsed_ms": round((time.monotonic() - started) * 1000)}
        except SourceError as exc:
            return {"ok": False, "message": str(exc),
                    "elapsed_ms": round((time.monotonic() - started) * 1000)}

    def proxy_base(self, source_id: str) -> str:
        host = settings.host if settings.host not in {"0.0.0.0", "::"} else "127.0.0.1"
        if ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{settings.port}/api/model-sources/{source_id}/v1"

    def instances(self) -> list[dict[str, str]]:
        return [{"key": f"source:{source['id']}:{row['role']}:{row['id']}", "id": row["id"],
                 "endpoint": self.proxy_base(source["id"]), "api_mode": "openai",
                 "role": row["role"], "status": "configured_only", "source": "external",
                 "source_id": source["id"], "source_name": source["name"],
                 "origin_endpoint": source["endpoint"]}
                for source in self.list_sources() for row in source["models"]]

    async def forward(
        self, source_id: str, operation: str, body: dict[str, Any],
    ) -> dict[str, Any]:
        source = self.get(source_id)
        role = "embedding" if operation == "embeddings" else "generation"
        if not any(row["id"] == body.get("model") and row["role"] == role
                   for row in source["models"]):
            raise SourceError("请先在此来源中配置对应用途的模型")
        if body.get("stream"):
            raise SourceError("当前来源接入仅支持非流式请求")
        if source["api_type"] != "ollama":
            return await self.request(source, "POST", "/" + operation, body)
        if operation == "embeddings":
            data = await self.request(source, "POST", "/embed", {
                "model": body["model"], "input": body.get("input", []),
            })
            vectors = data.get("embeddings")
            if not isinstance(vectors, list):
                raise SourceError("来源未返回有效的嵌入结果")
            return {"object": "list", "model": body["model"], "data": [
                {"object": "embedding", "index": i, "embedding": vector}
                for i, vector in enumerate(vectors)
            ]}
        options = {target: body[key] for key, target in (
            ("temperature", "temperature"), ("top_p", "top_p"), ("max_tokens", "num_predict"),
        ) if body.get(key) is not None}
        data = await self.request(source, "POST", "/chat", {
            "model": body["model"], "messages": body.get("messages", []),
            "stream": False, "options": options,
        })
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise SourceError("来源未返回有效的对话结果")
        prompt, completion = data.get("prompt_eval_count", 0), data.get("eval_count", 0)
        return {"model": body["model"], "choices": [{"index": 0, "message": message,
                "finish_reason": data.get("done_reason", "stop")}], "usage": {
                    "prompt_tokens": prompt, "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                }}
