"""统一任务调度与持久化；业务执行器仍经 HTTP 调用，使用独立数据库。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .download_service import DownloadService
from .model_service import ModelService
from .model_source_service import ModelSourceService
from .task_service import TaskService

KINDS = {"download", "deploy", "unload", "connect", "evaluation", "report", "chat", "data_mapping"}
TERMINAL = {"completed", "failed", "cancelled", "blocked"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobStore:
    def __init__(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.in_transaction = False
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS job (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS resource (id TEXT PRIMARY KEY, body TEXT NOT NULL)"
        )
        self.db.commit()

    def all(self) -> list[dict[str, Any]]:
        return sorted(
            (json.loads(row[0]) for row in self.db.execute("SELECT body FROM job")),
            key=lambda row: row["created_at"],
            reverse=True,
        )

    def get(self, job_id: str) -> dict[str, Any]:
        row = self.db.execute("SELECT body FROM job WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise KeyError(job_id)
        return json.loads(row[0])

    def save(self, job: dict[str, Any], **changes: Any) -> dict[str, Any]:
        existing = self.db.execute("SELECT body FROM job WHERE id=?", (job["id"],)).fetchone()
        if existing:
            job = json.loads(existing[0])
        changed = any(job.get(key) != value for key, value in changes.items())
        if changes and not changed:
            return job
        previous = job.get("status")
        job.update(changes)
        job["updated_at"] = now()
        if previous != job["status"] or not job.get("events"):
            job.setdefault("events", []).append(
                {
                    "time": now(),
                    "status": job["status"],
                    "message": job.get("error") or job.get("stage", ""),
                }
            )
        if job["status"] in TERMINAL:
            job["finished_at"] = job.get("finished_at") or now()
        self.db.execute(
            "INSERT OR REPLACE INTO job VALUES (?,?)",
            (job["id"], json.dumps(job, ensure_ascii=False)),
        )
        if not self.in_transaction:
            self.db.commit()
        return job

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self.db.execute("BEGIN IMMEDIATE")
        self.in_transaction = True
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        finally:
            self.in_transaction = False

    def close(self) -> None:
        self.db.close()


class JobService:
    def __init__(self, store: JobStore) -> None:
        self.store = store
        self.sources = ModelSourceService(store.db)
        from .evaluation_plan_service import EvaluationPlanService
        self.plans = EvaluationPlanService(self)
        self.downloads = DownloadService()
        self.models = ModelService()
        self.evaluations = TaskService()
        self.workers: dict[str, asyncio.Task] = {}
        self.model_lock = asyncio.Lock()
        self._loaded_local_key = ""
        self.closing = False

    async def library(self) -> dict[str, Any]:
        downloaded, scanned = await asyncio.gather(
            self.downloads.local("model"), self.models.get_model_dir()
        )
        models: dict[str, dict] = {}
        for row in downloaded.get("repos", []):
            models[row["path"]] = {**row, "source": "download", "valid": bool(row.get("weights"))}
        for row in scanned.get("models", []):
            models[row["path"]] = {**models.get(row["path"], {}), **row, "source": "local"}
        return {"models": list(models.values()), "directory": scanned.get("directory", ""),
                "warnings": [str(item["error"]) for item in (downloaded, scanned)
                             if item.get("error")]}

    async def instances(self) -> dict[str, Any]:
        import asyncio
        import json

        svc = self
        runtime, model_rows, info, library = await asyncio.gather(
            svc.models.get_runtime(), svc.models.list_models(),
            svc.evaluations._request("GET", "/info"), svc.library(),
        )
        rows = [json.loads(row[0]) for row in svc.store.db.execute("SELECT body FROM resource")]
        rows.extend(svc.sources.instances())
        names = [row.get("name") or Path(row["path"]).name for row in library["models"]]
        local_names = set()
        for model, name in zip(library["models"], names, strict=True):
            local_names.add(name)
            duplicate = names.count(name) > 1
            digest = hashlib.sha256(str(Path(model["path"]).resolve()).encode()).hexdigest()[:12]
            suffix = ":" + digest
            key = f"local:{name}" + (suffix if duplicate else "")
            ready = (runtime.get("ready") and runtime.get("model") == name
                     and (not duplicate or self._loaded_local_key == key))
            rows.append({"key": key, "id": name, "model_path": model["path"],
                         "valid": model.get("valid", True), "endpoint": svc.models._endpoint,
                         "api_mode": "openeval", "role": "generation", "source": "local",
                         "status": "ready" if ready else "not_loaded"})
        if runtime.get("ready"):
            for model in model_rows:
                if model.get("id") == runtime.get("model") and model["id"] not in local_names:
                    rows.append({"key": f"local:{model['id']}", "id": model["id"],
                                 "endpoint": svc.models._endpoint, "api_mode": "openeval",
                                 "role": "generation", "status": "ready", "source": "local"})
        if info.get("llm_model_id"):
            rows.append(
                {
                    "key": "configured-generation",
                    "id": info["llm_model_id"],
                    "endpoint": info["llm_base_url"],
                    "api_mode": info.get("llm_api_mode", "openeval"),
                    "role": "generation",
                    "status": "configured_only",
                    "source": "configuration",
                }
            )
        if info.get("embedding_base_url"):
            rows.append(
                {
                    "key": "configured-embedding",
                    "id": info["embedding_model"],
                    "endpoint": info["embedding_base_url"],
                    "api_mode": "openai",
                    "role": "embedding",
                    "status": "configured_only",
                    "source": "configuration",
                }
            )
        return {
            "instances": rows,
            "runtime": runtime,
            "warnings": [str(item["error"]) for item in (runtime, info) if item.get("error")],
        }

    def submit(
        self,
        kind: str,
        payload: dict[str, Any],
        name: str = "",
        depends_on: list[str] | None = None,
        parent_id: str | None = None,
        *, schedule: bool = True,
    ) -> dict[str, Any]:
        if kind not in KINDS:
            raise ValueError("未知任务类型")
        if self.closing:
            raise ValueError("任务中心正在关闭")
        if sum(job["status"] not in TERMINAL for job in self.store.all()) >= 100:
            raise ValueError("任务中心队列已满")
        for dependency in depends_on or []:
            self.store.get(dependency)
        # 配置仅允许业务字段；凭据由服务配置管理，不存入任务记录。
        allowed = {
            "data_mapping": {"root", "file", "record_path", "fingerprint", "rules", "dataset_id",
                             "output_format"},
            "download": {
                "repo_id", "kind", "allow_patterns", "revision", "selected_files", "source",
                "reference_source", "reference_sha", "expected_sha",
            },
            "deploy": {
                "model_name",
                "model_path",
                "engine",
                "device_map",
                "torch_dtype",
                "lm_eval_trust_remote_code",
                "load_in_8bit",
                "load_in_4bit",
                "tensor_parallel_size",
                "dtype",
                "gpu_memory_utilization",
                "max_model_len",
            },
            "unload": set(),
            "report": {"task_id"},
            "chat": {"messages", "model", "max_tokens", "temperature", "top_p", "top_k",
                     "reasoning_effort", "enable_thinking",
                     "runtime_config"},
            "connect": {"model_id", "endpoint", "api_mode", "role"},
            "evaluation": {
                "name",
                "backend",
                "model_id",
                "dataset_id",
                "prompt_template",
                "metrics",
                "score_aggregation",
                "max_tokens",
                "temperature",
                "top_p",
                "enable_thinking",
                "task_profile",
                "scoring_protocol",
                "runtime_config",
                "task_id",
            },
        }[kind]
        if set(payload) - allowed:
            raise ValueError("任务含不支持的参数")
        urls = [payload["endpoint"]] if kind == "connect" and "endpoint" in payload else []
        runtime = payload.get("runtime_config", {})
        if not isinstance(runtime, dict) or set(runtime) - {
            "model_base_url",
            "api_mode",
            "embedding_base_url",
            "embedding_model",
            "metric_scripts", "task_kind", "definition_snapshot", "batch_id", "metric_definitions",
            "local_model_key", "sample_selection", "dataset_fingerprint", "execution_mode",
            "generation_config", "metric_configs", "plugins",
        }:
            raise ValueError("不支持的模型运行配置")
        if kind == "chat" and (
            set(runtime) - {"model_base_url", "api_mode", "local_model_key"}
            or runtime.get("api_mode", "openeval") not in {"openeval", "openai", "openai_chat"}
        ):
            raise ValueError("不支持的对话模型配置")
        urls += [
            runtime[key] for key in ("model_base_url", "embedding_base_url") if runtime.get(key)
        ]
        for endpoint in urls:
            url = httpx.URL(endpoint)
            if (
                url.scheme not in {"http", "https"}
                or not url.host
                or url.username
                or url.password
                or url.query
                or url.fragment
            ):
                raise ValueError("服务地址必须为不含凭据的 HTTP(S) URL")
        job = {
            "id": uuid.uuid4().hex,
            "kind": kind,
            "name": name
            or payload.get("name")
            or payload.get("repo_id")
            or payload.get("model_name")
            or kind,
            "payload": payload,
            "status": "pending",
            "progress": 0,
            "stage": "等待执行",
            "error": None,
            "warning": None,
            "native_id": payload.get("task_id") if kind == "evaluation" else None,
            "artifact": None,
            "depends_on": depends_on or [],
            "parent_id": parent_id,
            "created_at": now(),
            "started_at": None,
            "finished_at": None,
            "cancel_requested": False,
            "events": [],
        }
        self.store.save(job)
        if kind == "evaluation" and payload.get("task_id"):
            self.store.save(job, resume=True)
        if schedule:
            self.schedule(job["id"])
        return job

    def schedule(self, job_id: str) -> None:
        self.workers[job_id] = asyncio.create_task(self._run(job_id))
        self.workers[job_id].add_done_callback(lambda _: self.workers.pop(job_id, None))

    async def restore(self) -> None:
        for job in self.store.all():
            if job["status"] in TERMINAL:
                continue
            if job["native_id"] or not job["started_at"]:
                self.schedule(job["id"])
            else:
                self.store.save(
                    job,
                    status="failed",
                    error="提交过程中服务重启，执行结果不确定；请检查下游状态后重试",
                )

    async def import_history(self) -> None:
        known = {(row["kind"], row["native_id"]) for row in self.store.all()}
        try:
            download_rows, evaluation_rows = await asyncio.wait_for(
                asyncio.gather(self.downloads.tasks(), self.evaluations.list_tasks(limit=1000)),
                timeout=2,
            )
        except TimeoutError:
            return
        for kind, source in (("download", download_rows), ("evaluation", evaluation_rows)):
            for native in source.get("tasks", []):
                current = self.store.all()
                known.update((row["kind"], row["native_id"]) for row in current)
                if any(
                    row["kind"] == kind and row["status"] not in TERMINAL and not row["native_id"]
                    for row in current
                ):
                    continue
                if (kind, native["id"]) in known:
                    continue
                state = {"done": "completed"}.get(native["status"], native["status"])
                if (
                    state == "pending"
                    and kind == "evaluation"
                    and native["id"] not in source.get("active", [])
                ):
                    state = "failed"
                    message = "历史任务尚未提交运行，可点击续评"
                else:
                    message = native.get("error")
                payload = (
                    {
                        "repo_id": native["repo_id"],
                        "kind": native.get("kind", "model"),
                        "revision": native.get("revision", ""),
                        "allow_patterns": native.get("allow_patterns", []),
                    }
                    if kind == "download"
                    else {"task_id": native["id"]}
                )
                job = {
                    "id": f"{kind}-{native['id']}",
                    "kind": kind,
                    "name": native.get("name") or native.get("repo_id") or native["id"],
                    "payload": payload,
                    "native_id": native["id"],
                    "status": state,
                    "progress": native.get("progress", native.get("percent", 0)),
                    "stage": "历史任务",
                    "error": message,
                    "warning": None,
                    "artifact": None,
                    "depends_on": [],
                    "parent_id": None,
                    "cancel_requested": False,
                    "events": [],
                    "created_at": native.get("created_at")
                    if isinstance(native.get("created_at"), str)
                    else now(),
                    "started_at": native.get("started_at"),
                    "finished_at": native.get("finished_at"),
                }
                self.store.save(job)
                if state not in TERMINAL:
                    self.schedule(job["id"])

    async def close(self) -> None:
        self.closing = True
        workers = list(self.workers.values())
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        self.store.close()

    async def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.store.get(job_id)
        if job["status"] in TERMINAL:
            return job
        if job["kind"] in {"report", "data_mapping"} and job["started_at"]:
            raise ValueError("报告重算或数据集写入已开始，无法取消")
        if not job["started_at"]:
            return self.store.save(job, status="cancelled", stage="已取消")
        if job.get("loading_local_model"):
            state = await self.models.get_runtime()
            if state.get("busy"):
                self.checked(await self.models.unload_model())
        if job["kind"] == "chat":
            worker = self.workers.get(job_id)
            if worker:
                worker.cancel()
            return self.store.save(job, status="cancelled", stage="已取消本地等待")
        result: dict = {}
        native = job["native_id"]
        if native:
            if job["kind"] == "download":
                result = await self.downloads.cancel(native)
            elif job["kind"] == "evaluation":
                result = await self.evaluations.cancel_task(native)
            elif job["kind"] in {"deploy", "unload"}:
                result = await self.models.unload_model()
        if result.get("error"):
            raise ValueError(str(result["error"]))
        return self.store.save(self.store.get(job_id), cancel_requested=True, stage="正在取消")

    def retry(self, job_id: str) -> dict[str, Any]:
        old = self.store.get(job_id)
        if old["status"] not in {"failed", "cancelled", "blocked"}:
            raise ValueError("只能重试失败、取消或阻塞的任务")
        job = self.submit(old["kind"], old["payload"], old["name"], old["depends_on"], old["id"])
        # 评测沿用原始任务和逐样本检查点；重试记录另有统一任务 ID。
        if old["kind"] == "evaluation" and old["native_id"]:
            self.store.save(job, native_id=old["native_id"], resume=True)
        return self.store.get(job["id"])

    @staticmethod
    def checked(result: dict[str, Any]) -> dict[str, Any]:
        if result.get("error"):
            raise ValueError(str(result["error"]))
        return result

    async def _run(self, job_id: str) -> None:
        try:
            while True:
                job = self.store.get(job_id)
                if job["status"] in TERMINAL:
                    return
                dependencies = [self.store.get(dep) for dep in job["depends_on"]]
                if any(dep["status"] in {"failed", "cancelled", "blocked"} for dep in dependencies):
                    self.store.save(job, status="blocked", error="前置任务未成功完成")
                    return
                if all(dep["status"] == "completed" for dep in dependencies):
                    break
                self.store.save(job, status="waiting", stage="等待前置任务")
                await asyncio.sleep(1)
            if job["kind"] in {"deploy", "unload"} or job["payload"].get(
                "runtime_config", {}
            ).get("local_model_key"):
                self.store.save(job, status="waiting", stage="等待本地模型服务")
                await self._wait_existing_local_evaluations(job_id)
                async with self.model_lock:
                    if self.store.get(job_id)["status"] not in TERMINAL:
                        if await self._ensure_local_model(job_id):
                            await self._execute(job_id)
            else:
                await self._execute(job_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            job = self.store.get(job_id)
            if job["status"] not in TERMINAL:
                self.store.save(job, status="failed", error=str(exc), stage="执行失败")

    async def _wait_existing_local_evaluations(self, job_id: str) -> None:
        """重连时先恢复已有本地评测，未加载的后续模型在锁外等待。"""
        while True:
            job = self.store.get(job_id)
            if job["status"] in TERMINAL:
                return
            peers = [row for row in self.store.all() if row["id"] != job_id
                     and row["kind"] == "evaluation" and row["native_id"]
                     and row["status"] not in TERMINAL
                     and row["payload"].get("runtime_config", {}).get("local_model_key")]
            wait = False
            for peer in peers:
                result = await self.evaluations.get_task(peer["native_id"])
                status = result.get("task", {}).get("status")
                if status == "running" or (status == "pending" and (
                    not job["native_id"] or peer["created_at"] < job["created_at"]
                )):
                    wait = True
                    break
            if not wait:
                return
            await asyncio.sleep(0.5)

    async def _ensure_local_model(self, job_id: str) -> bool:
        job = self.store.get(job_id)
        runtime = job["payload"].get("runtime_config", {})
        key = runtime.get("local_model_key")
        if not key:
            return True
        if job["kind"] == "evaluation" and job["native_id"]:
            result = await self.evaluations.get_task(job["native_id"])
            if result.get("task", {}).get("status") == "completed":
                return True
            state = result.get("task", {})
            if (state.get("runtime_config", {}).get("execution_mode") == "staged"
                    and state.get("total", 0) > 0
                    and state.get("generated", 0) >= state["total"]):
                return True
            if result.get("task", {}).get("status") == "running":
                self.store.save(job, resume=False, awaiting_run=False)
        choices = (await self.instances())["instances"]
        model = next((row for row in choices
                      if row["key"] == key and row["source"] == "local"), None)
        if not model or model.get("valid") is False:
            raise ValueError("所选本地模型已不存在或文件不完整，请重新扫描模型库")
        requested_name = job["payload"].get("model_id", job["payload"].get("model"))
        if (requested_name != model["id"] or runtime.get("model_base_url", "").rstrip("/")
                != self.models._endpoint.rstrip("/")):
            raise ValueError("所选本地模型与请求来源不一致")
        started, requested = time.monotonic(), False
        while time.monotonic() - started < 600:
            current = self.store.get(job_id)
            if current["status"] in TERMINAL or current.get("cancel_requested"):
                if current["status"] not in TERMINAL:
                    self.store.save(current, status="cancelled", stage="已取消")
                return False
            state = await self.models.get_runtime()
            if state.get("status") == "unreachable":
                self.checked(state)
            if (state.get("ready") and state.get("model") == model["id"]
                    and (model["status"] == "ready" or requested)):
                self._loaded_local_key = key
                self.store.save(current, loading_local_model=False)
                return True
            if not state.get("busy"):
                if requested:
                    raise ValueError(state.get("error") or "本地模型加载未成功")
                if not model.get("model_path"):
                    raise ValueError("缺少本地模型路径，请刷新模型库")
                self.store.save(current, started_at=current["started_at"] or now(),
                                stage=f"正在加载本地模型 {model['id']}", loading_local_model=True)
                self.checked(await self.models.reload_model({
                    "model_name": model["id"], "model_path": model["model_path"], "engine": "auto"
                }))
                requested = True
            await asyncio.sleep(0.5)
        raise ValueError("本地模型加载超时，请在本地模型服务查看进度")

    async def _start_evaluation(self, job_id: str) -> bool:
        """执行器满载时等待空位；同一下游任务 ID 重复提交是幂等的。"""
        while True:
            job = self.store.get(job_id)
            if job["status"] in TERMINAL:
                return False
            if job.get("cancel_requested"):
                return True  # 继续轮询已发出的取消请求，不再尝试入队。
            result = await self.evaluations.run_task(job["native_id"])
            if result.get("retryable"):
                self.store.save(job, status="waiting", awaiting_run=True,
                                stage="等待评测执行器空位")
                await asyncio.sleep(1)
                continue
            if result.get("error"):
                state = await self.evaluations.get_task(job["native_id"])
                if state.get("task", {}).get("status") != "completed":
                    self.checked(result)
            self.store.save(job, status="running", awaiting_run=False, resume=False,
                            stage="评测执行中")
            return True

    async def _execute(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if job["status"] in TERMINAL:
            return
        kind, payload = job["kind"], job["payload"]
        self.store.save(
            job, status="running", started_at=job["started_at"] or now(), stage="提交执行器"
        )
        if not job["native_id"]:
            if kind == "data_mapping":
                result = self.checked(await self.evaluations._request(
                    "POST", "/data-mapping/build", payload=payload, timeout=300
                ))
                self.store.save(job, status="completed", progress=100,
                                stage="数据集已构建", artifact=result)
                return
            elif kind == "download":
                result = self.checked(await self.downloads.start(payload))
                self.store.save(job, native_id=result["id"])
            elif kind == "evaluation":
                result = self.checked(await self.evaluations.create_task(payload))
                self.store.save(job, native_id=result["id"], awaiting_run=True)
                if not await self._start_evaluation(job_id):
                    return
            elif kind == "deploy":
                self.checked(await self.models.reload_model(payload))
                self.store.save(
                    job, native_id=payload.get("model_name") or payload.get("model_path") or "model"
                )
            elif kind == "unload":
                self.checked(await self.models.unload_model())
                self.store.save(job, native_id="model")
            elif kind == "chat":
                result = self.checked(
                    await self.models.chat_completion(payload.get("messages", []), {
                        **payload, "runtime_config": {key: value for key, value in
                            payload.get("runtime_config", {}).items() if key != "local_model_key"}
                    })
                )
                self.store.save(
                    job,
                    status="completed",
                    progress=100,
                    stage="对话生成完成",
                    artifact={"type": "chat", "result": result},
                )
                return
            elif kind == "report":
                result = self.checked(await self.evaluations.rebuild_report(payload["task_id"]))
                self.store.save(
                    job,
                    status="completed",
                    progress=100,
                    stage="报告已生成",
                    artifact={
                        "type": "report",
                        "task_id": payload["task_id"],
                        "metrics": result.get("metrics"),
                    },
                )
                return
            elif kind == "connect":
                url = httpx.URL(payload["endpoint"])
                if (
                    url.scheme not in {"http", "https"}
                    or not url.host
                    or url.username
                    or url.password
                    or url.query
                    or url.fragment
                ):
                    raise ValueError("服务地址必须为不含凭据的 HTTP(S) URL")
                if not payload.get("model_id", "").strip():
                    raise ValueError("必须提供模型 ID")
                if payload.get("role", "generation") not in {"generation", "embedding"}:
                    raise ValueError("不支持的模型用途")
                if payload.get("api_mode", "openai_chat") not in {
                    "openeval",
                    "openai",
                    "openai_chat",
                }:
                    raise ValueError("不支持的 API 模式")
                resource = {
                    "key": job_id,
                    "id": payload["model_id"],
                    "endpoint": str(url).rstrip("/"),
                    "api_mode": payload.get("api_mode", "openai_chat"),
                    "role": payload.get("role", "generation"),
                    "status": "configured_only",
                    "source": "external",
                }
                self.store.db.execute(
                    "INSERT OR REPLACE INTO resource VALUES (?,?)", (job_id, json.dumps(resource))
                )
                self.store.db.commit()
                self.store.save(
                    job,
                    status="completed",
                    progress=100,
                    stage="外部接口配置已登记（待实际调用验证）",
                    artifact=resource,
                )
                return
        elif job.get("resume") or job.get("awaiting_run"):
            if not await self._start_evaluation(job_id):
                return
        job = self.store.get(job_id)
        if job["cancel_requested"]:
            await self.cancel(job_id)
        while True:
            job = self.store.get(job_id)
            if job["status"] in TERMINAL:
                return
            if kind == "download":
                result = await self.downloads.task(job["native_id"])
            elif kind == "evaluation":
                result = await self.evaluations.get_task(job["native_id"])
            else:
                result = await self.models.get_runtime()
            if result.get("error") and (
                kind in {"download", "evaluation"} or result.get("status") == "unreachable"
            ):
                message = str(result["error"])
                if "not found" in message.lower() or "不存在" in message:
                    self.store.save(
                        job,
                        status="failed",
                        error="执行器中的任务记录已丢失，可重试",
                        stage="记录丢失",
                    )
                    return
                self.store.save(
                    job,
                    status="disconnected",
                    warning=str(result["error"]),
                    stage="等待执行器恢复连接",
                )
                await asyncio.sleep(2)
                continue
            state = result.get("task", result)
            progress = state.get("progress", state.get("percent", 0))
            stage = state.get("label") or {
                "done": "下载完成",
                "completed": "执行完成",
                "failed": "执行失败",
                "cancelled": "已取消",
                "running": "执行中",
                "pending": "执行器排队中",
            }.get(state.get("status"), "执行中")
            status = {"done": "completed"}.get(state.get("status"), state.get("status", "running"))
            artifact = None
            error = state.get("error")
            if kind in {"deploy", "unload"}:
                progress = (result.get("progress") or {}).get("percent", 0)
                status = "running"
                if not result.get("busy"):
                    if job["cancel_requested"]:
                        status = "cancelled"
                    elif (
                        kind == "deploy"
                        and result.get("ready")
                        and result.get("model")
                        == Path(payload.get("model_name") or payload.get("model_path") or "").name
                    ) or (kind == "unload" and not result.get("ready")):
                        status = "completed"
                        artifact = {
                            "type": "instance",
                            "model_id": result.get("model"),
                            "state": result,
                        }
                    else:
                        status, error = "failed", error or "模型部署未就绪"
            elif kind == "download" and status == "completed":
                artifact = {
                    "type": payload.get("kind", "model"),
                    "path": state.get("target"),
                    "result": state.get("result"),
                }
            elif kind == "evaluation" and status in TERMINAL:
                artifact = {
                    "type": "report" if result.get("report") else "checkpoint",
                    "task_id": job["native_id"],
                    "metrics": result.get("report"),
                }
            self.store.save(
                job,
                status=status,
                progress=100 if status == "completed" else progress,
                stage=stage,
                error=error,
                warning=None,
                artifact=artifact,
            )
            if status in TERMINAL:
                return
            await asyncio.sleep(1)
