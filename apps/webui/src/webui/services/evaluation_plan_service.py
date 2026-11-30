"""指标 → 任务类 → 评测任务 → 综合评测 → 模型执行矩阵。"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .job_service import JobService

CATEGORIES = {"metrics", "classes", "definitions", "suites"}
MAPFIN_METRICS = {
    **{
        f"mapfin_{task}": ["mapfin_choice_match", "weighted_f1", "macro_f1", "mcc"]
        for task in ("AS", "SA", "TC")
    },
    "mapfin_QA": ["mapfin_acc", "norm_exact", "token_f1", "match_correct"],
    "mapfin_TS": ["cosine_sim"],
}


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvaluationPlanService:
    def __init__(self, jobs: JobService) -> None:
        self.jobs = jobs
        self.db = jobs.store.db
        self.db.execute("""CREATE TABLE IF NOT EXISTS evaluation_catalog (
            category TEXT, id TEXT, name TEXT, body TEXT, PRIMARY KEY(category,id),
            UNIQUE(category,name COLLATE NOCASE))""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS evaluation_batch (
            id TEXT PRIMARY KEY, request_id TEXT UNIQUE, body TEXT)""")
        self.db.commit()
        self.seed_defaults()

    def seed_defaults(self) -> None:
        """只补充缺失默认项，不覆盖用户编辑或关联的数据。"""
        now = stamp()
        classes = [
            (
                "choice",
                "选择",
                "mapfin_AS",
                MAPFIN_METRICS["mapfin_AS"],
                16,
            ),
            (
                "qa",
                "问答",
                "mapfin_QA",
                MAPFIN_METRICS["mapfin_QA"],
                512,
            ),
            ("summary", "总结", "mapfin_TS", MAPFIN_METRICS["mapfin_TS"], 512),
        ]
        records: list[tuple[str, dict[str, Any]]] = []
        for key, name, profile, metrics, tokens in classes:
            records.append(
                (
                    "classes",
                    {
                        "id": f"default-{key}",
                        "name": name,
                        "description": "参考 MapFinBen 的默认任务类，可编辑或复制后调整规则。"
                        + (" 摘要评分需要嵌入模型。" if key == "summary" else ""),
                        "kind": f"profile:{profile}",
                        "metrics": metrics,
                        "prompt_template": "{question}",
                        "score_aggregation": {"method": "mean"},
                        "scoring_protocol": "mapfinben-v1",
                        "max_tokens": tokens,
                    },
                )
            )
        for task, name, kind in [
            ("AS", "金融选择问答", "choice"),
            ("QA", "金融文本问答", "qa"),
            ("SA", "金融情感分析", "choice"),
            ("TC", "金融主题分类", "choice"),
            ("TS", "金融文本摘要", "summary"),
        ]:
            records.append(
                (
                    "definitions",
                    {
                        "id": f"mapfin-{task.lower()}",
                        "name": f"MapFin{task} · {name}",
                        "description": "MapFinBen 默认子任务，请关联对应的标准化数据集后运行。",
                        "class_id": f"default-{kind}",
                        "preset_profile": f"mapfin_{task}",
                        "dataset_id": "",
                        "sample_count": 0,
                    },
                )
            )
        records.append(
            (
                "suites",
                {
                    "id": "mapfinben",
                    "name": "MapFinBen",
                    "description": "五项金融任务的综合评测，全部完成后计算子任务等权平均得分。",
                    "aggregation": "mean",
                    "members": [
                        {"definition_id": f"mapfin-{task}", "weight": 1}
                        for task in ("as", "qa", "sa", "tc", "ts")
                    ],
                },
            )
        )
        for category, record in records:
            record.update(default=True, version=1, updated_at=now)
            # 名称已被用户占用时仍补齐稳定 ID，避免默认任务出现悬空引用。
            name = record["name"]
            suffix = 0
            while self.db.execute(
                "SELECT 1 FROM evaluation_catalog "
                "WHERE category=? AND name=? COLLATE NOCASE AND id<>?",
                (category, record["name"], record["id"]),
            ).fetchone():
                suffix += 1
                record["name"] = f"{name}（系统默认 {suffix}）"
            self.db.execute(
                "INSERT OR IGNORE INTO evaluation_catalog VALUES (?,?,?,?)",
                (category, record["id"], record["name"], json.dumps(record, ensure_ascii=False)),
            )
        self.db.commit()

    def definition_config(
        self, definition: dict[str, Any], task_class: dict[str, Any]
    ) -> dict[str, Any]:
        config = self.class_config(task_class)
        if definition.get("preset_profile"):
            config["task_profile"] = definition["preset_profile"]
            if config["scoring_protocol"] == "mapfinben-v1":
                config["runtime_config"].pop("task_kind", None)
        return config

    def rows(self, category: str) -> list[dict[str, Any]]:
        return [
            json.loads(row[0])
            for row in self.db.execute(
                "SELECT body FROM evaluation_catalog WHERE category=? ORDER BY rowid DESC",
                (category,),
            )
        ]

    def get(self, category: str, record_id: str) -> dict[str, Any]:
        row = self.db.execute(
            "SELECT body FROM evaluation_catalog WHERE category=? AND id=?", (category, record_id)
        ).fetchone()
        if not row:
            raise ValueError("所选评测配置不存在，请刷新列表")
        return json.loads(row[0])

    def seed_metrics(self, functions: list[dict[str, Any]]) -> None:
        """登记脚本并迁移旧函数绑定，不覆盖用户已经编辑的 Python 源码。"""
        if not isinstance(functions, list):
            return
        scripts = {item["name"]: item for item in functions if item.get("code")}
        for name, item in scripts.items():
            digest = hashlib.sha256(
                json.dumps({"code": item["code"]}, sort_keys=True).encode()
            ).hexdigest()
            row = {
                "id": name,
                "name": name,
                "description": item.get("description", ""),
                "implementation": "python",
                "code": item["code"],
                "version": 1,
                "updated_at": stamp(),
                "sha256": digest,
                "reference_sha256": digest,
                **{
                    key: item.get(key, default)
                    for key, default in (
                        ("scope", "sample"),
                        ("requires_embeddings", False),
                        ("min_score", 0.0),
                        ("max_score", 1.0),
                        ("config_schema", {}),
                    )
                },
            }
            self.db.execute(
                "INSERT OR IGNORE INTO evaluation_catalog VALUES (?,?,?,?)",
                ("metrics", name, name, json.dumps(row, ensure_ascii=False)),
            )
        for row in self.rows("metrics"):
            old = json.dumps(row, ensure_ascii=False)
            original = scripts.get(row["id"])
            if original:
                row["reference_sha256"] = hashlib.sha256(
                    json.dumps({"code": original["code"]}, sort_keys=True).encode()
                ).hexdigest()
            if row.get("implementation") == "function":
                item = scripts.get(row.get("function", row["id"]))
                if not item:
                    continue
                row.update(
                    implementation="python",
                    code=item["code"],
                    version=row["version"] + 1,
                    updated_at=stamp(),
                )
                row.pop("function", None)
                row.update(
                    {
                        key: item.get(key, default)
                        for key, default in (
                            ("scope", "sample"),
                            ("requires_embeddings", False),
                            ("min_score", 0.0),
                            ("max_score", 1.0),
                        ("config_schema", {}),
                        )
                    }
                )
                row["sha256"] = hashlib.sha256(
                    json.dumps({"code": row["code"]}, sort_keys=True).encode()
                ).hexdigest()
            if json.dumps(row, ensure_ascii=False) != old:
                self.db.execute(
                    "UPDATE evaluation_catalog SET body=? WHERE category='metrics' AND id=?",
                    (json.dumps(row, ensure_ascii=False), row["id"]),
                )
        self.db.commit()

    async def catalog(self) -> dict[str, Any]:
        datasets, metrics, types, instances = await asyncio.gather(
            self.jobs.evaluations.datasets(),
            self.jobs.evaluations.metrics(),
            self.jobs.evaluations._request("GET", "/task-types"),
            self.jobs.instances(),
        )
        self.seed_metrics(metrics.get("metrics", []))
        return {
            **{category: self.rows(category) for category in CATEGORIES},
            "datasets": datasets.get("datasets", []),
            "builtin_metrics": metrics.get("metrics", []),
            "task_types": types.get("task_types", []),
            "instances": instances["instances"],
            "errors": [str(row["error"]) for row in (datasets, metrics, types) if row.get("error")],
        }

    @staticmethod
    def checked(result: dict[str, Any]) -> dict[str, Any]:
        if result.get("error"):
            raise ValueError(str(result["error"]))
        return result

    def class_config(self, task_class: dict[str, Any]) -> dict[str, Any]:
        definitions = {}
        modified = False
        for row in self.rows("metrics"):
            if row["id"] not in task_class["metrics"]:
                continue
            if row.get("implementation", "python") == "python":
                definitions[row["id"]] = {"code": row["code"]}
                modified |= row.get("sha256") != row.get("reference_sha256")
            else:  # 仅兼容迁移前尚未读取目录的旧记录。
                if row["function"] != row["id"]:
                    definitions[row["id"]] = {"function": row["function"]}
                    modified = True
        kind = task_class["kind"]
        profile = kind.removeprefix("profile:") if kind.startswith("profile:") else ""
        protocol = task_class.get("scoring_protocol", "openeval-v1")
        adjusted = profile in MAPFIN_METRICS and (
            set(task_class["metrics"]) != set(MAPFIN_METRICS[profile])
            or task_class["score_aggregation"] != {"method": "mean"}
        )
        if modified or adjusted:
            protocol = "openeval-v1"
        task_kind = (
            kind
            if not profile
            else (
                "choice"
                if profile in {"mapfin_AS", "mapfin_SA", "mapfin_TC"}
                else "summarization"
                if profile == "mapfin_TS"
                else "qa"
            )
        )
        return {
            "prompt_template": task_class["prompt_template"],
            "metrics": task_class["metrics"],
            "score_aggregation": task_class["score_aggregation"],
            "scoring_protocol": protocol,
            "task_profile": kind.removeprefix("profile:") if kind.startswith("profile:") else "",
            "max_tokens": task_class.get("max_tokens", 512),
            "runtime_config": {
                **({"metric_definitions": definitions} if definitions else {}),
                **(
                    {"task_kind": task_kind}
                    if not profile or (profile in MAPFIN_METRICS and protocol != "mapfinben-v1")
                    else {}
                ),
            },
        }

    async def save(self, category: str, raw: dict[str, Any]) -> dict[str, Any]:
        if category not in CATEGORIES:
            raise ValueError("未知评测配置分类")
        allowed = {
            "metrics": {"name", "description", "code", "id", "implementation"},
            "classes": {
                "name",
                "description",
                "kind",
                "metrics",
                "prompt_template",
                "score_aggregation",
                "scoring_protocol",
                "max_tokens",
                "id",
            },
            "definitions": {"name", "description", "class_id", "dataset_id", "id"},
            "suites": {"name", "description", "members", "aggregation", "id"},
        }[category]
        if set(raw) - allowed:
            raise ValueError("配置含不支持的字段")
        name = str(raw.get("name", "")).strip()
        if not name or len(name) > 100:
            raise ValueError("请填写 1～100 字的名称")
        old = self.get(category, raw["id"]) if raw.get("id") else None
        row = {
            "id": raw.get("id") or (name if category == "metrics" else uuid.uuid4().hex),
            "name": name,
            "description": str(raw.get("description", ""))[:2000],
            "version": old["version"] + 1 if old else 1,
            "updated_at": stamp(),
        }
        if old and old.get("default"):
            row["default"] = True
        if category == "metrics":
            if row["id"] != name:
                raise ValueError("指标标识不可更改，需要其他标识时请新建")
            if raw.get("implementation", "python") != "python":
                raise ValueError("指标仅支持 Python 脚本")
            definition = {"code": raw.get("code", "")}
            result = self.checked(
                await self.jobs.evaluations._request(
                    "POST",
                    "/metric-scripts/validate",
                    payload={
                        "definitions": {name: definition},
                        "metrics": [name],
                        "catalog_entry": True,
                    },
                )
            )
            metadata = result.get("metadata", {}).get(name, {})
            row.update(
                implementation="python",
                code=definition["code"],
                scope=metadata.get("scope", "sample"),
                requires_embeddings=metadata.get("requires_embeddings", False),
                min_score=metadata.get("min_score", 0.0),
                max_score=metadata.get("max_score", 1.0),
                config_schema=metadata.get("config_schema", {}),
            )
            if old and old.get("reference_sha256"):
                row["reference_sha256"] = old["reference_sha256"]
            row["sha256"] = hashlib.sha256(
                json.dumps(definition, sort_keys=True).encode()
            ).hexdigest()
        elif category == "classes":
            metrics = raw.get("metrics", [])
            if (
                not isinstance(metrics, list)
                or not metrics
                or len(metrics) > 50
                or not all(isinstance(name, str) for name in metrics)
            ):
                raise ValueError("请至少选择一个指标，最多 50 个")
            kind = str(raw.get("kind", "qa"))
            if kind not in {"qa", "choice", "summarization"} and not kind.startswith("profile:"):
                raise ValueError("不支持的任务类型")
            max_tokens = raw.get("max_tokens", 512)
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
                raise ValueError("最大生成长度须为正整数")
            row.update(
                kind=kind,
                metrics=list(dict.fromkeys(metrics)),
                prompt_template=raw.get("prompt_template") or "{question}",
                score_aggregation=raw.get("score_aggregation") or {"method": "mean"},
                scoring_protocol=raw.get("scoring_protocol", "openeval-v1"),
                max_tokens=max_tokens,
            )
            if row["scoring_protocol"] not in {"openeval-v1", "mapfinben-v1"}:
                raise ValueError("不支持的评分协议")
            config = self.class_config(row)
            row["scoring_protocol"] = config["scoring_protocol"]
            if row["scoring_protocol"] == "mapfinben-v1" and (
                not kind.startswith("profile:mapfin_")
            ):
                raise ValueError("MapFinBen 原版口径仅适用于内置 MapFinBen 任务及指标")
            self.checked(
                await self.jobs.evaluations._request(
                    "POST",
                    "/metric-scripts/validate",
                    payload={
                        "definitions": config["runtime_config"].get("metric_definitions", {}),
                        "metrics": metrics,
                        "task_profile": config["task_profile"],
                        "prompt_template": row["prompt_template"],
                        "score_aggregation": row["score_aggregation"],
                    },
                )
            )
        elif category == "definitions":
            task_class = self.get("classes", str(raw.get("class_id", "")))
            if old and old.get("preset_profile") and old["class_id"] == task_class["id"]:
                row["preset_profile"] = old["preset_profile"]
            config = self.definition_config(row, task_class)
            result = self.checked(
                await self.jobs.evaluations._request(
                    "POST",
                    "/tasks/validate",
                    payload={
                        "name": name,
                        "model_id": "definition-validation",
                        "dataset_id": raw.get("dataset_id", ""),
                        **config,
                    },
                )
            )
            row.update(
                class_id=task_class["id"],
                dataset_id=raw["dataset_id"],
                sample_count=result["sample_count"],
            )
        else:
            members = raw.get("members", [])
            if not isinstance(members, list) or not 1 <= len(members) <= 100:
                raise ValueError("请选择 1～100 个评测任务")
            checked_members = []
            for member in members:
                definition = self.get("definitions", member.get("definition_id", ""))
                weight = member.get("weight", 1)
                if (
                    isinstance(weight, bool)
                    or not isinstance(weight, (int, float))
                    or not math.isfinite(weight)
                    or weight <= 0
                ):
                    raise ValueError("子任务权重必须为大于 0 的有限数值")
                checked_members.append({"definition_id": definition["id"], "weight": weight})
            if len({m["definition_id"] for m in checked_members}) != len(checked_members):
                raise ValueError("综合评测不能重复包含同一评测任务")
            if raw.get("aggregation", "mean") not in {"mean", "weighted"}:
                raise ValueError("综合评测聚合方式无效")
            row.update(members=checked_members, aggregation=raw.get("aggregation", "mean"))
        try:
            self.db.execute(
                "INSERT INTO evaluation_catalog VALUES (?,?,?,?) "
                "ON CONFLICT(category,id) DO UPDATE SET name=excluded.name,body=excluded.body",
                (category, row["id"], name, json.dumps(row, ensure_ascii=False)),
            )
            self.db.commit()
        except sqlite3.IntegrityError as exc:
            self.db.rollback()
            raise ValueError("此分类中已存在同名配置") from exc
        return row

    async def prepare(self, payload: dict[str, Any]) -> dict[str, Any]:
        keys = list(dict.fromkeys(payload.get("model_keys", [])))
        targets = list(dict.fromkeys(payload.get("targets", [])))
        if not keys or not targets or len(keys) > 100 or len(targets) > 100:
            raise ValueError("请选择模型和评测任务或综合评测，每类最多 100 个")
        instances = {row["key"]: row for row in (await self.jobs.instances())["instances"]}
        if any(key not in instances or instances[key]["role"] != "generation" for key in keys):
            raise ValueError("所选生成模型已不可用，请刷新模型列表")
        if any(instances[key].get("valid") is False for key in keys):
            raise ValueError("所选本地模型文件不完整，请先完成下载")
        embedding = instances.get(payload.get("embedding_key"))
        if payload.get("embedding_key") and (not embedding or embedding["role"] != "embedding"):
            raise ValueError("所选嵌入模型不可用")
        groups, definitions = [], {}
        for target in targets:
            category, record_id = target.split(":", 1)
            if category not in {"definitions", "suites"}:
                raise ValueError("只能选择评测任务或综合评测")
            record = self.get(category, record_id)
            members = (
                record["members"]
                if category == "suites"
                else [{"definition_id": record_id, "weight": 1}]
            )
            groups.append(
                {
                    "target": target,
                    "name": record["name"],
                    "snapshot": record,
                    "aggregation": record.get("aggregation", "mean"),
                    "members": members,
                }
            )
            for member in members:
                definition = self.get("definitions", member["definition_id"])
                definitions[definition["id"]] = definition
        if len(keys) * len(definitions) > 100:
            raise ValueError("本批次超过 100 个模型与任务组合，请缩小选择范围")
        model_configs = payload.get("model_configs", {})
        metric_configs = payload.get("metric_configs", {})
        if not isinstance(model_configs, dict) or set(model_configs) - set(keys):
            raise ValueError("模型配置与所选模型不匹配")
        if not isinstance(metric_configs, dict):
            raise ValueError("指标特殊配置无效")
        selected_metrics = set()
        configurations = {}
        for record_id, definition in definitions.items():
            task_class = self.get("classes", definition["class_id"])
            if not definition.get("dataset_id"):
                raise ValueError(
                    f"{definition['name']} 尚未关联数据集，请先在评测任务中关联对应数据"
                )
            config = self.definition_config(definition, task_class)
            selected_metrics.update(task_class["metrics"])
            validation = self.checked(
                await self.jobs.evaluations._request(
                    "POST",
                    "/tasks/validate",
                    payload={
                        "name": definition["name"],
                        "model_id": "definition-validation",
                        "dataset_id": definition["dataset_id"],
                        **config,
                        "runtime_config": {**config["runtime_config"], "execution_mode": "staged",
                            "sample_selection": payload.get("sample_selection", {"mode": "all"}),
                            "metric_configs": {name: value for name, value in metric_configs.items()
                                               if name in task_class["metrics"]}},
                    },
                )
            )
            snapshot = {
                "definition": definition,
                "task_class": task_class,
                "metrics": [
                    row for row in self.rows("metrics") if row["id"] in task_class["metrics"]
                ],
                "script_hashes": {
                    row["id"]: row["sha256"]
                    for row in self.rows("metrics")
                    if row["id"] in task_class["metrics"]
                },
            }
            runtime = {**config["runtime_config"],
                       **validation.get("configuration", {}).get("runtime_config", {}),
                       "execution_mode": "staged",
                       "sample_selection": payload.get("sample_selection", {"mode": "all"}),
                       "metric_configs": {name: value for name, value in metric_configs.items()
                                          if name in task_class["metrics"]},
                       "definition_snapshot": snapshot}
            if embedding:
                runtime.update(
                    embedding_base_url=embedding["endpoint"], embedding_model=embedding["id"]
                )
            metric_rows = {row["id"]: row for row in self.rows("metrics")}
            needs_embedding = any(
                metric_rows.get(name, {}).get("requires_embeddings", name == "cosine_sim")
                for name in task_class["metrics"]
            )
            if needs_embedding and not embedding:
                raise ValueError("所选指标需要嵌入模型，请在指标特殊配置中选择")
            configurations[record_id] = {
                **config,
                "dataset_id": definition["dataset_id"],
                "runtime_config": runtime,
            }
        if set(metric_configs) - selected_metrics:
            raise ValueError("包含未选中指标的特殊配置")
        specs = []
        for key in keys:
            model = instances[key]
            for definition_id, config in configurations.items():
                definition = definitions[definition_id]
                options = copy.deepcopy(model_configs.get(key, {}))
                allowed = {"temperature", "top_p", "max_tokens", "prompt_template", "system_prompt",
                           "top_k", "thinking", "reasoning_effort"}
                if not isinstance(options, dict) or set(options) - allowed:
                    raise ValueError("模型含不支持的生成参数")
                direct = {
                    name: options.pop(name)
                    for name in ("temperature", "top_p", "max_tokens", "prompt_template")
                    if name in options
                }
                task_payload = {
                    **copy.deepcopy(config),
                    **direct,
                    "model_id": model["id"],
                    "name": f"{model['id']} · {definition['name']}"[:200],
                    "runtime_config": {
                        **copy.deepcopy(config["runtime_config"]),
                        "model_base_url": model["endpoint"],
                        "api_mode": model["api_mode"],
                        "generation_config": options,
                        **({"local_model_key": model["key"]} if model["source"] == "local" else {}),
                    },
                }
                validated = self.checked(
                    await self.jobs.evaluations._request(
                        "POST", "/tasks/validate", payload=task_payload
                    )
                )
                task_payload = validated.get("configuration", task_payload)
                specs.append(
                    {
                        "model_key": key,
                        "model_label": model.get("source_name", "")
                        + (" / " if model.get("source_name") else "")
                        + model["id"],
                        "definition_id": definition_id,
                        "name": f"{model['id']} · {definition['name']}"[:200],
                        "sample_count": validated.get("sample_count"),
                        "dataset_total": validated.get("dataset_total"),
                        "payload": task_payload,
                    }
                )
        return {"specs": specs, "groups": groups, "count": len(specs)}

    async def launch(self, payload: dict[str, Any]) -> dict[str, Any]:
        request_id = str(payload.get("request_id", ""))
        if not request_id or len(request_id) > 100:
            raise ValueError("缺少批次请求标识")
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        existing = self.db.execute(
            "SELECT body FROM evaluation_batch WHERE request_id=?", (request_id,)
        ).fetchone()
        if existing:
            batch = json.loads(existing[0])
            if batch["digest"] != digest:
                raise ValueError("请求标识已用于不同批次，请重新创建")
            return batch
        prepared = await self.prepare(payload)
        preview_hash = hashlib.sha256(json.dumps(prepared, sort_keys=True).encode()).hexdigest()
        if payload.get("preview_hash") and payload["preview_hash"] != preview_hash:
            raise ValueError("评测配置或模型列表已变化，请重新预检后提交")
        batch = {
            "id": uuid.uuid4().hex,
            "name": str(payload.get("name") or "批量评测")[:100],
            "created_at": stamp(),
            "sample_selection": payload.get("sample_selection", {"mode": "all"}),
            "digest": digest,
            "groups": prepared["groups"],
            "jobs": [],
        }
        with self.jobs.store.transaction():
            # 预检期间其他批次可能已提交，在事务内再次检查幂等和容量。
            existing = self.db.execute(
                "SELECT body FROM evaluation_batch WHERE request_id=?", (request_id,)
            ).fetchone()
            if existing:
                saved = json.loads(existing[0])
                if saved["digest"] != digest:
                    raise ValueError("请求标识已用于不同批次，请重新创建")
                return saved
            active = sum(
                row["status"] not in {"completed", "failed", "cancelled", "blocked"}
                for row in self.jobs.store.all()
            )
            if active + prepared["count"] > 100:
                raise ValueError("任务中心剩余容量不足，本批次未提交")
            for spec in prepared["specs"]:
                spec["payload"]["runtime_config"]["batch_id"] = batch["id"]
                job = self.jobs.submit("evaluation", spec["payload"], spec["name"], schedule=False)
                batch["jobs"].append(
                    {
                        "id": job["id"],
                        "model_key": spec["model_key"],
                        "model_label": spec["model_label"],
                        "definition_id": spec["definition_id"],
                    }
                )
            self.db.execute(
                "INSERT INTO evaluation_batch VALUES (?,?,?)",
                (
                    batch["id"],
                    request_id,
                    json.dumps(batch, ensure_ascii=False),
                ),
            )
        for row in batch["jobs"]:
            self.jobs.schedule(row["id"])
        return batch

    def batches(self) -> list[dict[str, Any]]:
        return [
            self.batch(row[0])
            for row in self.db.execute(
                "SELECT id FROM evaluation_batch ORDER BY rowid DESC LIMIT 30",
            ).fetchall()
        ]

    def batch(self, batch_id: str) -> dict[str, Any]:
        row = self.db.execute(
            "SELECT body FROM evaluation_batch WHERE id=?", (batch_id,)
        ).fetchone()
        if not row:
            raise ValueError("评测批次不存在")
        batch = json.loads(row[0])
        summaries = []
        retries = {}
        for entry in self.jobs.store.all():
            if entry.get("parent_id") and entry["parent_id"] not in retries:
                retries[entry["parent_id"]] = entry
        models = dict.fromkeys(item["model_key"] for item in batch["jobs"])
        for model_key in models:
            model_jobs = {
                item["definition_id"]: item
                for item in batch["jobs"]
                if item["model_key"] == model_key
            }
            for group in batch["groups"]:
                parts = []
                for member in group["members"]:
                    link = model_jobs[member["definition_id"]]
                    job = self.jobs.store.get(link["id"])
                    seen = set()
                    while job["id"] in retries and job["id"] not in seen:
                        seen.add(job["id"])
                        job = retries[job["id"]]
                    link = {**link, "id": job["id"]}
                    report = (job.get("artifact") or {}).get("metrics") or {}
                    complete = (
                        job["status"] == "completed"
                        and report.get("n_total", 0) > 0
                        and report.get("n_scored") == report.get("n_total")
                        and not report.get("n_failed")
                        and not report.get("n_skipped")
                    )
                    field = (
                        "task_score"
                        if job["payload"].get("scoring_protocol") == "mapfinben-v1"
                        else "final"
                    )
                    score = report.get(field, {}).get("score") if complete else None
                    if (
                        isinstance(score, bool)
                        or not isinstance(score, (int, float))
                        or not math.isfinite(score)
                    ):
                        score = None
                    parts.append(
                        {
                            **link,
                            "status": job["status"],
                            "score": score,
                            "weight": member["weight"] if group["aggregation"] == "weighted" else 1,
                        }
                    )
                total = None
                if all(part["score"] is not None for part in parts):
                    total = sum(p["score"] * p["weight"] for p in parts) / sum(
                        p["weight"] for p in parts
                    )
                summaries.append(
                    {
                        "model": next(iter(model_jobs.values()))["model_label"],
                        "target": group["name"],
                        "score": total,
                        "components": parts,
                        "complete": total is not None,
                    }
                )
        return {**batch, "summaries": summaries}
