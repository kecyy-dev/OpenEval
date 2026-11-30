from __future__ import annotations

import asyncio
import ntpath
import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from common.registry import repo_root

from ..config import settings

MAX_CHAT_TASKS = 128
LOAD_TIMEOUT = 30
DISCOVERY_TIMEOUT = 30

FRONTEND_TO_BACKEND: dict[str, str] = {
    "engine": "backend",
    "tensor_parallel_size": "vllm_tensor_parallel_size",
    "gpu_memory_utilization": "vllm_gpu_memory_utilization",
    "max_model_len": "vllm_max_model_len",
    "dtype": "vllm_dtype",
    "data_parallel_size": "vllm_data_parallel_size",
    "device_map": "hf_device_map",
    "torch_dtype": "hf_torch_dtype",
    "load_in_8bit": "hf_load_in_8bit",
    "load_in_4bit": "hf_load_in_4bit",
    "model_path": "model_path",
    "lm_eval_dtype": "lm_eval_dtype",
    "lm_eval_trust_remote_code": "lm_eval_trust_remote_code",
    "lm_eval_use_fast_tokenizer": "lm_eval_use_fast_tokenizer",
    "lm_eval_add_bos_token": "lm_eval_add_bos_token",
    "lm_eval_max_model_len": "lm_eval_max_model_len",
}


class ModelService:
    def __init__(self) -> None:
        self._endpoint = settings.llm_server_endpoint
        self._chat_tasks: dict[str, dict[str, Any]] = {}

    async def public_api_request(
        self, path: str = "", payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """对外 API 管理只转发至固定的内部模型服务。"""
        from fastapi import HTTPException

        try:
            async with httpx.AsyncClient() as client:
                url = f"{self._endpoint}/public-api{path}"
                response = (await client.get(url, timeout=15) if payload is None
                            else await client.post(url, json=payload, timeout=15))
                if response.is_error:
                    detail = response.json().get("detail", "操作失败")
                    # 验证错误可能包含输入 Key，禁止把输入对象回传。
                    raise HTTPException(response.status_code,
                                        detail if isinstance(detail, str) else "配置参数不正确")
                return response.json()
        except (httpx.HTTPError, ValueError):
            raise HTTPException(503, "模型服务暂时不可达") from None

    @staticmethod
    def default_model_dir() -> str:
        """项目内置模型目录；模型服务不可达时作为兜底展示值。"""
        return str(repo_root() / "models")

    async def _health_check(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/health", timeout=5)
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            return {"status": "unreachable", "error": str(e)}

    async def status(self) -> dict[str, Any]:
        return await self._health_check()

    async def list_models(self) -> list[dict[str, Any]]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/v1/models", timeout=5)
                resp.raise_for_status()
                data = resp.json()
                return data.get("data", [])
        except Exception:
            return []

    async def browse_directory(self, path: str = "") -> list[dict[str, Any]]:
        try:
            if not path:
                entries: list[dict[str, Any]] = []
                if os.name == "nt":
                    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                        drive = f"{letter}:\\"
                        if os.path.isdir(drive):
                            entries.append({"name": drive, "path": drive, "is_dir": True})
                else:
                    entries.append({"name": "/", "path": "/", "is_dir": True})
                return entries
            root = Path(path)
            if not root.is_dir():
                return []
            entries = []
            parent = root.parent
            if str(parent) != str(root):
                entries.append({"name": "..", "path": str(parent), "is_dir": True})
            for entry in sorted(root.iterdir()):
                if entry.is_dir() and not entry.name.startswith("."):
                    entries.append({"name": entry.name, "path": str(entry), "is_dir": True})
            return entries
        except Exception as e:
            return [{"error": str(e)}]

    async def get_model_dir(self) -> dict[str, Any]:
        """模型服务当前生效的模型目录与发现结果。

        模型服务不可达时回落到项目内置目录，保证 UI 仍能显示默认值。
        """
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/model-dir", timeout=10)
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            return {
                "directory": self.default_model_dir(),
                "default": self.default_model_dir(),
                "is_default": True,
                "pinned": False,
                "persisted": None,
                "count": 0,
                "models": [],
                "unreachable": True,
                "error": str(e),
            }

    async def set_model_dir(self, directory: str) -> dict[str, Any]:
        """切换并持久化模型目录（模型服务侧落盘，下次启动自动沿用）。"""
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self._endpoint}/model-dir",
                    json={"directory": directory},
                    timeout=DISCOVERY_TIMEOUT,
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as e:
            return self._http_error(e)
        except Exception as e:
            return {"error": str(e)}

    async def scan_directory(self, directory: str) -> dict[str, Any]:
        """只扫描不落盘，用于预览尚未应用的目录。"""
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self._endpoint}/model/scan",
                    json={"directory": directory},
                    timeout=DISCOVERY_TIMEOUT,
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as e:
            return self._http_error(e)
        except Exception as e:
            return {"error": str(e)}

    async def get_scan_directory(self) -> dict[str, Any]:
        """`/api/models/scan-dir` 的读取入口，等价于模型服务的当前模型目录。"""
        return await self.get_model_dir()

    async def set_scan_directory(self, directory: str) -> dict[str, Any]:
        """`/api/models/scan-dir` 的写入入口：切换并持久化模型目录。"""
        return await self.set_model_dir(directory)

    async def get_runtime(self) -> dict[str, Any]:
        """加载 / 卸载运行态，含阶段化进度。"""
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/model/status", timeout=10)
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            return {
                "status": "unreachable",
                "busy": False,
                "ready": False,
                "model": "",
                "error": str(e),
                "progress": None,
            }

    @staticmethod
    def _http_error(exc: httpx.HTTPStatusError) -> dict[str, Any]:
        try:
            detail = exc.response.json().get("detail", str(exc))
        except ValueError:
            detail = str(exc)
        return {"error": detail}

    async def check_model(self, endpoint: str) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{endpoint}/v1/models", timeout=10)
                resp.raise_for_status()
                return {"reachable": True, "models": resp.json().get("data", [])}
        except Exception as e:
            return {"reachable": False, "error": str(e)}

    async def get_ready(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/ready", timeout=5)
                if resp.is_success:
                    return resp.json()
                return {"status": "not_ready", "ready": False, "error": f"HTTP {resp.status_code}"}
        except Exception as e:
            return {"status": "unreachable", "ready": False, "error": str(e)}

    async def get_health(self) -> dict[str, Any]:
        return await self._health_check()

    async def get_info(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/info", timeout=5)
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            return {"error": str(e)}

    async def get_config(self) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/config", timeout=5)
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            return {"error": str(e)}

    async def update_config(self, params: dict[str, Any]) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(f"{self._endpoint}/config", json=params, timeout=10)
                resp.raise_for_status()
                return resp.json()
        except Exception as e:
            return {"error": str(e)}

    def _map_reload_params(self, params: dict[str, Any]) -> dict[str, Any]:
        mapped: dict[str, Any] = {}
        for key, value in params.items():
            backend_key = FRONTEND_TO_BACKEND.get(key, key)
            mapped[backend_key] = value
        if "backend" not in mapped:
            mapped["backend"] = "auto"
        name = mapped.get("model_name", "")
        if name and ("\\" in name or "/" in name):
            mapped["model_name"] = ntpath.basename(name.rstrip("\\/"))
        return mapped

    async def reload_model(self, params: dict[str, Any]) -> dict[str, Any]:
        """启动后台加载；模型服务立刻返回 202，进度另行轮询。"""
        payload = self._map_reload_params(params)
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self._endpoint}/model/reload", json=payload, timeout=LOAD_TIMEOUT
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as e:
            return self._http_error(e)
        except Exception as e:
            return {"error": str(e)}

    async def unload_model(self) -> dict[str, Any]:
        """卸载模型；若加载进行中则改为请求停止加载。"""
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self._endpoint}/model/unload", timeout=LOAD_TIMEOUT
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as e:
            return self._http_error(e)
        except Exception as e:
            return {"error": str(e)}

    async def _current_model(self) -> str:
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/health", timeout=5)
                resp.raise_for_status()
                data = resp.json()
                return data.get("model", "")
        except Exception:
            return ""

    async def chat_completion(
        self, messages: list[dict[str, str]], params: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            parameters = dict(params)
            runtime = parameters.pop("runtime_config", {})
            if not isinstance(runtime, dict) or set(runtime) - {"model_base_url", "api_mode"}:
                raise ValueError("不支持的对话模型配置")
            endpoint = runtime.get("model_base_url") or self._endpoint
            url = httpx.URL(endpoint)
            if (url.scheme not in {"http", "https"} or not url.host or url.username
                    or url.password or url.query or url.fragment):
                raise ValueError("服务地址必须为不含凭据的 HTTP(S) URL")
            mode = runtime.get("api_mode", "openeval")
            if mode not in {"openeval", "openai", "openai_chat"}:
                raise ValueError("不支持的 API 模式")
            model = parameters.pop("model", None)
            if not model and not runtime.get("model_base_url"):
                model = await self._current_model()
            if not model:
                raise ValueError("请选择对话模型")
            parameters.pop("messages", None)
            thinking = parameters.pop("enable_thinking", None)
            body: dict[str, Any] = {"model": model, "messages": messages, **parameters}
            body["stream"] = False
            if mode == "openeval" and thinking is not None:
                body["enable_thinking"] = thinking
            elif thinking is False:
                body["reasoning_effort"] = "none"
            prefix = str(url).rstrip("/")
            if not prefix.endswith("/v1"):
                prefix += "/v1"
            async with httpx.AsyncClient() as client:
                started = time.perf_counter()
                resp = await client.post(
                    f"{prefix}/chat/completions", json=body, timeout=300
                )
                resp.raise_for_status()
                result = resp.json()
                if (not isinstance(result, dict) or not isinstance(result.get("choices"), list)
                        or not result["choices"] or not isinstance(result["choices"][0], dict)
                        or not isinstance(result["choices"][0].get("message"), dict)):
                    raise ValueError("接口返回的响应不包含对话结果")
                message = result["choices"][0]["message"]
                result["openeval_generation"] = {
                    "generation_seconds": time.perf_counter() - started,
                    "output_characters": len(message.get("content") or "") + len(
                        message.get("reasoning_content") or message.get("reasoning") or ""
                    ),
                }
                return result
        except httpx.HTTPStatusError as e:
            return self._http_error(e)
        except Exception as e:
            return {"error": str(e)}

    def _next_chat_task_id(self) -> str:
        return f"chat_{uuid.uuid4().hex[:8]}"

    def _evict_chat_tasks(self) -> None:
        """丢弃最旧的终态任务，避免长跑时无限增长。

        正在运行的任务不淘汰：它的调用方还在轮询结果。
        """
        if len(self._chat_tasks) < MAX_CHAT_TASKS:
            return
        for key in list(self._chat_tasks):
            if len(self._chat_tasks) < MAX_CHAT_TASKS:
                break
            if self._chat_tasks[key].get("status") != "running":
                del self._chat_tasks[key]

    async def chat_submit(
        self, messages: list[dict[str, str]], params: dict[str, Any]
    ) -> dict[str, Any]:
        task_id = self._next_chat_task_id()
        self._evict_chat_tasks()
        self._chat_tasks[task_id] = {"status": "running"}
        asyncio.create_task(self._run_chat_task(task_id, messages, params))
        return {"task_id": task_id}

    async def _run_chat_task(
        self, task_id: str, messages: list[dict[str, str]], params: dict[str, Any]
    ) -> None:
        try:
            result = await self.chat_completion(messages, params)
            self._chat_tasks[task_id] = {"status": "completed", "result": result}
        except Exception as e:
            self._chat_tasks[task_id] = {"status": "failed", "error": str(e)}

    async def get_chat_result(self, task_id: str) -> dict[str, Any]:
        task = self._chat_tasks.get(task_id)
        if task is None:
            return {"status": "not_found"}
        if task["status"] == "running":
            return {"status": "running"}
        if task["status"] == "completed":
            return {"status": "completed", "result": task["result"]}
        return {"status": "failed", "error": task.get("error", "unknown")}

    async def get_logs(self, tail: int = 100, level: str = "") -> str:
        result = await self.get_log_tail(tail, level)
        return "\n".join(result.get("lines", []))

    async def get_log_tail(self, tail: int = 100, level: str = "") -> dict[str, Any]:
        try:
            params: dict[str, str | int] = {"tail": tail}
            if level:
                params["level"] = level
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self._endpoint}/logs", params=params, timeout=10)
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
                return data
        except Exception as e:
            return {"error": str(e), "lines": [], "total": 0, "truncated": False}
