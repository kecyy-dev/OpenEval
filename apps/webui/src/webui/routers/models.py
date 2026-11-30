from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from ..services.model_service import ModelService

router = APIRouter()
service = ModelService()


@router.get("/public-api")
async def public_api_status() -> dict[str, Any]:
    return await service.public_api_request()


@router.post("/public-api")
async def public_api_config(payload: dict[str, Any]) -> dict[str, Any]:
    return await service.public_api_request(payload=payload)


@router.post("/public-api/keys", status_code=201)
async def public_api_create_key(payload: dict[str, Any]) -> dict[str, Any]:
    return await service.public_api_request("/keys", payload)


@router.post("/public-api/keys/{key_id}")
async def public_api_update_key(key_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    import re

    from fastapi import HTTPException

    if not re.fullmatch(r"[a-f0-9]{32}", key_id):
        raise HTTPException(400, "密钥 ID 不正确")
    return await service.public_api_request(f"/keys/{key_id}", payload)

@router.post("/open-directory")
async def open_model_directory() -> dict[str, str]:
    from fastapi import HTTPException

    from ..services.local_directories import open_directory
    result = await service.get_model_dir()
    if result.get("error"):
        raise HTTPException(503, result["error"])
    try:
        return open_directory(result.get("directory", ""))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


CONFIG_SCHEMA = {
    "fields": [
        {
            "key": "engine",
            "label": "推理引擎",
            "type": "select",
            "options": [
                {"value": "auto", "label": "自动选择（Windows 使用 HF）"},
                {"value": "vllm", "label": "vLLM"},
                {"value": "hf", "label": "HuggingFace"},
                {"value": "lm_eval", "label": "lm_eval HFLM"},
            ],
            "default": "auto",
            "description": "选择模型推理后端",
        },
        {
            "key": "tensor_parallel_size",
            "label": "张量并行数",
            "type": "number",
            "default": 1,
            "min": 1,
            "description": "vLLM 张量并行大小（仅 vLLM 有效）",
        },
        {
            "key": "gpu_memory_utilization",
            "label": "GPU 显存利用率",
            "type": "number",
            "default": 0.9,
            "min": 0.1,
            "max": 1,
            "step": 0.05,
            "description": "vLLM GPU 显存占用比例（仅 vLLM 有效）",
        },
        {
            "key": "max_model_len",
            "label": "最大模型长度",
            "type": "number",
            "default": 8192,
            "min": 256,
            "step": 256,
            "description": "vLLM 最大上下文长度（仅 vLLM 有效）",
        },
        {
            "key": "dtype",
            "label": "vLLM 精度",
            "type": "select",
            "options": [
                {"value": "auto", "label": "auto"},
                {"value": "float16", "label": "float16"},
                {"value": "bfloat16", "label": "bfloat16"},
            ],
            "default": "auto",
            "description": "vLLM 推理精度（仅 vLLM 有效）",
        },
        {
            "key": "data_parallel_size",
            "label": "数据并行数",
            "type": "number",
            "default": 1,
            "min": 1,
            "description": "vLLM 数据并行大小（仅 vLLM 有效）",
        },
        {
            "key": "device_map",
            "label": "设备映射",
            "type": "text",
            "default": "auto",
            "description": "HF 设备映射策略（仅 HF 有效）",
        },
        {
            "key": "torch_dtype",
            "label": "HF 精度",
            "type": "select",
            "options": [
                {"value": "float16", "label": "float16"},
                {"value": "bfloat16", "label": "bfloat16"},
                {"value": "float32", "label": "float32"},
            ],
            "default": "float16",
            "description": "HF 模型精度（仅 HF 有效）",
        },
        {
            "key": "load_in_8bit",
            "label": "8bit 量化",
            "type": "boolean",
            "default": False,
            "description": "HF 8bit 量化加载（仅 HF 有效）",
        },
        {
            "key": "load_in_4bit",
            "label": "4bit 量化",
            "type": "boolean",
            "default": False,
            "description": "HF 4bit 量化加载（仅 HF 有效）",
        },
        {
            "key": "lm_eval_dtype",
            "label": "lm_eval 精度",
            "type": "text",
            "default": "auto",
            "description": "lm_eval 推理精度",
        },
        {
            "key": "lm_eval_trust_remote_code",
            "label": "信任远程代码",
            "type": "boolean",
            "default": False,
            "description": "lm_eval 允许远程代码执行",
        },
        {
            "key": "lm_eval_use_fast_tokenizer",
            "label": "快速 Tokenizer",
            "type": "boolean",
            "default": True,
            "description": "lm_eval 使用快速 tokenizer",
        },
        {
            "key": "lm_eval_add_bos_token",
            "label": "添加 BOS Token",
            "type": "boolean",
            "default": False,
            "description": "lm_eval 添加 BOS token",
        },
        {
            "key": "lm_eval_max_model_len",
            "label": "lm_eval 最大长度",
            "type": "number",
            "default": 4096,
            "min": 256,
            "step": 256,
            "description": "lm_eval 最大模型上下文长度",
        },
    ]
}


@router.get("/config/schema")
async def get_config_schema() -> dict[str, Any]:
    return CONFIG_SCHEMA


@router.get("")
async def list_models() -> list[dict[str, Any]]:
    return await service.list_models()


@router.post("/scan")
async def scan_directory(payload: dict[str, str]) -> dict[str, Any]:
    """预览扫描指定目录（不落盘，不改变模型服务当前目录）。"""
    return await service.scan_directory(payload.get("directory", ""))


@router.get("/browse")
async def browse_directory(
    path: str = Query("", description="Directory path to browse"),
) -> list[dict[str, Any]]:
    return await service.browse_directory(path)


@router.get("/scan-dir")
async def get_scan_directory() -> dict[str, Any]:
    return await service.get_scan_directory()


@router.post("/scan-dir")
async def set_scan_directory(payload: dict[str, str]) -> dict[str, Any]:
    """切换模型目录并持久化，下次启动自动沿用。"""
    return await service.set_scan_directory(payload.get("directory", ""))


@router.post("/check")
async def check_model(payload: dict[str, str]) -> dict[str, Any]:
    return await service.check_model(payload.get("endpoint", ""))


@router.get("/ready")
async def get_ready() -> dict[str, Any]:
    return await service.get_ready()


@router.get("/status")
async def get_status() -> dict[str, Any]:
    return await service.status()


@router.get("/health")
async def get_health() -> dict[str, Any]:
    return await service.get_health()


@router.get("/info")
async def get_info() -> dict[str, Any]:
    return await service.get_info()


@router.get("/config")
async def get_config() -> dict[str, Any]:
    return await service.get_config()


@router.post("/config")
async def update_config(payload: dict[str, Any]) -> dict[str, Any]:
    return await service.update_config(payload)


@router.get("/model-state")
async def get_model_state() -> dict[str, Any]:
    """加载 / 卸载运行态与阶段化进度。"""
    return await service.get_runtime()


@router.post("/reload")
async def reload_model(payload: dict[str, Any] = {}) -> dict[str, Any]:
    """启动后台加载；立即返回，进度经 `/model-state` 轮询。"""
    return await service.reload_model(payload)


@router.post("/unload")
async def unload_model() -> dict[str, Any]:
    """卸载模型；加载进行中则改为停止加载。"""
    return await service.unload_model()


@router.post("/chat/submit")
async def chat_submit(payload: dict[str, Any]) -> dict[str, Any]:
    messages = payload.pop("messages", [])
    return await service.chat_submit(messages, payload)


@router.get("/chat/result/{task_id}")
async def chat_result(task_id: str) -> dict[str, Any]:
    return await service.get_chat_result(task_id)


@router.get("/logs")
async def get_logs(
    tail: int = Query(100, ge=1, le=10000, description="Number of tail lines"),
    level: str = Query("", description="Filter by log level"),
) -> str:
    return await service.get_logs(tail, level)


@router.get("/logs/raw")
async def get_logs_raw(
    tail: int = Query(100, ge=1, le=10000, description="Number of tail lines"),
    level: str = Query("", description="Filter by log level"),
) -> dict[str, Any]:
    return await service.get_log_tail(tail, level)
