"""Qwen3-Embedding 本地 OpenAI 兼容服务；只加载本地权重，无隐式下载。"""
from __future__ import annotations

import argparse
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class EmbeddingRequest(BaseModel):
    model: str
    input: str | list[str]


def last_token_pool(hidden: Any, mask: Any) -> Any:
    """采用 Qwen 官方最后有效 token 池化，支持左右 padding。"""
    import torch

    if bool((mask[:, -1].sum() == mask.shape[0]).item()):
        return hidden[:, -1]
    lengths = mask.sum(dim=1) - 1
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]


def create_app(model_path: Path, *, device: str = "auto", max_tokens: int = 8192,
               revision: str = "") -> FastAPI:
    """固定模型、token 上限与池化规则；HTTP 推理串行执行以限制显存。"""
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not model_path.is_dir() or not (model_path / "model.safetensors").is_file():
        raise ValueError(f"缺少本地模型权重：{model_path}")
    if max_tokens < 1 or max_tokens > 32768:
        raise ValueError("max_tokens 必须在 1 至 32768 之间")
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False, padding_side="left"
    )
    model = AutoModel.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=False,
        dtype=dtype, attn_implementation="sdpa",
    ).to(device).eval()
    aliases = {model_path.name, f"Qwen/{model_path.name}"}
    lock = threading.Lock()
    app = FastAPI(title="OpenEval Qwen3 Embedding")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ready": True, "model": model_path.name, "revision": revision,
                "device": device, "pooling": "last_token", "normalize": True,
                "max_tokens": max_tokens, "dimension": model.config.hidden_size}

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": name, "object": "model"}
                                            for name in sorted(aliases)]}

    @app.post("/v1/embeddings")
    def embeddings(body: EmbeddingRequest) -> dict[str, Any]:
        if body.model not in aliases:
            raise HTTPException(400, "embedding model mismatch")
        texts = [body.input] if isinstance(body.input, str) else body.input
        if not texts or len(texts) > 32 or any(not text.strip() for text in texts):
            raise HTTPException(422, "input 必须含 1 至 32 条非空文本")
        if any(len(text) > 4000 for text in texts):
            raise HTTPException(422, "本服务每条输入最多 4000 字符，与 MapFinBen 评分一致")
        vectors = []
        tokens = 0
        with lock, torch.inference_mode():
            # 逐文本计算以限制显存；双方通过同一服务得到完全相同的向量。
            for text in texts:
                inputs = tokenizer(text, padding=True, truncation=True,
                                   max_length=max_tokens, return_tensors="pt").to(device)
                hidden = model(**inputs, use_cache=False).last_hidden_state
                pooled = last_token_pool(hidden, inputs["attention_mask"]).float()
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(normalized[0].cpu().tolist())
                tokens += int(inputs["attention_mask"].sum().item())
        return {"object": "list", "model": body.model,
                "data": [{"object": "embedding", "index": i, "embedding": vector}
                         for i, vector in enumerate(vectors)],
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}

    return app


def main() -> None:
    """单独启动嵌入服务，不改变现有模型服务。"""
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18003)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--revision", default="")
    args = parser.parse_args()
    app = create_app(args.model_path, device=args.device,
                     max_tokens=args.max_tokens, revision=args.revision)
    uvicorn.run(app, host=args.host, port=args.port, http="h11")


if __name__ == "__main__":
    main()
