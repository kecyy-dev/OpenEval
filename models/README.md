# 模型目录

本目录是 `llm_server` 的默认模型扫描路径（`OPE_LLM_MODEL_DIR`）。**仓库不
包含任何权重**，需自行下载：

```bash
uv run python scripts/hf_download.py Qwen/Qwen3-4B
```

脚本会把权重放到 `models/<模型名>/`。可用镜像加速：

```bash
uv run python scripts/hf_download.py Qwen/Qwen3-4B --mirror
```

或作为 `openeval-cli` 子命令：

```bash
uv run openeval-cli download Qwen/Qwen3-4B
```

省略 `--dest` 时落到本目录；指定 `--dest` 时该目录即为最终落点，不再追加
模型名（便于把权重放到仓库外的共享盘）：

```bash
uv run openeval-cli download Qwen/Qwen3-4B --dest D:/models-out
```

## 目录结构要求

`llm_server.engines.discover_models()` 逐个扫描本目录的**子目录**，判定条件是
深度 3 层内存在 `.safetensors` 文件。目录结构应形如：

```
models/
└── Qwen3-4B/
    ├── config.json
    ├── tokenizer.json
    └── model-00001-of-00002.safetensors
```

下载完成后刷新 WebUI 的模型列表即可看到新模型。

## 只认本地权重

`model_path` 必须指向本地目录。填 HF repo id（如 `Qwen/Qwen3-4B`）会被拒绝
并报错 —— OpenEval 不会在加载时隐式联网下载。