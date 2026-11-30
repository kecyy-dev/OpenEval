# 外部 HF 模型与 Qwen3 嵌入服务

按实际部署填写生成服务地址和模型 ID。以下示例的生成服务监听本机 18001 端口，嵌入服务监听本机 18003 端口。

外部生成服务示例为 `http://127.0.0.1:18001/v1/chat/completions`。
配置模型 ID：`Qwen2.5-7B-Instruct`。该服务没有 `/v1/models` 或 `/health`，
因此使用显式 `openai_chat` 模式，不自动把标准 OpenAI 模型校验降级。

```powershell
$env:OPE_EVALUATOR_LLM_API_MODE = "openai_chat"
$env:OPE_EVALUATOR_LLM_BASE_URL = "http://127.0.0.1:18001/v1"
$env:OPE_EVALUATOR_LLM_MODEL_ID = "Qwen2.5-7B-Instruct"
$env:OPE_EVALUATOR_EMBEDDING_BASE_URL = "http://127.0.0.1:18003/v1"
$env:OPE_EVALUATOR_EMBEDDING_MODEL = "Qwen3-Embedding-0.6B"
$env:NO_PROXY = "127.0.0.1,localhost"
```

`openai_chat` 要求显式模型 ID，并拒绝任务或返回的模型 ID 与配置不一致。
服务不提供模型身份时，报告的 `inference.model_verification` 为
`configured_only`。这不是远端权重身份的验证，需服务管理者保证实际加载模型。
模型名不出现在响应时仍可解析；token 用量缺失时框架字段为 0，不能把它当作
真实用量。提供的 HF 脚本忽略 model、top_p 等额外字段，最多生成 512 token。

## 本地嵌入服务

先显式下载 `Qwen/Qwen3-Embedding-0.6B` 到 `./models/Qwen3-Embedding-0.6B`，
随后启动：

```powershell
uv run --no-sync python scripts/embedding_server.py --model-path ./models/Qwen3-Embedding-0.6B
```

服务仅从本地读取模型和 tokenizer，禁止隐式下载或执行模型仓库远程代码。
采用 Qwen 官方 last-token 池化和 L2 归一化；不添加检索 query 指令，摘要参考与
预测采用相同编码方法。接口为 `/v1/embeddings`，模型名可用短名或 Qwen 前缀名。
默认监听 localhost:18003，CUDA 使用 FP16，CPU 使用 FP32；逐文本计算以限制显存。
默认 token 上限为 8192，可用 `--max-tokens` 设置；每条最多 4000 字符，与
MapFinBen 评分前处理一致。`/health` 记录模型、device、revision 标签和编码规则。

`--revision` 是追踪标签，不替代权重哈希校验。正式验收应固定仓库 revision、
权重 SHA256、tokenizer 文件及服务配置，两套框架使用同一嵌入端点。

环境不可用时重新同步全部 workspace 成员，避免依赖旧机器的绝对解释器路径。
