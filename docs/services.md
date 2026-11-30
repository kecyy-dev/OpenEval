# 守护进程、模型服务与评测服务

表内端口和本机 URL 均为默认值。四个内部服务端口可在 `data/ports.json` 中配置，
Linux 首次交互启动询问，`./start.sh --ports` 可重设；默认内部调用地址随之更新。
对外 API 端口在模型服务页面单独设置。详见 [命令参考](cli.md#本机服务端口)。

## 守护进程 (Daemon)

```
daemon/
├── pyproject.toml           # workspace 成员，暴露 openeval 命令
└── src/daemon/
    ├── __init__.py
    ├── cli.py               # openeval 命令入口（参数解析 + 信号处理）
    └── main.py              # DaemonProcess 实现
```

**工作流程：**
1. `openeval` 命令启动 `DaemonProcess`（前台运行）
2. 依次启动所选服务（webui / llm / evaluator）作为后台子进程
3. 每 `CHECK_INTERVAL`（5s）检测存活
4. 子进程退出自动重启（限速：60s 内最多 5 次，重启前冷却 3s）
5. 收到 `SIGINT`/`SIGTERM` 时优雅关闭所有子进程

服务名、端口、健康路径来自 `libs/common` 的 `registry.py`，与 CLI 共用。
常量与健康检查语义详见 [cli.md](cli.md#openeval--守护进程)。

---

## 模型服务 (LLM Server)

### 对外 OpenAI API

在 WebUI「本地模型服务 → 对外 OpenAI API」中创建 API Key，再启用服务。
默认关闭；独立监听端口默认为 `20004`，可设置端口和监听范围
（所有网络接口 `0.0.0.0` 或仅本机 `127.0.0.1`），保存后立即应用。
不能使用其他内部服务的端口；端口占用或保存失败会报告错误并尝试恢复原监听。
同一模型进程、同一推理队列供内部评测和外部请求共用，无需重复加载权重。

对外监听器仅提供以下两个端点，不提供模型加载、卸载、配置、日志或管理文档：

| 端点 | 说明 |
|------|------|
| `GET /v1/models` | 仅返回当前就绪的生成模型 |
| `POST /v1/chat/completions` | OpenAI 格式文本对话；开启流式响应后支持 SSE 分片与可选 usage |

所有请求都需要 `Authorization: Bearer <API Key>`。支持 `max_tokens` 与
`max_completion_tokens`（同时给出时必须一致），以及 temperature、top_p、top_k；
支持 `n=1`；非流式为默认方式。启用 `streaming_enabled` 后，HF / lm_eval HF 引擎支持 `stream=true`，按生成进度返回 `chat.completion.chunk` 和 `[DONE]`；`stream_options.include_usage=true` 会追加用量分片。其他引擎仍可使用非流式，流式请求会明确报错。不支持工具调用、多模态、embeddings 或 Responses。
不受支持的字段明确报错。无效密钥返回 401，额度不足返回 429；错误使用
`{"error":{"message":"...","type":"...","param":null,"code":"..."}}` 格式。
请求体上限为 1 MiB。公网部署应将这个独立端口放在 HTTPS 反向代理后。

每个 Key 仅提供额度和并发限制：

| 限制 | 默认值 | 说明 |
|------|--------|------|
| 额度 | 0.1 Mtokens | 输入与输出 Token 合计，1 Mtokens = 1,000,000 Token；可设为不限额 |
| 并发上限 | 1 | 以 Key 为单位，包含排队等待的生成请求 |

没有请求次数、请求频率或单次输出 Token 上限。调用方仍可用 `max_tokens` / `max_completion_tokens` 指定本次生成长度；未填写时采用模型默认生成长度。模型自身上下文容量仍然生效。

请求先占用并发名额并预扣输出额度，再按模型的聊天模板和 Tokenizer 计算输入额度；输入与输出合计预算不足时在生成前拒绝，并释放预扣及名额。完成后按实际 prompt_tokens + completion_tokens 结算，归还剩余额度。未知消耗保留预扣，避免通过异常或断连绕过额度；流式断开后等待后台生成结束再结算。

额度周期支持秒、分钟、小时、天、周、月、年和不限量，周期数量为 1–1000。固定时长周期按 UTC Unix 纪元对齐，月/年按 UTC 日历划分；默认每 1 天重置。`quota_mtokens=null` 或周期选择不限量时不限制额度。状态返回 `period_started_at`、`resets_at`，用量包含 `total_tokens`、`reserved_tokens`、输入与输出明细。

旧每日/周期输出额度按 1,000,000 Token 换算为 Mtokens，旧请求次数、频率及单次输出配置不再执行，也不再返回这些限制字段。已记录的输入与输出 Token 一并计入当前周期。修改配置不清零历史用量；停用密钥拒绝新请求。内部评测不消耗对外 Key 额度，但共享模型执行资源。

配置、Key 哈希和用量保存在模型服务 state_file 同目录的 `public-api.sqlite`，
可用 `OPE_LLM_PUBLIC_API_DB` 指定独立位置。只保存随机密钥的 SHA-256 哈希和短前缀，
明文仅创建时返回一次，不进入配置、报告或日志；遗失后停用并新建。
重启恢复开关与配额，未结束请求标记失败并保留预扣。数据库仍应作为本机私有运行数据保护。
当前实现由单个模型服务进程拥有，不支持多个模型服务进程共用此数据库或配额。

内部管理端点：`GET/POST /public-api`、`POST /public-api/keys`、
`POST /public-api/keys/{id}`；WebUI 对应 `/api/models/public-api...`。
内部模型服务现在仅接受回环来源，且自带启动入口不信任转发头；
远程客户端使用独立对外端口，不能通过把内部 host 改为 `0.0.0.0` 绕过鉴权。
WebUI 仍是本地管理工具，没有公网登录鉴权。

调用示例（使用实际服务器地址、端口和已加载模型 ID）：

```bash
curl http://SERVER:20004/v1/chat/completions \
  -H "Authorization: Bearer $OPENEVAL_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"MODEL_ID","messages":[{"role":"user","content":"你好"}],"max_completion_tokens":128,"stream":false}'
```

```
apps/llm_server/
├── pyproject.toml
└── src/llm_server/
    ├── main.py, config.py, server.py
    ├── progress.py          # LoadProgress 阶段模型、取消令牌、权重字节进度
    ├── public_api.py       # 独立对外监听、鉴权、OpenAI 格式和启停
    ├── public_api_store.py # API 配置、Key 哈希、策略和用量事务
    ├── runtime.py           # EngineManager：并发闸门、后台加载、进度、取消、卸载
    ├── engines/             # 推理引擎层
    │   ├── base.py          # BaseEngine / NoopEngine / EngineResult
    │   ├── __init__.py      # 后端选择器、模型发现、模型目录读写、平台守卫
    │   ├── vllm_engine.py   # LMEvalVLLMEngine
    │   └── hf_engine.py     # HFEngine / LMEvalHFEngine
    └── routers/
        ├── chat.py          # POST /v1/chat/completions
        └── models.py        # GET /v1/models
```

### 离线约束

**推理期不下载。** `OpenEval 不在推理链路上自动下载任何模型或数据集。`
`model_path` 只接受本地目录，`hf_engine.py` 的 `_require_local_path()` 会拦截
HF repo id（如 `Qwen/Qwen3-4B`）并报错，`from_pretrained` 一律带
`local_files_only=True`。

**下载是显式动作。** 资源获取由用户在两处显式触发，二者都不在推理链路上：

| 入口 | 适合场景 | 说明 |
|------|----------|------|
| WebUI「资源下载」页（下载服务 20003） | 交互式、需要进度与取消 | 推荐；可改下载目录 |
| `openeval-cli download` / `scripts/hf_download.py` | 脚本化、首次拉取 | 无进度条，单文件模式 |

评测数据集同理由这条约束排除 lm_eval 的现成基准（`ConfigurableTask.__init__`
触发 `datasets.load_dataset()`，需联网），因此评测服务使用自建 JSONL 后端。

模型扫描目录默认为仓库内 `models/`（`OPE_LLM_MODEL_DIR`），跨平台无硬编码
路径。数据集默认在 `data/datasets/`，详见各自的 README。

### 模型目录

模型目录由模型服务单点持有，WebUI 只做代理，因此"UI 里看到的模型"与
"服务实际会加载的模型"必然一致。

| 端点 | 用途 |
|------|------|
| `GET /model-dir` | 当前生效目录、默认值、来源标记与发现结果 |
| `POST /model-dir` | 切换目录、重新发现，并**落盘持久化** |
| `POST /model/scan` | 只扫描不落盘，用于预览尚未应用的目录 |

发现规则：`model_dir` 下**直接子目录**中含 `*.safetensors`（递归 3 层）的
才算模型；`.` 前缀目录跳过。命中后附带 `model_type`、`architectures`、
`has_tokenizer`、`formats`，供 UI 直接渲染。

`GET /model-dir` 的 `directory` 字段含义：

| 字段 | 说明 |
|------|------|
| `directory` | 当前生效目录（绝对路径） |
| `default` | 项目内置目录 `<repo>/models` |
| `is_default` | 当前是否仍用项目默认目录 |
| `pinned` | `OPE_LLM_MODEL_DIR` 已显式设置，UI 保存不生效 |
| `persisted` | 落盘的值，下次启动自动沿用 |
| `count` / `models` | 发现数量与明细 |

**持久化**：`POST /model-dir` 写入 `OPE_LLM_STATE_FILE`（默认
`data/llm_server.json`，原子替换）。启动时 `apply_persisted_model_dir()`
回填，三重约束：只生效一次；`OPE_LLM_MODEL_DIR` 优先；`model_dir` 被调用方
显式改过时保留调用方的值（持久化值只替换代码默认值）。

### 加载进度与停止

加载是分钟级的后台任务，`POST /model/reload` 立即返回 **202**，进度经
`GET /model/status`（或 `/health` 的 `progress`）轮询。

`progress` 字段形如：

```json
{
  "stage": "weights", "label": "加载模型权重", "percent": 61.5,
  "message": "加载权重 4.7 GiB / 7.6 GiB", "elapsed": 42.3,
  "cancelled": false, "error": null, "terminal": false
}
```

阶段与百分比锚点（`progress.py`）：

| stage | 区间 | 说明 |
|-------|------|------|
| `queued` | 0 | 已排队 |
| `discover` | 5 | 扫描模型目录 |
| `release` | 15 | 卸载旧模型、清显存 |
| `engine` | 25 | 选择并初始化后端 |
| `weights` | 30 ~ 88 | 读权重；按 safetensors 分片累计字节给出细粒度百分比 |
| `device` | 88 | 迁移到运行设备 |
| `compile` | 94 | `torch.compile` |
| `ready` | 100 | 完成 |
| `cancelling` | — | 已请求停止，等待当前读取返回 |
| `cancelled` | 0 | 已停止，显存已释放 |
| `failed` | 0 | 失败，`error` 带原因 |

`model_status` 取值：`ready` / `unavailable`（空闲）/ `loading` /
`cancelling` / `unloading` / `error`。

**停止加载**：`POST /model/unload` 是"停止"与"卸载"的统一入口。加载进行中时
它只发出取消信号并返回 `{"status": "cancelling"}`。

> 权重读取（`from_pretrained`）是不可中断的调用，取消在阶段检查点之间生效。
> 已经进入该调用的那次读取无法强杀：此时进度显示 `cancelling`，等它返回后
> 引擎被显式 `unload()` 释放显存，UI 如实显示"等待释放"，不谎称已中止。
> 若在阶段之间取消（如仍处于 `release`），则完全不进入权重读取。

#### 权重进度的实现方式

`transformers` 在模块导入期就绑定了 `from safetensors import safe_open`
（`modeling_utils` 顶部），分片权重走的是 `safe_open(...).get_tensor(...)`
而不是 `load_file`。因此 `weight_progress()` 包裹的是
`transformers.modeling_utils.safe_open` 这个**名字**，按已读取的张量数
推算字节进度；`safetensors.torch.load_file` 作为单文件权重的兜底入口。
两者都在退出时还原，任何一步失败都静默降级为阶段级进度。

同时关闭 transformers 自带的 tqdm 进度条（`disable_progress_bar()`）——
它写 stderr，被守护进程重定向到 `DEVNULL` 后用户根本看不见，却会和新进度条
重复显示。

### Windows 内存与页面文件

`os error 1455`（页面文件太小）**不是显存不足**，是 Windows 的
`ERROR_COMMITMENT_LIMIT`：safetensors 用内存映射读权重，瞬时提交量约为
模型大小的两倍（7.5 GiB 的 bf16 权重实测需要约 15 GiB 提交额度）。

参考量级（本机实测）：

| 指标 | 值 |
|------|-----|
| 物理内存 / 提交上限 | 31.7 GB / 37.9 GB（页面文件仅 6.4 GB） |
| 其他应用运行时的已提交 | 22 GB → 加载余量约 15 GB |
| 加载 7.5 GiB 权重的瞬时需求 | 约 15 GiB |
| 权重实际占用显存 | 7.49 GB（bf16，12 GB 显存的 3060 绰绰有余） |

该次现场的瓶颈是 Windows 系统提交额度，不代表其他模型或机器没有显存限制。余量不足时报 1455。该错误
会被翻译成可操作提示（`describe_load_error()`），提示关闭占内存的应用或
在「系统属性 → 高级 → 性能设置 → 高级 → 虚拟内存」调大页面文件。

### 引擎选择策略

`create_engine(backend)` 中解析：

| backend | 实现 | 说明 |
|---------|------|------|
| `auto` | 复用当前进程上次后端，首次默认 `lm_eval` | 不表示跨重启持久化后端 |
| `lm_eval` | `LMEvalHFEngine` | lm_eval 的 HFLM，默认路径 |
| `hf` | `HFEngine` | 直接调 transformers，`torch.compile` 可用 |
| `vllm` | `LMEvalVLLMEngine` | 非 Windows 平台才可用 |

vLLM 在原生 Windows 上一律不可用（`backend_capabilities()` 会剔除该选项，
显式请求返回 `VLLM_WINDOWS_ERROR`）。

### 配置 (OPE_LLM_*)

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OPE_LLM_HOST` | `127.0.0.1` | |
| `OPE_LLM_PORT` | `20001` | |
| `OPE_LLM_MODEL_DIR` | `<repo>/models` | 模型扫描根目录；显式设置时锁定 UI 保存值 |
| `OPE_LLM_STATE_FILE` | `<repo>/data/llm_server.json` | 运行期设置落盘位置（当前仅 `model_dir`） |
| `OPE_LLM_PUBLIC_API_DB` | 空，使用 state_file 同目录的 `public-api.sqlite` | 对外监听、密钥哈希和用量数据库 |
| `OPE_LLM_MODEL_NAME` | `""` | 显式加载时用于模型选择；启动不自动加载扫描结果 |
| `OPE_LLM_MODEL_PATH` | `None` | 显式指定权重目录时覆盖 |
| `OPE_LLM_LM_EVAL_DTYPE` | `auto` | |
| `OPE_LLM_LM_EVAL_TRUST_REMOTE_CODE` | `True` | |
| `OPE_LLM_LM_EVAL_USE_FAST_TOKENIZER` | `True` | |
| `OPE_LLM_LM_EVAL_ADD_BOS_TOKEN` | `None` | |
| `OPE_LLM_LM_EVAL_MAX_MODEL_LEN` | `None` | |
| `OPE_LLM_VLLM_TENSOR_PARALLEL_SIZE` | `1` | |
| `OPE_LLM_VLLM_GPU_MEMORY_UTILIZATION` | `0.9` | |
| `OPE_LLM_VLLM_MAX_MODEL_LEN` | `None` | |
| `OPE_LLM_VLLM_DTYPE` | `auto` | |
| `OPE_LLM_VLLM_DATA_PARALLEL_SIZE` | `1` | |
| `OPE_LLM_HF_DEVICE_MAP` | `auto` | |
| `OPE_LLM_HF_TORCH_DTYPE` | `float16` | |
| `OPE_LLM_HF_LOAD_IN_8BIT` / `_4BIT` | `False` | |
| `OPE_LLM_INFERENCE_MAX_CONCURRENCY` | `1` | 并发闸门 |
| `OPE_LLM_INFERENCE_QUEUE_SIZE` | `8` | 排队上限，超出返回 429 |
| `OPE_LLM_INFERENCE_TIMEOUT_SECONDS` | `300.0` | 排队与推理各自超时 |
| `OPE_LLM_MAX_ALLOWED_TOKENS` | `32768` | `/config` 写入上限 |
| `OPE_LLM_MAX_TOKENS` | `512` | 默认最大输出 |
| `OPE_LLM_TEMPERATURE` | `0.7` | |
| `OPE_LLM_TOP_P` | `0.95` | |
| `OPE_LLM_ENABLE_THINKING` | `True` | |
| `OPE_LLM_LOG_LEVEL` | `INFO` | 控制标准流，文件始终 DEBUG |
| `OPE_LLM_LOG_FILE` | `<cwd>/logs/llm_server.log` | 5 MiB × 3 轮转 |

`MODEL_DIR` 默认指向仓库内 `models/`，跨平台无差异；仓库不含任何权重，
需先用 `scripts/hf_download.py` 下载。用户可在 WebUI 里改目录，保存后写入
`OPE_LLM_STATE_FILE`，下次启动自动沿用。

### API 端点

下表为内部模型服务端口，仅接受本机回环来源；外部接口见前面的对外 API 章节。

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查（含 `model_status`、`busy`、`progress`） |
| GET | `/ready` | 就绪检查，未就绪返回 **503** |
| GET | `/model/status` | 加载 / 卸载运行态与阶段化进度 |
| GET | `/info` | 服务与引擎信息 |
| GET | `/logs?tail=&level=` | 日志，响应含 `lines`/`total`/`scanned`/`truncated`/`file` |
| GET | `/config` | 读取生成参数与后端能力 |
| POST | `/config` | 更新生成参数（受 `max_allowed_tokens` 约束） |
| GET | `/model-dir` | 当前模型目录、来源标记与发现结果 |
| POST | `/model-dir` | 切换模型目录并持久化 |
| POST | `/model/scan` | 预览扫描指定目录（不落盘） |
| POST | `/model/reload` | 启动后台加载，返回 **202**；已有任务在跑返回 **409** |
| POST | `/model/unload` | 卸载模型并释放显存；加载中则改为停止加载 |
| GET/POST | `/public-api` | 查看与设置独立对外 API |
| POST | `/public-api/keys`、`/public-api/keys/{id}` | 创建 Key、修改启停与策略 |
| GET | `/v1/models` | 内部模型列表（含发现的模型） |
| POST | `/v1/chat/completions` | 聊天补全（非流式，`stream=true` 返回 400） |

`routers/*.py` 的 `build_router(engine)` 每次返回独立 `APIRouter`，因此
`create_app()` 可在同进程内安全调用多次。`EngineManager` 挂在
`app.state.engine_manager`，便于端点与测试取用。

### 错误码

| 状态码 | 触发条件 |
|--------|----------|
| 202 | `/model/reload` 已受理，进度见 `/model/status` |
| 400 | `stream=true`；`model` 与已加载模型不一致；vLLM 不可用；模型目录不存在 |
| 409 | `/model/reload` 时已有加载 / 切换任务在跑 |
| 422 | 请求体字段校验失败（如 `max_tokens < 1`、缺 `directory`） |
| 429 | 排队超过 `inference_queue_size` |
| 500 | 推理异常 |
| 504 | 排队或推理超过 `inference_timeout_seconds` |
| 503 | `/ready` 未就绪 |

---

## 下载服务 (Downloader)

下载服务默认使用 Hugging Face 官方与 ModelScope，hf-mirror.com 默认关闭、可选回退；跨源搜索、文件核验聚合、独立凭据
及下载前版本复核见 [三来源下载](modelscope.md)。ModelScope 使用独立 SDK 与令牌，
不是将其地址作为 HuggingFace endpoint。

```
apps/downloader/
├── pyproject.toml
└── src/downloader/
    ├── main.py, config.py, server.py
    ├── hub.py               # 仓库 ID 校验、落盘规划、远端探查、带进度的下载
    └── tasks.py             # DownloadManager：排队、进度、取消、并发上限、历史淘汰
```

只做一件事：把 HuggingFace 上的文件放到本地磁盘。**不持有模型、不参与推理**，
因此重启下载服务不会影响已加载的模型。

### 与"运行期不下载"的关系

推理侧仍然只接受本地路径 —— `hf_engine._require_local_path()` 会拦截 HF repo
id，`from_pretrained` 一律带 `local_files_only=True`。**下载永远由用户在
WebUI 或 CLI 显式触发一次**，不会被推理链路隐式发起。下载完成后，模型服务
需要用户在「模型服务」页刷新目录才能看到新权重（两个服务的目录配置相互独立）。

### 下载源（三选一预设）

下载源是**预设**而不是自由文本，避免"到底走的是哪个源"这种歧义：

| 预设 | 实际地址 | 说明 |
|------|----------|------|
| `official` | `""`（用 hub 内置默认） | huggingface.co |
| `mirror` | `https://hf-mirror.com` | 国内直连官方超时时的常规选择 |
| `custom` | 用户填的 http(s) 地址 | 内网镜像 / 私有 Hub |

切换预设**不会清空**已填的自定义地址，来回切换不用重打。只提交 `endpoint`
而没选预设时，默认按 `custom` 处理。

`GET /config` 的相关字段：

| 字段 | 说明 |
|------|------|
| `source` | 当前模式：`official` / `mirror` / `custom` / `env` |
| `source_label` | 中文名，供 UI 显示 |
| `source_url` | 实际地址（官方源为空串） |
| `source_display` | 展示用，官方源时为 `huggingface.co` |
| `source_locked` | 被环境变量锁定，UI 应置灰 |
| `source_options` | 三个预设的 `{value,label,url}`，前端据此渲染下拉框 |
| `endpoint` | 用户填的自定义地址（与模式解耦，便于切换） |

**优先级**：环境变量（`HF_ENDPOINT` > `OPE_DOWNLOADER_ENDPOINT`）> 持久化
`source`/`endpoint` > 默认 `official`。环境变量生效时 `source` 报 `env` 且
`source_locked=true`，`POST /config` 改下载源返回 400。

两处防御：自定义地址非法时 `resolve_source()` 退回官方源（不拿坏地址去请求）；
回填时若 `source=custom` 但地址缺失或非法，则**整体放弃**，不留下
"选了自定义却没地址"的自相矛盾状态。

`POST /config` 先算出目标状态并校验，通过后才赋值 + 落盘——被拒绝的请求不得
留下任何持久化改动。

### 下载目录

| 设置 | 默认值 | 环境变量（设置后 UI 保存不生效） |
|------|--------|----------------------------------|
| `model_dir` | `<repo>/models` | `OPE_DOWNLOADER_MODEL_DIR` |
| `dataset_dir` | `<repo>/data/datasets` | `OPE_DOWNLOADER_DATASET_DIR` |
| `source` / `endpoint` | `official` / `""` | `HF_ENDPOINT`、`OPE_DOWNLOADER_ENDPOINT` |
| `token` | 空 | `HUGGINGFACE_HUB_TOKEN` |

目录保存后写入 `data/downloader.json`（原子替换），下次启动自动沿用。优先级
与模型服务一致：代码默认值 < 持久化文件 < 环境变量。`token` 落盘为明文但
**接口只回显掩码**（`has_token` + `********`）。

落盘布局为 `<根目录>/<仓库名末段>/`，例如 `D:\models\Qwen3-4B`。

### 输入校验（两道防线）

仓库 ID 是不可信输入，会被拼进文件路径：

1. `validate_repo_id()` 做字符白名单（`^[A-Za-z0-9][A-Za-z0-9._-]*$`，最多
   两段），拒绝 `..`、路径分隔符、`\:*?"<>|` 等；
2. `plan_target()` 再校验最终路径确实位于配置的根目录内。

`allow_patterns` 支持逗号或分号分隔的 glob，例如 `*.safetensors`、
`*.parquet,*.jsonl`。

### 进度与取消

进度来自 `huggingface_hub` 内部的 tqdm。**注入点必须选对**：

* `snapshot_download(tqdm_class=...)` 只作用于**外层文件计数条**
  （`total` 是文件数），拿不到字节数；
* 真正的字节进度在 `utils/tqdm.py` 的 `_get_progress_bar_context()` 里，
  它硬编码引用同模块的全局 `tqdm`。而 `huggingface_hub.utils.tqdm` 这个名字
  在包 `__init__` 里被同名**类**覆盖，因此只能经 `sys.modules` 取真正的模块
  对象再替换其全局名。

`track_download_progress()` 就是这么做的，产出真实的
`已下载 230.9 MiB / 1.4 GiB（10 个文件）`。两点补充：

* **分母**优先用下载前一次元数据查询拿到的体积，避免新文件开始时分母变大、
  百分比倒退；带 `allow_patterns` 时只统计**命中文件**的大小，否则分母是整个
  仓库而实际只下一部分，进度会长时间停滞再突然跳满。查不到体积时退化为
  "已见文件之和"并加单调下限。
* **取消**同样靠 `update()` 里的检查生效，所以即使不接进度回调也必须挂钩
  ——只上报不检查会让取消静默失效。取消粒度约等于一个数据块；已下载部分
  留在 hub 缓存里，下次续传。

任务状态机：`pending → running → done / failed / cancelled`。并发上限
`max_concurrent`（默认 2），排队上限 `max_pending`（默认 20），历史保留
`max_history`（默认 50，只淘汰已结束任务）。

### 体积上限

`max_repo_gb` 是防"手滑填错 ID"的闸门（默认 0 = 不限制）。设了上限却查不到
仓库体积时会**中止下载**并给出提示 —— 放行等于闸门失效。注意该校验不依赖
是否接了进度回调；且上限针对**整个仓库**，而不是 `allow_patterns` 过滤后的
子集，否则"下全量"就能绕过闸门。

### 配置 (OPE_DOWNLOADER_*)

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OPE_DOWNLOADER_HOST` | `127.0.0.1` | |
| `OPE_DOWNLOADER_PORT` | `20003` | |
| `OPE_DOWNLOADER_MODEL_DIR` | `<repo>/models` | 模型下载根目录 |
| `OPE_DOWNLOADER_DATASET_DIR` | `<repo>/data/datasets` | 数据集下载根目录 |
| `OPE_DOWNLOADER_ENDPOINT` | `""` | 自定义下载源；`HF_ENDPOINT` 优先于它 |
| `OPE_DOWNLOADER_SOURCE` | `official` | 下载源预设：`official` / `mirror` / `custom` |
| `OPE_DOWNLOADER_TOKEN` | `""` | HF 访问令牌（私有 / gated 仓库） |
| `OPE_DOWNLOADER_CACHE_DIR` | `<repo>/.hf-cache` | hub 共享缓存根目录 |
| `OPE_DOWNLOADER_MAX_CONCURRENT` | `2` | 同时进行的下载数（1~8） |
| `OPE_DOWNLOADER_MAX_REPO_GB` | `0` | 单仓库体积上限，0 表示不限制 |
| `OPE_DOWNLOADER_MAX_HISTORY` | `50` | 内存中保留的任务条数 |
| `OPE_DOWNLOADER_STALL_TIMEOUT` | `0` | 保留字段，0 表示不限制 |
| `OPE_DOWNLOADER_STATE_FILE` | `<repo>/data/downloader.json` | 运行期设置落盘位置 |
| `OPE_DOWNLOADER_LOG_LEVEL` | `INFO` | 控制标准流，文件始终 DEBUG |
| `OPE_DOWNLOADER_LOG_FILE` | `<cwd>/logs/downloader.log` | 5 MiB × 3 轮转 |

### API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查（含进行中任务数与 hub 版本） |
| GET | `/ready` | 就绪检查 |
| GET | `/info` | 服务信息、下载源、目录与限制 |
| GET | `/config` / POST | 读取 / 更新目录、下载源、令牌 |
| GET | `/dirs` | 两个根目录的当前值与来源标记 |
| GET | `/local?kind=model\|dataset` | 列出已下载到本地的资源 |
| POST | `/inspect` | 查询远端仓库文件清单与体积，不下载 |
| POST | `/download` | 启动下载，返回 **202** + 任务 |
| GET | `/tasks` / `/tasks/{id}` | 任务列表 / 单个任务（含进度） |
| POST | `/tasks/{id}/cancel` | 取消下载 |
| POST | `/tasks/{id}/remove` | 从历史移除已结束任务 |
| POST | `/tasks/clear` | 清理全部已结束任务 |
| GET | `/logs?tail=&level=` | 日志，响应含 `lines`/`total`/`scanned`/`truncated`/`file` |

下载任务历史清理沿用 POST；当前 WebUI 因评测任务删除已允许 DELETE，不能据此假定 CORS 只允许 GET/POST/OPTIONS。

### 错误码

| 状态码 | 触发条件 |
|--------|----------|
| 202 | `/download` 已受理，进度见 `/tasks/{id}` |
| 400 | 仓库 ID / 资源类型非法；目录不存在；未知下载源预设；自定义地址为空或非 http(s)；环境变量锁定；查询远端失败 |
| 404 | 任务不存在 |
| 409 | 同一仓库已有任务在进行 |
| 422 | 请求体字段校验失败 |
| 429 | 排队任务已达 `max_pending` |
| 500 | 未预期异常 |

---

## 评测服务 (Evaluator)

```
apps/evaluator/
├── pyproject.toml
└── src/evaluator/
    ├── main.py, config.py, server.py
    ├── models.py           # TaskStatus 枚举 + 状态转移表 + 领域 dataclass
    ├── db.py               # aiosqlite 连接、WAL、user_version 迁移
    ├── repository.py       # 五张表 CRUD + 状态转移校验
    ├── datasets.py         # 本地 jsonl 数据集读取（防目录穿越）
    ├── prompts.py          # prompt 模板与占位符校验
    ├── metrics.py          # 指标注册表 + 分数聚合 + 报告汇总
    ├── inference.py        # llm_server 的 HTTP 客户端（不 import 对方代码）
    ├── runner.py           # TaskRunner：单 worker 队列、取消、看门狗、续评
    └── routers/            # catalog / tasks / reports
```

完整闭环已落地：建任务 → 后台执行 → 逐样本算分 → 落库 → 出报告，
支持取消与断点续评。数据库连接与执行器挂在 `app.state`，lifespan 负责开关。

### 配置 (OPE_EVALUATOR_*)

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OPE_EVALUATOR_HOST` | `127.0.0.1` | |
| `OPE_EVALUATOR_PORT` | `20002` | |
| `OPE_EVALUATOR_SQLITE_PATH` | `data/eval.db` | evaluator 的评测记录数据库；其他服务独立持久化 |
| `OPE_EVALUATOR_DATASET_DIR` | `data/datasets` | 只读。与下载服务的 `dataset_dir` 独立配置，默认同值 |
| `OPE_EVALUATOR_LLM_BASE_URL` | `http://127.0.0.1:20001` | 模型服务地址 |
| `OPE_EVALUATOR_INFERENCE_TIMEOUT` | `600.0` | 单次推理超时（秒） |
| `OPE_EVALUATOR_TASK_MAX_SECONDS` | `0.0` | 单任务时长上限，0 = 不限（看门狗） |
| `OPE_EVALUATOR_RUNNER_QUEUE_SIZE` | `8` | 排队等待的任务上限 |
| `OPE_EVALUATOR_LOG_LEVEL` | `info` | |
| `OPE_EVALUATOR_RELOAD` | `False` | |
| `OPE_EVALUATOR_LOG_FILE` | `./logs/evaluator.log` | 5 MiB × 3 轮转 |

### API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| GET | `/info` | 服务信息（含 `runner` 执行器快照） |
| GET | `/logs?tail=&level=` | 读取轮转日志（返回纯文本） |
| POST | `/shutdown` | 延迟 SIGTERM 优雅关闭 |
| GET | `/datasets`、`/metrics`、`/prompt-templates` | 建任务表单的清单数据 |
| GET/POST | `/tasks` | 列表（`status` 过滤 + 状态计数）/ 创建 |
| GET/DELETE | `/tasks/{id}` | 详情（含报告与样本计数）/ 删除 |
| POST | `/tasks/{id}/run`、`/cancel`、`/report` | 执行或续评 / 取消 / 重算报告 |
| GET | `/tasks/{id}/results`、`/events` | 样本结果分页 / 事件时间线 |
| GET | `/reports`、`/reports/{task_id}` | 报告列表与详情 |

错误映射：`TaskNotFound`/`ReportNotFound`→404，非法转移/不可运行/运行中删除→409，
数据集/模板/指标非法→422，推理不可用→502。

任务执行串行：llm_server 的 `inference_max_concurrency` 默认 1，并发下发多个
任务只会排队后超时。

---

## 公共库 (libs/common)

| 模块 | 内容 |
|------|------|
| `ports.py` | 内部端口文件、环境变量覆盖、首次交互与 `--ports` 配置向导 |
| `registry.py` | 服务注册表（键/标签/包/模块/端口/健康路径）、日志格式常量、CORS 白名单、仓库根定位 |
| `logs.py` | 轮转日志处理器装配、级别过滤、末尾切片读取 |
| `state.py` | `StateStore`：运行期设置的 JSON 持久化（临时文件 + 原子替换） |

无第三方依赖，可被任意包安全引用。

`StateStore` 由模型服务与下载服务共用：两者的"目录保存在哪"是同一类问题，
各写一份必然漂移。读侧对缺失/损坏文件降级为空字典，写侧失败只记日志 ——
持久化是增强，不该让请求失败。

---

## 当前实现边界

已知能力范围与验证边界：

- **lm_eval 的两层含义**：模型服务已有 lm_eval HFLM 推理后端；evaluator 没有直接运行 lm_eval 现成基准套件。评测任务通过 OpenEval 自身的执行器运行
- **非流式对话**：`/v1/chat/completions` 不支持 `stream`
- **vLLM**：仅 Linux/WSL2 可用
- **数据集转换**：下载服务不自动规范化数据。页面已有 JSON/JSONL 字段映射，MapFinBen 有专用导入/规范化工具；parquet 等格式需先显式转换，见 [数据映射](data-mapping.md)
- **断点续传**：取消后已下载部分留在 hub 缓存里，再次提交同一仓库会自动
  续传，但没有"任务级断点"（服务重启后任务历史不保留）。评测任务**有**
  断点续评，两者不是一回事
- **前端测试**：未引入 Vitest，只有 `vue-tsc` 类型检查兜底

ModelScope 令牌可用 `OPE_DOWNLOADER_MODELSCOPE_TOKEN` 或下载设置页面配置。
SDK 依赖已纳入 uv.lock；更新后用 `uv sync --frozen --all-packages` 同步并重启下载服务与 WebUI。

Windows 在 safetensors 支持 `pread` 时使用普通文件读取加载 HF 权重，避免本机 PyTorch 2.6 与 safetensors 0.8 内存映射切片路径的访问异常；Linux 保留原读取方式。已通过本机 `D:\models\Qwen3-4B` 实际部署验证，模型原文件保持只读。
