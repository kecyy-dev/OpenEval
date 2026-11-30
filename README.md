# OpenEval

OpenEval 是一个任务驱动的 LLM 评测框架，支持多模型配置、批量评测、指标计算和可追溯报告。
本地生成服务同时只加载一个模型。

OpenEval 源于 MapFinBen 多语言金融评测实践，将数据准备、模型推理、指标计算和报告汇总抽象为可复用的评测流程。MapFinBen 也是一个可选的使用示例，展示如何导入数据并评测五类金融任务。参阅 [数据导入](docs/mapfin-stage12.md#数据导入) 和 [运行评测](docs/mapfin-equivalent-evaluation.md#运行方式与等效边界)。

## 安装与启动

首发支持 Windows x64 和 Linux x64，使用 Python 3.12。构建 WebUI 需要 Node.js 22 和 npm。

```powershell
uv sync --frozen --all-packages
uv run --frozen --all-packages openeval                 # 启动全部子系统
uv run --frozen --all-packages openeval --webui         # 或按需启动单个
uv run --frozen --all-packages openeval --llm --eval
```

或用根目录的启动脚本（自动定位仓库根目录，额外检查前端并按需构建）：

```bash
./start.sh                      # Linux x64
start.bat                       # Windows x64（可双击）
```

Linux 首次在交互终端运行 `./start.sh` 时，会依次提示 WebUI（20080）、模型服务
（20001）、评测服务（20002）和下载服务（20003）的端口，回车保留默认值。
配置保存在本机 `data/ports.json`，后续启动、内部服务调用和 CLI 自动沿用。
修改后重启全部服务生效；可编辑该 JSON 文件，或用 `./start.sh --ports`
重新交互配置。端口必须在 1～65535 之间且各服务不能重复。
非交互启动不询问、不创建配置，使用已有配置或默认值；`--help` / `--version` 不触发向导。
Windows 也读取同一配置文件，但不显示首次向导。

也可通过进程环境变量 `OPE_PORT`（WebUI）、`OPE_LLM_PORT`、
`OPE_EVALUATOR_PORT`、`OPE_DOWNLOADER_PORT` 覆盖保存的端口；守护进程与 CLI
需使用相同环境。显式设置的服务 endpoint 仍优先于自动生成的本地地址。
已有任务及外部模型来源保存的地址不会自动修改，端口调整后应检查这些配置。

`--ports` 由 `start.sh` 处理，不传给守护进程；其他服务选择参数传给 `uv run --frozen --all-packages openeval`，可组合：`./start.sh --webui --llm`。

⚠️ 必须带 `--all-packages`：裸 `uv sync` 会卸载 workspace 成员（含 torch）。

启动入口先同步全部 workspace 成员；守护进程通过 `uv run --frozen --no-sync --package` 复用环境启动子服务。
启动脚本会检查前端源码，必要时自动构建，因此首次启动 WebUI 还需 Node.js 和 npm。

WebUI 默认可直接访问。可在侧栏 **设置 → 登录保护** 中开启登录要求，首次初始化随机生成用户名和密码，并可在该页修改。初始密码仅显示一次；开启保护后页面和管理接口均需登录，模型 API 仍使用独立 API Key。详见 [WebUI 登录保护](docs/webui.md#可选登录保护)。
Ctrl+C 优雅关闭全部服务。

## 常用命令

```bash
uv run --frozen --all-packages openeval-cli status      # 各子系统健康状态
uv run --frozen --all-packages openeval-cli models      # 列出模型，* 表示已加载
uv run --frozen --all-packages openeval-cli logs -s llm -l ERROR
uv run --frozen --all-packages openeval-cli chat "你好"  # 快速验证推理链路
uv run --frozen --all-packages openeval-cli download <repo-id>   # 预下载模型（推荐用 WebUI 下载页，有进度与取消）
uv run --frozen --all-packages pytest                   # 运行测试
uv run --frozen --all-packages ruff check .
```

完整说明见 [docs/README.md](docs/README.md)。

## 目录结构

```
daemon/      守护进程 → openeval
apps/        cli / webui / evaluator / llm_server / downloader
libs/common  公共工具（服务注册表、日志）
models/      模型权重（不入库，需自行下载）
data/        数据集与 SQLite（不入库）
scripts/     开发脚本（下载资源、冒烟检查、构建前端、清日志）
tests/       pytest 套件
docs/        设计文档
logs/        轮转日志
```

## 对外 OpenAI API

在「本地模型服务 → 对外 OpenAI API」中创建 API Key，再启用独立监听端口
（默认 `20004`，可修改）。支持模型列表和非流式 Chat Completions；可按 Key 设置
每分钟/每日请求数、每日输出 Token、单次输出及并发上限，并查看当日用量。
默认关闭，重启保留配置与用量。详见 [对外 API 说明](docs/services.md#对外-openai-api)。

## 准备资源

推理期**不自动下载**任何模型或数据集，需先显式下载。两种方式：

**推荐：WebUI「资源下载」页**（`http://127.0.0.1:20080/downloads`）

默认搜索 Hugging Face 官方与 ModelScope 魔搭社区的模型/数据集；hf-mirror.com 可在下载设置中启用，官方不可用时回退，核验一致的同名资源合并显示来源。
可浏览并勾选文件，选择通过核验的来源后下载，带阶段与字节进度、
可随时取消、可改下载目录（保存后写入 `data/downloader.json`，下次启动沿用），
私有仓库可在下载设置中填写各平台独立令牌。
聚合条件与限制见 [三来源下载](docs/modelscope.md)。

**命令行**（脚本化 / 首次拉取，无进度条）：

```bash
uv run --frozen --all-packages python scripts/hf_download.py Qwen/Qwen3-4B
uv run --frozen --all-packages python scripts/hf_download.py Qwen/Qwen3-4B --mirror   # hf-mirror.com 加速
uv run --frozen --all-packages openeval-cli download Qwen/Qwen3-4B                    # 等价写法
```

权重落在 `models/`，数据集放`data/datasets/`（jsonl，每行一个 JSON）。
详见 [models/README.md](models/README.md) 与
[data/datasets/README.md](data/datasets/README.md)。

## 推理后端

后端由 `backend` 参数选择（`auto` / `lm_eval` / `hf` / `vllm`）：

- `lm_eval`：lm_eval 的 HFLM，默认路径
- `hf`：直接调 transformers，带 `torch.compile`
- `vllm`：仅 Linux 可用

原生 Windows 不支持 vLLM，服务端会自动从 `supported_backends` 中剔除该
选项，显式请求会返回提示。Windows 上请选择 `hf` 或保持 `auto`。

模型目录默认是仓库内 `models/`，也可在「模型服务」页改成任意本地目录
（如 `D:\models`）；保存后写入 `data/llm_server.json`，下次启动自动沿用。
目录下的**直接子目录**只要含 `.safetensors`（递归 3 层）就算一个模型。

> 下载服务的模型目录与模型服务的模型目录是**两套独立配置**。在下载页换了
> 目录后，需要去「模型服务」页重新扫描一次才能看到新权重。

## Linux 使用 vLLM

vLLM 只作为 Linux/WSL2 可选依赖安装：

```bash
uv sync --frozen --all-packages
uv pip install -r requirements-vllm.txt
```

需要 vLLM 性能时，请使用 WSL2 + Linux、Linux 服务器或 Linux 容器。
Windows 端可通过 OpenAI 兼容 API 访问远程 vLLM 服务。

## 常见问题

### `uv sync` 仍然尝试安装 vLLM

先确认使用当前工作区配置，并在项目根目录重新同步全部成员：

```powershell
uv sync --frozen --all-packages
```

### WebUI 中看不到 vLLM

这是预期行为。服务根据运行平台和实际导入结果返回 `vllm_available` 与
`supported_backends`，Windows 原生环境只显示 hf、lm_eval 等可用后端。

### API 返回“vLLM 不支持原生 Windows”

将请求中的 `backend` 改为 `hf`；必须使用 vLLM 时请把推理服务迁移到
WSL2 或 Linux，再从 Windows 访问其 OpenAI 兼容接口。
