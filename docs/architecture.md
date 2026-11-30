# 架构

## 核心模块

| 模块 | 包名 | 命令 / 端口 | 职责 |
|------|------|------|------|
| **守护进程** | `daemon` | `openeval` | 统一管理所有子系统进程的生命周期：启动、监控、自动重启 |
| **CLI 管理工具** | `openeval-cli` | `openeval-cli` | `status` / `logs` / `models` / `chat`，运维与快速验证 |
| **WebUI** | `webui` | 20080 | 本地运行的可视化管理界面，同时作为 BFF 代理其他服务 |
| **模型服务** | `llm_server` | 20001 | 本机模型管理与推理；可另启带 Key 和配额的对外 API |
| **评测服务** | `evaluator` | 20002 | 调用模型生成文本，指标计算，SQLite 断点续评、可配置模型实例与代码指标插件 |
| **下载服务** | `downloader` | 20003 | 从 HuggingFace 拉取模型/数据集到本地目录，带进度与取消 |

工作区成员共 7 个：`daemon`、`openeval-cli`、`webui`、`llm_server`、
`evaluator`、`downloader`、`common`。只有 `daemon` 和 `openeval-cli`
提供命令入口，其余四个是 HTTP 服务。

表中为默认端口，四个内部端口统一从 `data/ports.json` 读取；环境变量可覆盖。
`start.sh` 首次交互启动时询问，`./start.sh --ports` 可重新配置。
模型服务还可动态启停独立的对外 OpenAI API（默认 20004，可在页面修改），
共用同一 EngineManager，不增加 workspace 包或守护进程子系统。
内部模型接口仅允许本机访问；远程客户端通过独立对外端口携带 Bearer Key 调用。

## 目录结构

```
openeval/
├── pyproject.toml           # 工作区总配置（uv workspace，7 个成员）
├── uv.lock                  # 全局依赖锁定
├── start.sh / start.bat     # 端口向导（sh）、前端检查与服务启动
├── daemon/                  # 守护进程（workspace 成员）
│   └── src/daemon/
│       ├── cli.py           # openeval 命令入口
│       └── main.py          # DaemonProcess 实现
├── apps/
│   ├── cli/                 # CLI 管理工具 → openeval-cli
│   │   └── src/openeval_cli/
│   ├── webui/               # WebUI 界面服务
│   │   ├── src/webui/
│   │   └── frontend/        # Vue 3 前端（自带 src/，属前端约定）
│   ├── evaluator/           # 评测服务
│   │   └── src/evaluator/
│   ├── downloader/          # 下载服务
│   │   └── src/downloader/
│   └── llm_server/          # 模型服务
│       └── src/llm_server/
├── libs/
│   ├── common/              # 公共工具库（服务注册表、日志工具、状态存储）
│   │   └── src/common/
├── scripts/                 # 开发辅助脚本（CLI 下载入口、冒烟检查、构建前端、清日志）
├── tests/                   # pytest 套件，按模块分目录
├── data/                    # 运行期数据（SQLite 等），不入库
├── logs/                    # 轮转日志，不入库
└── docs/                    # 设计文档
```

所有可安装包统一使用 `src/` 布局；仓库根目录不再放裸 `.py` 脚本。

## 依赖约束

- `apps/*` 之间**禁止互相 import**，只通过 HTTP 通信。
- 跨服务共享的工具函数放 `libs/common/`，由各包在 `pyproject.toml` 里以
  `{ workspace = true }` 声明依赖。
- 服务名、端口、健康检查路径集中在 `libs/common/src/common/registry.py`，
  守护进程与 CLI 共用同一份定义；日志格式、轮转参数、CORS 白名单同源。

## 数据流向

```
openeval (守护进程)
  ├──> WebUI (20080)
  ├──> LLM Server (20001)
  ├──> Downloader (20003)
  └──> Evaluator (20002)

openeval-cli ──HTTP 健康端点 + 直接读轮转日志──> 各服务

WebUI (前端)
  └──> WebUI 后端 (BFF, /api/*)
        ├──> 模型服务：发现、加载/卸载、参数、对话与对外 API 管理
        ├──> 下载服务：下载目录、任务、进度代理
        └──> 评测服务：任务/报告/数据集/指标/模板代理

下载服务 (20003) ──HTTP──> huggingface.co / hf-mirror.com
                        └──> 落盘到 model_dir / dataset_dir

远程客户端 ──Bearer Key──> 对外 API（默认 20004，按 Key 鉴权与限额）
                            └──> 模型服务同一 EngineManager

WebUI / CLI (下发任务)
  └──> 评测服务 (校验参数、读数据集、后台执行)
        ├──> 发送请求 ──> 模型服务 (并发推理，单任务串行)
        <─── 返回文本 ───┘
        └──> 指标计算、持久化至 SQLite (data/eval.db)
WebUI (经 HTTP 读取 evaluator ──> 展现可视化报告)
```

WebUI **不直连 evaluator SQLite**，只经 HTTP 访问 evaluator：直连会绕过状态机校验，
并与 evaluator 争写锁。
WebUI 另有独立 `task-center.db`，保存统一任务、外部模型来源、评测配置和批次；
模型服务另有 `public-api.sqlite`，保存对外 API 配置、密钥哈希与配额记录。WebUI 的任务库
不与 evaluator 共享连接。参见 [任务式 WebUI](task-workflow.md) 和 [评测插件](evaluation-plugins.md)。
