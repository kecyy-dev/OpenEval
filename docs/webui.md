# WebUI

使用流程与恢复规则见 [任务式 WebUI](task-workflow.md)，外挂扩展见 [评测插件](evaluation-plugins.md)。

## 目录结构

```
apps/webui/
├── pyproject.toml
├── src/webui/
│   ├── main.py             # uvicorn 入口
│   ├── config.py           # 配置 (OPE_ 前缀)
│   ├── server.py           # FastAPI 应用工厂 + SPA 托管
│   ├── routers/            # API 路由
│   │   ├── jobs.py / evaluation_plans.py / model_sources.py
│   │   ├── tasks.py
│   │   ├── evaluators.py
│   │   ├── models.py
│   │   ├── downloads.py
│   │   └── reports.py
│   └── services/           # 业务逻辑层
│       ├── job_service.py / evaluation_plan_service.py / model_source_service.py
│       ├── task_service.py        # evaluator 代理：任务/结果/事件/清单
│       ├── evaluator_service.py
│       ├── model_service.py
│       ├── download_service.py  # 下载服务代理
│       └── report_service.py      # evaluator 代理：报告
└── frontend/               # Vue 3 + Vite + TypeScript
    ├── package.json
    ├── vite.config.ts      # 开发期代理 /api → 127.0.0.1:20080
    └── src/
        ├── App.vue
        ├── main.ts
        ├── router/index.ts   # 页面路由，静态 import
        ├── utils/task.ts     # 任务状态映射与格式化（单一来源）
        ├── api/index.ts      # Axios 封装 + 全部类型定义
        ├── components/       # 弹窗、评测表单、对外 API 设置等共享组件
        └── views/            # 下载、数据、模型、评测、任务与报告页面
```

前端无状态管理库、无 UI 组件库、无测试框架；`vue-tsc` 在 `npm run build`
时做类型检查。启动脚本会在前端源码变化或产物缺失时按需构建；直接启动 WebUI Python 入口前需自行构建，
否则仍会服务已有 `dist/`。默认页面端口为 20080，可通过统一端口配置修改。

## 配置 (OPE_*)

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `OPE_HOST` | `127.0.0.1` | |
| `OPE_PORT` | `20080` | |
| `OPE_EVALUATOR_ENDPOINT` | `http://127.0.0.1:20002` | |
| `OPE_LLM_SERVER_ENDPOINT` | `http://127.0.0.1:20001` | |
| `OPE_DOWNLOADER_ENDPOINT` | `http://127.0.0.1:20003` | 下载服务未启动时下载页降级提示 |
| `OPE_SQLITE_PATH` | `data/eval.db` | 保留字段；WebUI 不直连 evaluator SQLite |
| `OPE_TASK_CENTER_PATH` | `data/task-center.db` | WebUI 独立的任务中心数据库 |
| `OPE_FRONTEND_DIST` | `""` | 前端产物目录，留空则用 `frontend/dist` |

端口和默认代理地址统一来自服务注册表；显式 OPE_* endpoint 仍可覆盖。
仅修改某个 `.env` 监听端口不会同步其他进程的注册表，端口部署请优先使用 `ports.json` 或进程环境变量。

## API 路由概览

以下按功能分组，完整参数与实际路由以运行中的 `/api/docs` 为准。端口修改后访问对应地址。

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 |
| GET | `/api/docs`、`/api/redoc` | OpenAPI 文档 |
| GET / POST | `/api/jobs` | 统一任务列表与后台提交（202），支持类型、状态、分页和前置任务 |
| GET | `/api/jobs/{id}` | 统一任务详情、进度、事件、错误和产物 |
| POST | `/api/jobs/{id}/cancel`、`/retry` | 取消、重试或检查点续评 |
| GET | `/api/jobs/library`、`/instances` | 本地模型库、可选服务实例 |
| GET | `/api/downloads/search?query=&kind=` | 默认查询官方与 ModelScope 并核验聚合；镜像可选回退 |
| GET | `/api/evaluation-plans/catalog` | 指标、任务类、评测任务与综合评测目录 |
| POST | `/api/evaluation-plans/{category}` | 保存 metrics/classes/definitions/suites 配置 |
| POST | `/api/evaluation-plans/metric-test` | 测试 Python 指标 |
| POST | `/api/evaluation-plans/batches/preview`、`/batches` | 预检组合与原子提交批次 |
| GET | `/api/evaluation-plans/batches`、`/batches/{id}` | 批次和综合结果 |
| GET/POST | `/api/model-sources` | 来源列表与测试后确认登记 |
| POST | `/api/model-sources/test`、`/{id}/test-model` | 测试来源模型列表、模型生成或嵌入 |
| GET/POST | `/api/model-sources/{id}/models` | 发现与配置来源模型 |
| GET/POST | `/api/model-sources/{id}/v1/...` | 服务端注入 Key 的模型/生成/嵌入代理 |
| GET/POST | `/api/models/public-api` | 独立对外 API 状态和监听开关 |
| POST | `/api/models/public-api/keys`、`/keys/{id}` | 创建 Key、启停与限制修改 |
| GET/POST | `/api/evaluators/datasets/...` | 上传、原文件下载、分页预览与字段检查 |
| GET/POST | `/api/evaluators/data-mapping/...` | 源文件分析、字段规则预览与数据记录 |
| GET | `/api/evaluators/task-types` | 内置与插件任务类型 |
| GET | `/api/tasks?status=&limit=&offset=` | 任务列表，含各状态计数 |
| POST | `/api/tasks` | 创建任务（冻结 prompt 模板、生成参数、指标、聚合方式） |
| GET | `/api/tasks/{task_id}` | 任务详情，含报告与样本计数 |
| POST | `/api/tasks/{task_id}/run` | 执行 / 断点续评（幂等） |
| POST | `/api/tasks/{task_id}/cancel` | 取消任务 |
| POST | `/api/tasks/{task_id}/report` | 按当前结果重算报告 |
| GET | `/api/tasks/{task_id}/results?limit=&offset=` | 样本结果（含逐指标分数） |
| GET | `/api/tasks/{task_id}/events` | 事件时间线 |
| DELETE | `/api/tasks/{task_id}` | 删除任务（运行中返回 409） |
| GET | `/api/reports`、`/api/reports/{task_id}` | 报告列表与详情 |
| GET | `/api/evaluators/status`、`/info` | 评测服务代理 |
| GET | `/api/evaluators/datasets`、`/metrics`、`/prompt-templates` | 建任务表单的清单数据 |
| GET | `/api/evaluators/logs?tail=&level=` | 评测日志 |
| GET | `/api/models` | 模型列表 |
| POST | `/api/models/scan` | 预览扫描指定目录（不落盘） |
| GET | `/api/models/scan-dir` | 当前模型目录（代理模型服务，进程内不缓存） |
| POST | `/api/models/scan-dir` | 切换模型目录并持久化，下次启动自动沿用 |
| POST | `/api/models/check` | 校验远端 OpenAI 兼容端点 |
| GET | `/api/models/model-state` | 加载 / 卸载运行态与阶段化进度 |
| POST | `/api/models/reload` | 启动后台加载（202），进度经 `/model-state` 轮询 |
| POST | `/api/models/unload` | 卸载模型；加载进行中则改为停止加载 |
| POST | `/api/models/config` | 更新生成参数 |
| GET | `/api/models/browse?path=` | 目录浏览（本地文件系统，唯一留在 WebUI 的 FS 逻辑） |
| GET | `/api/models/ready`、`/status`、`/health`、`/info` | 模型服务代理 |
| GET | `/api/models/config`、`/config/schema` | 参数与表单 schema |
| POST | `/api/models/chat/submit` | 提交对话，返回 `task_id` |
| GET | `/api/models/chat/result/{task_id}` | 轮询对话结果 |
| GET | `/api/models/logs?tail=&level=` | 日志纯文本 |
| GET | `/api/models/logs/raw?tail=&level=` | 日志结构化 |
| GET | `/api/downloads/health`、`/info` | 下载服务代理 |
| GET | `/api/downloads/config`、`/dirs` | 下载目录、下载源与令牌配置 |
| POST | `/api/downloads/config` | 更新并持久化下载设置 |
| GET | `/api/downloads/local?kind=` | 已下载到本地的资源 |
| POST | `/api/downloads/inspect` | 查询远端仓库清单与体积 |
| POST | `/api/downloads` | 启动下载（202），进度经 `/tasks` 轮询 |
| GET | `/api/downloads/tasks`、`/tasks/{id}` | 下载任务与进度 |
| POST | `/api/downloads/tasks/{id}/cancel` | 取消下载 |
| POST | `/api/downloads/tasks/{id}/remove` | 从历史移除已结束任务 |
| POST | `/api/downloads/tasks/clear` | 清理已结束任务 |
| GET | `/api/downloads/logs?tail=&level=` | 下载服务日志 |

`/api/downloads/tasks/{id}/remove` 用 POST 而非 DELETE：CORS 白名单最初只限定
`GET/POST/OPTIONS`。现因 `DELETE /api/tasks/{id}` 的需要已放开 DELETE
（见 `test_static.py::TestCorsPolicy`），但下载清理类动作仍沿用 POST ——
语义上它更接近 `/tasks/clear` 而非资源删除。

`/logs/raw` 的响应形如：

```json
{ "lines": ["..."], "total": 40, "scanned": 200, "truncated": true, "file": "..." }
```

`scanned` 是实际读取的行数（`tail × 4`），`truncated` 表示窗口内命中的行数
超过返回行数，前端据此提示"仅显示末尾 N 行"。

所有 `/api/models/logs*` 的 `tail` 限制为 `1 ≤ tail ≤ 10000`，越界返回 422。

`/api/models/scan-dir` 与 `/api/models/scan` 的响应形如：

```json
{
  "directory": "D:\\models",
  "default": "D:\\items\\OpenEval\\models",
  "is_default": false,
  "pinned": false,
  "persisted": "D:\\models",
  "count": 1,
  "models": [
    {
      "name": "Qwen3-4B",
      "path": "D:\\models\\Qwen3-4B",
      "valid": true,
      "model_type": "qwen3",
      "architectures": ["Qwen3ForCausalLM"],
      "has_tokenizer": true,
      "formats": ["HuggingFace", "Safetensors"]
    }
  ]
}
```

模型服务不可达时降级为 `{"directory": <项目默认目录>, "unreachable": true,
"error": ...}`，前端据此提示但仍允许手动输入路径。

## 与其他服务的错误约定

部分旧代理以 HTTP 200 + `{"error":"..."}` 表示上游不可用；新的任务、批次、来源登记
和对外 API 管理也会使用 HTTP 4xx/5xx，例如参数错误 400、冲突 409、服务不可达 503。
前端必须同时处理 HTTP 异常与响应内的 error，不能只判断状态码或假设所有失败都是 200。
来源凭据、Authorization 请求头和上游验证输入不得原样回显到错误提示。

## 前端说明

- 视图组件在 `src/views/`，可复用片段放 `src/components/`
- 所有接口与类型集中在 `src/api/index.ts`
- 页面不引入状态管理库，跨视图共享靠 localStorage 与后端状态
- 对话会话存于 localStorage，后台请求同时记录到统一任务中心。
- 本地模型服务页面展示运行态、卸载、日志与对外 API 配置；本地文件和部署在模型库，外部来源在独立“外部模型接入”页面。
- 下载页可搜索、查看仓库大小和提交任务，执行进度统一在任务中心。
- 评测页从模型服务列表选择实例，插件任务与指标自动加入清单。
- 下载源、目录可在页面保存；HF 令牌由下载服务配置管理，不在新页面输入。
- 模型加载中的取消仍遵循下游服务规则：权重读取可能需等待返回后才能释放资源。

## 常见加载失败

| 现象 | 原因 | 处理 |
|------|------|------|
| `连接 HuggingFace 失败` | 本机无法直连 huggingface.co | 在「下载位置与来源」里把下载源改成 `hf-mirror.com` |
| `下载源需以 http:// 或 https:// 开头` | 自定义地址漏了协议前缀 | 补上 `https://` |
| `选择自定义下载源时必须填写地址` | 选了自定义但地址为空 | 填地址，或改选官方/镜像 |
| `HF_ENDPOINT ... 下载源由环境变量锁定` | 环境变量接管了下载源 | 取消该环境变量，或直接改它 |
| `无权访问仓库 … 请填写 HuggingFace token` | 私有或 gated 仓库 | 在下载服务配置中设置 OPE_DOWNLOADER_TOKEN |
| `仓库体积 … 超过上限` | `max_repo_gb` 闸门拦住了（防手滑填错 ID） | 确认 ID 无误后调大 `OPE_DOWNLOADER_MAX_REPO_GB`，或设为 0 关闭 |
| `无法连接下载服务` | 下载服务未启动 | `uv run --frozen --all-packages openeval --dl` 启动（默认已随全部服务启动） |
| 下载完成但模型页看不到 | 两个服务的模型目录相互独立 | 进入模型库检查文件完整性，必要时设置本地模型目录 |
| `Windows 提交额度不足（os error 1455）` | **不是显存不足**。safetensors 内存映射读权重的瞬时提交量约为模型大小的两倍，系统余量不够 | 关闭占内存的应用，或调大页面文件（系统属性 → 高级 → 性能设置 → 高级 → 虚拟内存） |
| `模型路径不存在或不是目录` | `settings.model_path` 指向的目录已失效 | 在模型库更新本地模型目录后重新部署 |
| `模型目录中未发现可用权重` | 目录下没有含 `*.safetensors` 的**直接子目录** | 确认权重已下载完整，且在模型目录的一层子目录内 |
| `vLLM 不支持原生 Windows` | 平台限制 | 改用 `hf` 后端 |

## 开发命令

```bash
uv sync --frozen --all-packages                                  # 安装全部 workspace 成员
uv run --package webui python -m webui.main            # 启动后端 (20080)
uv run --frozen --all-packages openeval --webui                                 # 或交给守护进程托管
cd apps/webui/frontend
npm install && npm run dev                              # 前端 dev server (25173)
npm run build                                           # 构建（含 vue-tsc 类型检查）
uv run --frozen --all-packages python scripts/build_frontend.py                 # 等价构建脚本
```

## 安全约束

「本地模型服务」包含“对外 OpenAI API”面板：设置独立监听端口和范围，创建仅显示一次
的 API Key，设置流式响应开关，按 Key 配置 Mtokens 额度（输入＋输出合计）、重置周期及并发上限，支持不限额度，
停用/启用密钥，以及刷新周期用量。配置即时生效并持久化，不创建后台推理任务。
API Key 明文只保存在创建后的弹窗内存中，关闭弹窗或离开页面即清除，不写 localStorage。
API 的协议范围、配额结算及重启行为见 [模型服务](services.md#对外-openai-api)。

- CORS 白名单使用当前 WebUI 端口和开发端口 25173 的 localhost 来源，且 `allow_credentials=False`
- SPA 回退会 `resolve()` 后校验 `is_relative_to(dist)`，`%2e%2e` 无法读到
  dist 之外的任何文件
- WebUI 作为本地工具，未做鉴权；不要暴露到公网

资源卡片的三源标记、文件选择、核验规则和各平台独立访问令牌见 [三来源下载](modelscope.md)。

本地模型库的“浏览目录”可查看 OpenEval 所在设备上的目录，支持上一级、根目录和手动输入路径。选择目录只填写路径，点击“应用目录并扫描”后才保存生效。

侧栏“任务中心”上方显示服务状态：全部运行时为绿灯；任意服务未运行或健康检查失败时为黄灯。点击入口在旁边展开面板，显示 WebUI、模型服务、评测服务及下载服务的名称、实际连接端口与运行情况，每 5 秒更新一次。

未运行的本机服务可以点击“运行”，使用当前 Python 环境启动固定服务入口；启动期间禁止重复提交。模型尚未加载仍算模型服务运行中。远程服务和已被占用但健康检查失败的端口不提供本机启动按钮，面板显示原因。启动输出记录在 `logs/service-launch-<服务标识>.log`，不会安装或修改依赖。

接口：`GET /api/services` 查询状态，`POST /api/services/{key}/start`（JSON `{}`）启动本机 `llm`、`evaluator` 或 `downloader`；WebUI 通过当前请求确认运行状态，不支持通过自身页面重启。

所有弹窗统一不显示右上角关闭按钮；可使用原有取消/完成操作、Esc 或点击背景退出（忙碌期间禁止关闭）。部署任务被接受后关闭部署弹窗并前往模型服务页，提交失败时保留弹窗显示原因。对外 API 使用切换开关，监听范围和端口逐行显示，修改后点击“保存并应用”生效。

对话调试的外部模型显示“已配置”，表示已登记模型；该状态不代表实时可用性，以实际请求结果为准。评测指标列表保留可编辑指标，移除语料级/逐样本的说明标签；任务类列表只显示指标数量并与操作按钮对齐，不显示“默认”标记。

本地服务日志弹窗打开即滚动到底部，每秒自动读取最近 100 行；“到底部”按钮恢复跟随，向上查看旧日志时保留当前位置，关闭弹窗停止刷新。数据集文件列表不显示按清单匹配推断的“通用数据文件/可用于评测”状态列。外部模型来源右侧的“已配置模型（数量）”按钮以弹窗展示模型及对话/评测入口。

API Key 配置仅保留额度和并发限制，不显示或执行请求次数、频率与单次输出 Token 限制。额度最小精度为 0.000001 Mtokens（1 Token），用量及预扣均以 Mtokens 展示。

## 可选登录保护

远程访问保留网页浏览目录，隐藏并禁止触发服务器系统文件管理器；旧文中“打开本地目录”仅对直接本机访问提供。

侧栏 **设置 → 登录保护**（`/settings/security`）管理 WebUI 的登录开关、用户名和密码。默认关闭，仍可直接访问；开启后页面与管理 API 均要求有效会话。模型 API 服务独立使用 API Key，不受 WebUI 登录开关影响。

- 首次初始化生成随机用户名和随机密码，用户名、密码都没有固定默认值。初始密码仅保留在进程内存，首次打开配置页显示一次；不写入浏览器存储或数据库明文。刷新、隐藏或重启后无法再次查看，但保护尚未开启时可以直接设置新的用户名和密码。
- 新密码至少 12 个字符；留空保留原密码。用户名为 3–64 个英文字母、数字、下划线、点、@ 或短横线。
- 开启保护时需要提供当前密码，或同时设置一个新密码。已经开启保护后，修改账号、密码或关闭保护，都需要登录并确认当前密码。
- 保存设置会撤销所有旧会话，保护开启时为当前浏览器签发新会话。开启后页面上方提供“退出登录”；会话有效期 12 小时，重启 WebUI 后有效会话仍可使用。
- 登录失败每个客户端地址在 5 分钟窗口最多 5 次，随后返回 429；成功登录会清除该地址的失败记录。错误用户名和错误密码使用相同提示。
- 密码使用随机盐与 scrypt 摘要存储；会话使用随机 Cookie，数据库只存其 SHA-256 摘要。Cookie 为 HttpOnly、SameSite=Strict；HTTPS 请求同时设置 Secure。远程访问应由 HTTPS 反向代理提供加密，并正确设置可信代理，不能把 HTTP 密码传输视为已加密。
- 登录关闭时也拒绝浏览器陌生来源的写请求；同源访问和 Vite 本机 25173 开发代理可正常使用。登录保护不为其他内部服务增加身份认证，也不等于完成整个安全审查报告中的全部修复。

认证数据默认位于任务中心数据库同目录的 `webui-auth.sqlite`（通常为 `data/webui-auth.sqlite`），可用 `OPE_AUTH_DB` 指定独立文件。账号、开关、失败记录和会话持久化在该文件中，不写入评测数据库。POSIX 系统新建文件权限为 0600；Windows 文件访问还依赖所在目录的 ACL。运行认证库属于敏感文件，不得分享或入库。

忘记密码时，需要由能管理服务器文件的使用者进行本机恢复：**先停止 WebUI**，将该认证数据库备份到受保护的位置，再移走认证数据库及可能存在的同名 `-wal`、`-shm`、`-journal` 附属文件，随后重启 WebUI。系统将生成新账号，并恢复为默认的关闭登录保护状态；应立即在可信网络中配置新密码并重新开启保护。此操作只针对认证库，不移动或删除 `task-center.db`、评测库或数据集。运行中的进程不会通过删除认证库自动完成安全重置。

认证接口：`GET /api/auth/status`；`POST /api/auth/initial-credentials`、`/login`、`/logout`、`/settings`。保护开启后，未登录仅可访问状态、登录、健康检查和登录页所需静态资源；API 文档与其他管理 API 也受保护。登录页支持返回原目标页面，未登录管理 API 返回 401。

验证记录（2026-11-03）：WebUI 回归 **282 passed**；前端类型检查和生产构建通过。独立 20081 测试实例使用临时数据库，通过浏览器验证随机账号显示、开启保护、退出、错误密码、登录、修改账号、刷新持久化、关闭保护，以及 390px 移动布局。真实运行实例的登录开关和账号未被测试改动。部署已有实例时需重启 WebUI 后使用新接口。
