# 命令行工具

两个入口分属不同包，职责不重叠：

| 命令 | 所属包 | 作用 |
|------|--------|------|
| `openeval` | `daemon` | 启动守护进程，拉起并监控全部子系统 |
| `openeval-cli` | `apps/cli` | 查询状态、看日志、列模型、快速对话 |

另有根目录启动脚本，只是上述命令的薄封装（自动切到仓库根目录并检查 uv）：

| 脚本 | 平台 | 用法 |
|------|------|------|
| `start.sh` | Linux x64 | `./start.sh`、`./start.sh --webui` |
| `start.bat` | Windows x64 | `start.bat`、`start.bat --webui`（可双击） |

启动脚本先检查前端并在需要时构建。`start.sh` 还负责首次端口向导，
`--ports` 是脚本参数，会在启动守护进程前移除；其余参数透传给 `uv run --frozen --all-packages openeval`。`start.sh` 以 `exec` 调用，保证 Ctrl+C
信号直达守护进程；`start.bat` 在失败时暂停窗口以便查看报错。

Windows 脚本读取原代码页时使用临时文件，不使用会额外启动 cmd 的
`for /f ('命令')`，避免重复触发用户的 AutoRun 初始化；临时文件立即清理。
脚本入口另有递归保护，重复进入时返回明确错误，不继续累积 `setlocal`。
遇到此保护提示可检查 cmd 的 AutoRun 和启动器调用链；无需关闭 Conda 或修改全局配置。
整个 `start.bat` 保持纯 ASCII / CRLF，避免 cmd 在切换代码页时将中文注释截断成命令。
Python 使用 UTF-8 输出；无参数启动结束和失败时保留窗口，便于双击用户查看退出原因。

## openeval — 守护进程

```bash
uv run --frozen --all-packages openeval                 # 启动全部子系统
uv run --frozen --all-packages openeval --webui         # 仅 WebUI (20080)
uv run --frozen --all-packages openeval --llm           # 仅模型服务 (20001)
uv run --frozen --all-packages openeval --eval          # 仅评测服务 (20002)
uv run --frozen --all-packages openeval --dl           # 仅下载服务 (20003)
uv run --frozen --all-packages openeval --webui --llm   # 可组合
uv run --frozen --all-packages openeval --help

./start.sh                      # 等价于 uv run --frozen --all-packages openeval
./start.sh --llm --eval         # 可组合
./start.sh --ports              # 重新配置内部服务端口后启动全部服务
```

Ctrl+C 优雅关闭：Windows 下 `taskkill /T /F` 结束进程树，其他平台先
`terminate` 再 `kill`。

守护进程行为：

- 依次启动所选服务，每 5 秒探测一次存活（`CHECK_INTERVAL`）
- 子进程退出后自动重启，**重启前冷却 3 秒**（首次启动不等待）
- 限速：60 秒窗口内最多重启 5 次，超限则跳过并打印提示
- 启动后轮询 `/health`（webui 用 `/api/health`），30 秒内未就绪视为失败，
  交由下一轮监控重试

| 常量 | 默认值 | 说明 |
|------|--------|------|
| `CHECK_INTERVAL` | 5 | 存活检查间隔（秒） |
| `RESTART_COOLDOWN` | 3 | 重启前冷却（秒），首次启动跳过 |
| `MAX_RESTART_RATE` | 5 | 限速窗口内最大重启次数 |
| `RATE_WINDOW` | 60 | 限速窗口（秒） |
| `START_TIMEOUT` | 30 | 启动健康检查超时（秒） |

子进程以 `uv run --frozen --no-sync --package <pkg> python -m <mod>` 拉起，标准输出
与错误输出丢弃；需要看原始输出请直接单独启动对应服务。

## openeval-cli — 管理工具

```bash
uv run --frozen --all-packages openeval-cli status                     # 各子系统健康状态
uv run --frozen --all-packages openeval-cli models                     # 列出已发现的模型，* 表示已加载
uv run --frozen --all-packages openeval-cli models --json              # JSON 输出
uv run --frozen --all-packages openeval-cli logs -s llm -n 200         # 模型服务最近 200 行
uv run --frozen --all-packages openeval-cli logs -s evaluator -l ERROR # 只看 ERROR
uv run --frozen --all-packages openeval-cli chat "你好"                 # 向已加载模型发一条消息
uv run --frozen --all-packages openeval-cli chat "写首诗" -n 512 -t 0.8 --no-thinking
uv run --frozen --all-packages openeval-cli download Qwen/Qwen3-4B      # 下载模型到 models/
```

`logs` 的 `-s` 取值：`webui` / `llm` / `evaluator` / `downloader`。`llm` 与 `evaluator`
直接读 `logs/` 下的轮转日志文件（与各服务 `/logs` 端点同一份实现），因此
服务未启动时也能查看历史日志；`webui` 没有独立日志文件，转而请求
`/api/models/logs`。

`-l/--level` 不区分大小写，可选 `DEBUG` / `INFO` / `WARNING` / `ERROR` /
`CRITICAL`。过滤只在末尾 `tail × 4` 行窗口内进行，结果被截断时 stderr 会
打印提示。

`chat` 依赖模型服务已加载模型，未加载时返回退出码 1 并提示。

**退出码**：`status` 在三个服务全部不可用时返回 1，其余子命令失败同样返回 1；
`chat` 的模型信息与答案分别输出到 stdout，统计信息到 stderr。

## download — 预下载资源

推理期不自动下载任何资源；下载永远是用户显式触发的一次动作。CLI 这条路径
适合脚本化与首次拉取，**不带进度条**；需要进度、取消和可视化目录管理请用
WebUI 的「资源下载」页（下载服务 20003）。

```bash
# 不指定目录 → 落到项目约定目录 models/<模型名>/
uv run --frozen --all-packages openeval-cli download Qwen/Qwen3-4B

# 指定目录 → 该目录即为最终落点，不再自动追加模型名
uv run --frozen --all-packages openeval-cli download Qwen/Qwen3-4B --dest D:/models-out
uv run --frozen --all-packages openeval-cli download Qwen/Qwen3-4B --dest ../shared-weights

uv run --frozen --all-packages openeval-cli download Qwen/Qwen3-4B --mirror          # 走 hf-mirror.com
uv run --frozen --all-packages openeval-cli download Qwen/Qwen3-4B --mirror https://hub.internal  # 任意地址
uv run --frozen --all-packages openeval-cli download meta-llama/Llama-3-8B --token $HF_TOKEN
uv run --frozen --all-packages openeval-cli download <repo> --file data.jsonl --dest data/datasets
```

`--mirror` 不带值时用 `https://hf-mirror.com`，带值时用该地址（等价于设置页的
「自定义下载源」）。`HF_ENDPOINT` 已设时以其为准，`--mirror` 被忽略。

等价的独立脚本（参数更多）：

```bash
uv run --frozen --all-packages python scripts/hf_download.py Qwen/Qwen3-4B --mirror
uv run --frozen --all-packages python scripts/hf_download.py Qwen/Qwen3-4B --dest D:/models-out
uv run --frozen --all-packages python scripts/hf_download.py Qwen/Qwen3-4B --stall-timeout 300
uv run --frozen --all-packages python scripts/hf_download.py Qwen/Qwen3-4B --enable-transfer   # 需装 hf_transfer
```

### 两条下载路径的差异

|  | CLI / 脚本 | WebUI 下载页 |
|--|------------|--------------|
| `--dest` / 目录语义 | **最终目录**，不再追加模型名 | **根目录**，自动追加 `<仓库名末段>` |
| 下载源 | `--mirror`（默认镜像或 URL），每次传参 | 普通下载/勾选下载前验证官方源与镜像，确认选择并冻结到任务 |
| 进度 | 无 | 阶段 + 字节百分比 + 已用时长 |
| 取消 | Ctrl+C（整进程退出） | 逐任务取消，已下载部分保留并续传 |
| 下载位置持久化 | 每次传参 | 写入 `data/downloader.json`，下次沿用 |
| 体积上限 | 无 | `max_repo_gb` |
| 单文件模式 | `--file` 支持 | 展开文件清单，勾选后下载所选文件 |
| 私有 / gated 仓库 | `--token` | 页面上的令牌输入框 |

下载源的解析逻辑两处共用（`downloader.config.resolve_source` 与
`downloader.hub.validate_endpoint`），不会漂移。

### 落盘位置

| 命令 | 落点 |
|------|------|
| `download Qwen/Qwen3-4B` | `<repo>/models/Qwen3-4B/` |
| `download Qwen/Qwen3-4B --dest out` | `<cwd>/out/` |
| `download Qwen/Qwen3-4B --dest D:/x` | `D:/x/` |
| `download Q --file a.jsonl --dest D:/y` | `D:/y/a.jsonl` |

`--dest` 接受相对路径（相对当前工作目录）与绝对路径；Windows 上的
`/tmp/x` 这类 POSIX 风格路径会解析到当前盘根目录，不会误落到别处。

### 选项

| 选项 | 说明 |
|------|------|
| `--dest` | 最终落盘目录。省略时用项目 `models/` |
| `--file` | 只下载单个文件（数据集场景） |
| `-m/--mirror` | 使用镜像源。可选带值（任意 http(s) 地址）；`HF_ENDPOINT` 已设时以其为准 |
| `--token` | 访问令牌，也可用 `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` |
| `--stall-timeout` | 无进度超时秒数，默认 180，`0` 为不限制 |
| `--enable-transfer` | 启用 `hf_transfer` 加速，需先 `pip install hf_transfer` |

下载完成后校验存在体积正常的权重文件（`.safetensors` / `.bin` 等，单文件
> 1 MiB），没有则退出码 2 —— 避免下到一半的目录被当成可用模型。

下载完成后，模型服务不会自动感知新权重：去 WebUI「本地模型库」页重新扫描
目录即可。两个服务的模型目录配置相互独立（CLI 用参数，服务用持久化设置）。

**退出码**：0 成功，1 失败，2 无权重文件，130 用户中断。

环境变量：`HF_ENDPOINT`、`HF_TOKEN`、`HF_CACHE_DIR`、`HF_HUB_ENABLE_HF_TRANSFER`。

## scripts/ 开发脚本

```bash
uv run --frozen --all-packages python scripts/smoke.py -v              # 跨服务冒烟检查 + ERROR 日志扫描
uv run --frozen --all-packages python scripts/build_frontend.py        # 构建前端（自动 npm install）
uv run --frozen --all-packages python scripts/reset_logs.py --dry-run   # 预览待删除的日志文件
uv run --frozen --all-packages python scripts/hf_download.py --help      # 预下载模型/数据集
```

## 本机服务端口

`start.sh` 首次交互启动时显示四个服务默认端口，允许逐项输入调整，
回车保留当前值。选择保存到 `data/ports.json`，后续不再询问。
`./start.sh --ports` 可重新配置（可与 `--webui` 等服务选择参数组合）。
非交互启动沿用文件或默认值，不阻塞等待输入；帮助与版本查询不触发配置。
配置文件以服务键 `webui` / `llm` / `evaluator` / `downloader` 映射整数端口，
未列出的服务使用默认值；非法值或重复端口会阻止启动。

端口由共享配置统一供给各服务、健康检查、WebUI 内部代理、评测默认推理地址与 CLI。
调整后重启全部相关进程。已有任务快照、手工配置的 endpoint、外部模型来源地址
不自动迁移。Vite 开发代理仍默认指向 20080，开发时如更改 WebUI 端口需同步调整代理。

临时覆盖可用进程环境变量：`OPE_PORT`、`OPE_LLM_PORT`、
`OPE_EVALUATOR_PORT`、`OPE_DOWNLOADER_PORT`。这些变量应同时传给守护进程与 CLI；
统一端口配置使用 JSON 或进程环境变量，避免仅在 `.env` 中单独改变服务监听端口。

`--ports` 仅用于 `start.sh`，不能直接传给 `openeval` 或 `start.bat`。
对外 OpenAI API 的独立端口默认 20004，在「本地模型服务」页面单独设置；
它不是守护进程的第五个子系统，不由此向导配置，见 [服务说明](services.md#对外-openai-api)。
