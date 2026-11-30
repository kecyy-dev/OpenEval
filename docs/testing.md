# 测试

## 命令

```bash
uv run --frozen --all-packages ruff check .                     # 代码检查
uv run --frozen --all-packages ruff check . --fix               # 自动修复可修复项
uv run --frozen --all-packages pytest                           # 全部测试
uv run --frozen --all-packages pytest -q --collect-only         # 只统计用例，不执行
uv run --frozen --all-packages pytest tests/test_webui/
uv run --frozen --all-packages pytest tests/test_llm_server/
uv run --frozen --all-packages pytest tests/test_cli/
uv run --frozen --all-packages pytest -v tests/test_webui/test_static.py
```

GitHub Actions 在 Windows x64 和 Linux x64 上使用 Python 3.12 与 Node.js 22。CI 从锁文件安装依赖，构建前端，检查 CLI 入口，并运行 `ruff check .` 与 `pytest`。ruff 配置
（`pyproject.toml`，line-length 100、select E/F/I/N/W/UP）目前只做检查，
不强制 `ruff format`。

⚠️ 依赖未装齐时先跑 `uv sync --frozen --all-packages`，裸 `uv sync` 会裁剪成员包。

## 覆盖情况

统计日期：2026-11-02，当前工作树共收集 **1629** 条测试；收集数量包含平台相关跳过项。

| 模块 | 测试目录 | 收集数 |
|------|----------|--------|
| WebUI | `tests/test_webui/` | 265 |
| LLM Server | `tests/test_llm_server/` | 172 |
| Downloader | `tests/test_downloader/` | 253 |
| Evaluator | `tests/test_evaluator/` | 767 |
| 公共库 | `tests/test_common/` | 47 |
| 脚本 | `tests/test_scripts/` | 93 |
| CLI | `tests/test_cli/` | 18 |
| 守护进程 | `tests/test_daemon/` | 14 |
| 总计 | | **1629** |

以 `uv run --frozen --all-packages pytest -q --collect-only` 的实际输出为准。
收集数量包含平台相关用例，具体执行通过数与跳过数以该次回归结果为准；测试数不表示代码覆盖率或真实模型验收完成。

覆盖重点包括：任务中心与批次恢复、外部来源与凭据代理、数据上传和映射、
分阶段生成/评分及续评核验、自定义指标、MapFinBen 固定回归、模型运行态和采样参数、
端口配置、对外 API 的鉴权/配额/监听开关/重启恢复，以及 ModelScope 下载、
三源聚合、缺失/冲突哈希、不落盘的小文件核验、取消与独立令牌。对外 API 专项有真实回环端口测试，
推理引擎仍使用替身，不下载权重或消耗外部 API。

脚本测试除纯函数外，还检查启动脚本契约、前端构建检查器及 Windows 启动行为。
下载网络调用使用 mock；需要真实进程与浏览器的小样本验收另见
[WebUI 小样本验收](webui-acceptance.md)。

如默认临时目录不可写，可使用项目 `temp/` 下**全新**的临时目录：

```bash
mkdir -p temp
uv run --frozen --all-packages pytest --basetemp=temp/pytest-new-run
```

PowerShell 可先执行 `New-Item -ItemType Directory -Force temp`。
pytest 会重建 `--basetemp` 目标，不得指向已有成果或运行数据库。

## 约定

- `pytest` + `FastAPI TestClient` + `unittest.mock`
- `asyncio_mode = "auto"`，异步测试直接写 `async def test_xxx()`，无需装饰器
- **禁止依赖本机状态**：不得硬编码 `D:\models` 之类路径，用 `tmp_path` 构造
  目录；需要真实磁盘结构时用 fixture 生成（参考 `test_discover.py`）
- 注意 `llm_server` 的 `settings.model_dir` 默认值是仓库内 `models/`，测试里要么
  覆盖它，要么给 `create_app()` 注入 mock engine
- 涉及持久化的用例必须同时隔离 `settings.state_file`（指向 `tmp_path`）与
  `llm_server.config._persisted_applied`（置 `True` 阻止回填），否则会读到或
  写进真实的 `data/llm_server.json`。参考 `test_discover.py::isolated_config`
- `EngineManager` 的异步加载用例需要一个"可控引擎"：`load_model` 阻塞在
  `threading.Event` 上，测试显式 `release()` 才放行；替身 `create_engine` 必须是
  **同步**函数（它在执行器线程里跑），且只把 `report` / `cancel` 透传给
  `load_model`。参考 `test_runtime.py`
- SQLite 相关用例必须用 `tmp_path` 独立库。`tests/test_evaluator/conftest.py` 的
  `app` fixture 用 **yield** 保持 `sqlite_path` 生效 —— lifespan 在
  `TestClient` 进入上下文时才执行，若提前还原会写到真实的 `data/eval.db`
- WebUI 测试：对 Service 层使用模块级 `AsyncMock` patch（`conftest.py`）
- WebUI 的模型目录用例：`ModelService` 只做代理，测代理行为而非本地扫描；
  用 `_Client` 假 `httpx.AsyncClient` 断言请求确实打到模型服务
- LLM Server 测试：patch `llm_server.server.init_model_registry`，
  直接给 `settings.model_dir` 赋临时目录
- `create_app()` 把 `EngineManager` 挂在 `app.state.engine_manager`，
  端点行为可用 `monkeypatch.setattr` 直接替换
- 对外 API 用例须隔离 `settings.public_api_db`；LLM 测试的 autouse fixture 已将其指向 `tmp_path`，避免恢复真实对外监听或写入实际配额
- 日志相关用例要把 `settings.log_file` 指向 `tmp_path`，并清掉上一次残留的
  handler —— `configure_file_logging` 只在 logger 首次挂 handler 时生效
- 改 `settings` 的 fixture 必须在 teardown 还原，避免用例间串味
- LLM Server 的 router 由 `build_router(engine)` 每次新建，**不需要**再手动
  重置 `APIRouter`（旧约定已随重构删除）
- `download_service` / `StateStore` 用例必须把 `state_file` 指向 `tmp_path`
  并把 `downloader.config._persisted_applied` 置 `True`，否则会读到或写进真实
  的 `data/downloader.json`
- `tests/test_downloader/conftest.py` 在 session 级拦下**对外** socket 连接
  （回环放行给 `TestClient`）。`huggingface_hub` 的端点在本机常常可达，漏网的
  用例会真的去连并挂满超时，失败原因还难以定位——这个守卫把问题变成秒失败
- 下载进度用例要走 hub **真实**的 `_get_progress_bar_context()`，而不是自己
  `new` 一个 tqdm：`snapshot_download(tqdm_class=...)` 只管外层文件计数条，
  字节进度只出现在 `_get_progress_bar_context` 里。`huggingface_hub.utils.tqdm`
  这个包属性被同名类覆盖，取模块要用 `sys.modules["huggingface_hub.utils.tqdm"]`
- `downloader.config.settings` 是模块级单例，端点 fixture 必须逐项复位
  （含 `source` / `endpoint`），只复位目录和 `state_file` 会让用例按顺序串味
- 下载源相关用例还要清 `HF_ENDPOINT` / `OPE_DOWNLOADER_ENDPOINT`，它们会直接
  锁定下载源

## 验证边界

- 前端未引入 Vitest 等独立自动化测试框架；`npm run build` 检查类型并构建，已有浏览器小样本验收记录，但不构成持续浏览器回归
- `task_service` / `report_service` 已是 evaluator 的 HTTP 代理，测试覆盖正常响应、上游错误、连接失败和返回格式；这不等于真实模型验收
- 常规测试不加载真实权重，不能证明真实 GPU 推理性能、全量 MapFinBen 成绩或 Linux 实际部署通过
- 对外 API 回环测试验证 HTTP 协议、开关与限额，不替代 HTTPS、反向代理及公网网络环境验收