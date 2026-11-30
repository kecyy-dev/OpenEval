# 编码规范

## 通用
- Python 3.12，所有公共接口必须包含类型提示
- 使用 `uv` Workspace，全仓库共用单个 `uv.lock`
- 所有**可安装的 Python 包**统一 `src/` 布局，仓库根目录不放裸 `.py`
  （前端 `apps/webui/frontend/src/` 是 Vue 惯例，不受此约束）
- 各子系统依赖在各自 `pyproject.toml` 中隔离
- 引入 workspace 内共享包时，依赖写 `"common"`，并配
  `[tool.uv.sources] common = { workspace = true }`

## uv 命令注意事项

**`uv sync` 不带 `--all-packages` 会裁剪掉 workspace 成员**（连带 torch 等
重依赖被卸载），本地开发一律使用：

```bash
uv sync --frozen --all-packages      # 安装全部成员
uv run --frozen --all-packages pytest              # 已装齐时直接跑
```

守护进程拉起子服务时使用 `uv run --frozen --no-sync --package <pkg> ...`，
复用已同步的环境，避免多个子服务并发修改依赖。

## 服务独立性
- WebUI、evaluator、llm_server、downloader、cli 作为独立进程/入口运行
- `apps/*` 之间无内部互相引用
- 仅通过 HTTP API 端点通信
- 公共工具函数放在 `libs/common/` — 禁止从 `apps/` 导入
- 服务名 / 端口 / 健康路径只在 `libs/common/src/common/registry.py` 定义一处，
  不要在别处硬编码端口号
- 唯一例外：`scripts/hf_download.py`（仓库内脚本，非包内代码）复用
  `downloader.hub` 的纯逻辑，避免两处实现漂移。它不属于 `apps/*`，
  不引入服务间耦合

## 启动脚本
- 根目录 `start.sh`（可执行位已提交进 index）与 `start.bat` 是薄封装，
  启动前检查并按需构建前端；`start.sh` 额外处理首次端口向导与 `--ports`，
  其余参数透传给 `uv run --frozen --all-packages openeval`
- 新增服务时同步更新两个脚本的用法注释 —— `tests/test_scripts/test_start_scripts.py`
  会校验每个 flag 与端口都在脚本中出现
- `start.sh` 必须用 `exec` 调用，否则 Ctrl+C 不会传给守护进程

## 资源获取
- **推理期不自动下载**任何模型或数据集。`from_pretrained` 必须带
  `local_files_only=True`，并用 `_require_local_path()` 拦截 HF repo id
- 下载是**用户显式触发的一次动作**，三个入口都合法：
  WebUI「资源下载」页（下载服务）、`openeval-cli download`、
  `scripts/hf_download.py`。三者都不在推理链路上
- 下载服务（`apps/downloader`）只负责落盘，不持有模型、不参与推理
- 权重放 `models/`（gitignore），数据集放 `data/datasets/`（gitignore）；
  两个目录都可在各自服务的 WebUI 页里改，改动落盘持久化
- 下载服务的模型目录与模型服务的模型目录**故意不共享**（服务间禁止 import，
  同步只能靠 BFF 显式搬运），下载完需去模型页重新扫描
- 仓库 ID 是不可信输入：字符白名单 + 落盘路径必须在根目录内，两道都要有
- 写测试涉及这些目录时用 `tmp_path`，不得依赖真实内容

## 提交前检查
```bash
uv run --frozen --all-packages ruff check .    # 零告警
uv run --frozen --all-packages pytest          # 全绿
```
前端有改动时另跑 `cd apps/webui/frontend && npm run build`（含 `vue-tsc`）。

## 命名
- Python 模块/函数/变量：`snake_case`；类：`PascalCase`；常量：`UPPER_SNAKE`
- 布尔量用 `is_` / `has_` / `can_` 前缀
- 前端 TS/TSX 变量：`camelCase`

## 前端
- Vue 3 `<script setup lang="ts">`，组合式 API
- 视图组件保持在 `views/`，可复用片段放 `components/`
- 类型定义集中在 `src/api/index.ts`

## 文档
- 项目结构、工具或工作流变更时需同步更新 `docs/`
- 面向 AI 的项目约束见 `AGENTS.md`；不引用已删除的工作流文件