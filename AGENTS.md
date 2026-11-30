# OpenEval

任务驱动的 LLM 评测框架，支持多模型配置、批量任务与指标计算；本地生成服务同时只加载一个模型。

**语言要求：与 AI 交互请使用中文，所有文档优先使用中文。**

## 快速参考

- **包管理器：** `uv` (workspace monorepo)。⚠️ 本地同步依赖必须用
  `uv sync --frozen --all-packages`，裸 `uv sync` 会卸载 workspace 成员（含 torch）。
- **构建/代码检查：** `uv run --frozen --all-packages ruff check .`
- **测试：** `uv run --frozen --all-packages pytest`
- **Python：** 3.12，所有公共接口必须包含类型提示
- **启动全部服务：** `uv run --frozen --all-packages openeval`
- **CLI 工具：** `uv run --frozen --all-packages openeval-cli status|logs|models|chat`

## 目录约定

- 所有可安装包统一 `src/` 布局：`daemon/src/daemon/`、`apps/*/src/*/`、`libs/common/src/common/`
- 仓库根目录不放裸 `.py` 脚本；开发辅助脚本放 `scripts/`
- `apps/*` 之间禁止互相 import，共享工具放 `libs/common/`

## 详细说明

- [文档索引](docs/README.md)
- [架构与模块](docs/architecture.md)
- [编码规范](docs/conventions.md)
- [命令参考](docs/cli.md)
- [守护进程、模型服务与评测服务](docs/services.md)
- [WebUI](docs/webui.md)
- [测试](docs/testing.md)
