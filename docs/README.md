# OpenEval 文档索引


## 从哪里开始

| 任务 | 入口 |
|------|------|
| 安装、启动与快速使用 | [项目说明](../README.md) |
| 首次端口配置、`./start.sh --ports`、CLI | [命令参考](cli.md) |
| 页面操作、任务恢复、批量评测与综合评分 | [任务流程](task-workflow.md) |
| 对外 OpenAI API、API Key 和配额 | [服务说明](services.md#对外-openai-api) |
| HF / 镜像 / ModelScope 搜索、核验聚合与下载 | [三来源下载](modelscope.md) |
| 上传数据、字段检查和构建新数据集 | [数据映射](data-mapping.md) |
| 样本范围、生成参数、分阶段执行与续评核验 | [评测执行](evaluation-execution.md) |
| 修改代码前了解服务边界与规则 | [架构](architecture.md)、[编码规范](conventions.md)、[项目约束](../AGENTS.md) |

## 当前能力与边界

- 已实现下载、模型库、模型部署/卸载、外部模型来源登记、对话调试，以及统一任务中心。
- 可管理指标、任务类、评测任务与综合评测，按“模型 × 任务”预检并批量提交，去重执行、冻结配置；综合得分要求全部子报告完整。
- 数据页面支持 JSON/JSONL 上传、只读分页预览、字段检查和显式映射。生成与评分可分阶段执行，续评核对输入快照与数据身份。
- 模型服务提供默认关闭的独立 API 服务（OpenAI 兼容），支持可选流式响应；Key 仅限制 Mtokens 总额度（输入＋输出）和并发，支持周期重置及不限额度。
- 四个内部服务端口由 `data/ports.json` 统一提供；Linux 交互脚本首次询问，`--ports` 可重新配置。对外 API 端口在模型服务页面单独设置。
- 模型目录、下载配置、评测记录、任务中心、对外 API 配置与用量分别持久化，见 [数据模型](schema.md)。`setting` 表仍是预留表，不代表所有运行参数已落盘。
- 内部评测与对话调试使用非流式文本，对外 API 可开启 HF / lm_eval HF 流式响应；vLLM 仅 Linux/WSL2；本地生成服务同时只加载一个模型。未提供通用跨模型排行榜或完整的 CSV/Excel 综合报告导出。
- 自动化测试使用替身和固定样本，不能据此声称完成真实模型全量基准验收；前端无独立单元测试框架。
- 推理期不自动下载任何模型或数据集，资源下载始终是用户显式动作。

## 详细文档

| 文档 | 内容 |
|------|------|
| [architecture.md](architecture.md) | 模块职责、依赖约束、端口和数据流 |
| [schema.md](schema.md) | 三个独立 SQLite 数据库、评测 schema v7、持久化边界 |
| [conventions.md](conventions.md) | 目录约定、开发命令与验证要求 |
| [modelscope.md](modelscope.md) | 官方与魔搭搜索、可选镜像回退、内容一致性聚合、文件选择、凭据与下载 |
| [services.md](services.md) | 守护进程、模型/下载/评测服务、对外 API 与限制 |
| [webui.md](webui.md) | 页面与后端分工、配置、API 分组和安全边界 |
| [task-workflow.md](task-workflow.md) | 页面操作顺序、统一任务、批量与综合评测 |
| [data-mapping.md](data-mapping.md) | 数据上传、预览、字段检查、规则与构建 |
| [evaluation-execution.md](evaluation-execution.md) | 样本选择、生成参数、输入快照、断点恢复 |
| [evaluation-plugins.md](evaluation-plugins.md) | 启动级插件、Python 指标和版本快照 |
| [cli.md](cli.md) | 启动脚本、CLI、开发工具和端口配置 |
| [testing.md](testing.md) | 测试命令、覆盖范围、隔离约定与验证边界 |
| [ui-design.md](ui-design.md) | 视觉、导航、弹窗与交互约定 |
| [mapfinben.md](mapfinben.md) | MapFinBen 五任务、数据格式和规范化 |
| [mapfin-stage12.md](mapfin-stage12.md) | 兼容评分、导入、嵌入与远程模型 |
| [mapfin-equivalent-evaluation.md](mapfin-equivalent-evaluation.md) | 可选评测示例与评分兼容范围 |
| [mapfin-regression.md](mapfin-regression.md) | 固定样本回归、参考评分对照与有意差异 |
| [external-hf-embedding.md](external-hf-embedding.md) | 外部 chat-only 服务与本地嵌入服务配置示例 |
| [webui-acceptance.md](webui-acceptance.md) | 已记录的浏览器小样本流程验收 |

开发以当前源码和对应功能文档为准；历史计划、固定输出回归和模拟接口验收不能替代新的真实模型验收。
