# MapFinBen 导入与评分配置

已实现评分兼容协议、五任务多 split 导入、摘要嵌入评分和远程模型适配。
本阶段记录不包含评测套件、跨模型排行榜及 Excel 报告。当前系统已另行实现批量与综合评测，
见 [任务流程](task-workflow.md)；通用排行榜与 Excel 综合报告导出仍未交付。

## 评分协议

任务的 `scoring_protocol` 字段随任务落库，schema v4 增量迁移，无须删除数据库。
已有任务默认 `openeval-v1`，原来的 `exact_match`、选项折叠等行为保持不变。
新导入的数据集带 `mapfinben-v1` 身份，创建任务自动识别并冻结完整官方指标组。
也可在 `POST /tasks` 显式指定 `scoring_protocol: "mapfinben-v1"` 和
`task_profile: "mapfin_AS"` 等任务 ID。

| 任务 | 兼容指标 | 任务得分 |
|------|----------|----------|
| AS / SA / TC | mapfin_choice_match、weighted_f1、macro_f1、mcc | 四项均值 |
| QA | mapfin_acc、norm_exact、token_f1、match_correct | match_correct |
| TS | cosine_sim | cosine_sim |

兼容分类只做 `.lower()`，按源 `choices` 顺序匹配第一个子串，未匹配用
`missing`；不做 NFKC 或 casefold。为与参考实现一致，空选项也参与匹配。
MCC 将所有未出现在 gold 集合的预测合并为一个额外类别。
QA 的 ACC 先 strip，再比较大小写敏感的完整字符串；NORM_ACC 做 NFKC，
Token-F1 使用 Unicode `\w+`，MatchCorrect 阈值为 0.9。
`reference_metrics` 将框架指标映射回 `acc`、`f1`、`norm_acc`、
`final_correct`、`cosine_score` 等参考键名。

任何样本推理/评分失败时，兼容任务进入 failed，可续评；保存诊断报告，
`complete=false` 且不产生 `task_score`，避免把部分结果视为正式得分。

## 数据导入

按需从 [MapFinBen](https://github.com/HgITSE/MapFinBen) 获取数据，再指定源目录。下列示例将源目录放在 `reference/MapFinBen/data`。

源目录结构是 `MapFinAS/MapFinAS_valid.json` 等官方布局。
支持 train / valid / test 以及原有 ShareGPT 字段映射。
默认只预检，不下载、不改动源文件、不覆盖已有数据集。

```powershell
# 默认预检全部五任务的 valid/test
uv run --no-sync python scripts/mapfin_import.py reference/MapFinBen/data

# 检查小样本；limit 会标记 truncated，退出码为 1，不允许 --write
uv run --no-sync python scripts/mapfin_import.py reference/MapFinBen/data --limit 10

# 显式写入新 JSONL；目标目录需不存在同名数据集
uv run --no-sync python scripts/mapfin_import.py reference/MapFinBen/data --write

# 预检训练集，选项集不完整时可提供显式词表（格式见 mapfinben.md）
uv run --no-sync python scripts/mapfin_import.py reference/MapFinBen/data --splits train
uv run --no-sync python scripts/mapfin_import.py reference/MapFinBen/data --splits train --vocab path/to/vocab.json
```

逐条保留原始 choices / gold，不用指令前缀多数票替换；源 choices/gold
损坏时明确报错。缺失选项时才使用现有 harvest / letters / 显式词表策略。
预检报告提供覆盖率、推导来源、重复 ID、缺字段、无效样本和源文件 SHA256。
全部选定文件预检成功后才写出；写入使用独占创建，失败时仅清理本次新建产物。
导入的每条样本携带 split、source_sha256、scoring_protocol，分类样本还带
choices_source。缺失选项的训练样本必须通过显式词表等方式补齐后再写入。

评测服务也提供 `POST /datasets/mapfin/import`：

```json
{"tasks":["AS","QA","SA","TC","TS"],"splits":["valid","test"],"dry_run":true}
```

显式设 `dry_run=false` 才写入。源目录由 `OPE_EVALUATOR_MAPFIN_SOURCE_DIR`
指定（默认 reference/MapFinBen/data），目标使用 evaluator 的 dataset_dir。
该入口属于 evaluator API，本阶段未新增 WebUI 导入表单。

## 摘要嵌入评分

```powershell
$env:OPE_EVALUATOR_EMBEDDING_BASE_URL = "http://127.0.0.1:11434/v1"
$env:OPE_EVALUATOR_EMBEDDING_MODEL = "your-embedding-model"
# 有鉴权时设置，密钥不进入任务/报告
$env:OPE_EVALUATOR_EMBEDDING_API_KEY = "your-key"
```

端点可以含或不含 `/v1`。使用标准 `/v1/embeddings`，输入按参考代码先截取
4000 字符再 strip，空文本得零，非空向量计算余弦相似度，负值保留。
配置缺失时在生成之前失败；连接错误、429、5xx 最多重试两次，其他 4xx
不重试。响应 index 顺序、数量、有限性及非零范数均被验证。
单个客户端最多缓存 2048 个文本向量，重启清空，报告记录嵌入模型与端点。

与参考成绩比较时必须使用同一个嵌入模型及版本。远程服务使用同名模型而改变
权重仍可能导致分数变化；本阶段没有不可变的远程模型版本管理。
续评期间也应保持嵌入端点及模型配置不变。

## 远程模型

```powershell
$env:OPE_EVALUATOR_LLM_API_MODE = "openai"
$env:OPE_EVALUATOR_LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:OPE_EVALUATOR_LLM_API_KEY = "your-key"
```

支持 OpenAI 兼容 `/v1/models` 和 `/v1/chat/completions`；不用 OpenEval
专用 `/health`，开跑前确认任务模型出现在 models 清单中。
只发送标准生成字段，不发送 OpenEval 专有的 enable_thinking。
默认 `openeval` 模式继续使用本地模型服务的健康检查及思考开关。
只提供 completions 而没有 models 清单的第三方服务暂不支持。

## 验证

```powershell
uv run --no-sync pytest tests/test_evaluator
uv run --no-sync ruff check .
uv run --no-sync python scripts/mapfin_verify.py reference/MapFinBen
```

验收测试包含 Unicode/选项顺序、MCC 未知标签、旧库迁移、全五任务与三 split
导入、写入冲突、全批次预检失败、五任务执行、摘要固定向量、截断、重试、
缓存及远程 API。测试不调用真实模型或嵌入服务。

回放脚本不执行参考代码：QA 用保存的预测和答案重算，分类用保存的标签对
重算聚合。参考输出中的部分 prompt 已有编码损坏和追加后缀，无法可靠反查原始
样本，因此分类抽取本身由独立规则测试验证，回放结果不代表完整推理复现。
TS 与真实模型的全量验收仍需显式配置服务后运行。

### 本次参考数据检查

五任务 valid/test 共 10 个文件、12,000 条样本均通过只读预检。
训练集 AS 有 8 条无法确定合法 gold，TC 有 7 条缺失选项集；导入器会列出这些
样本并阻止写入，需用显式词表或经过确认的数据修订解决，不能静默丢弃。
QA / SA / TS 训练集通过预检。
参考保存的 AS / QA / SA / TC 共 4,800 条结果回放，最大指标差异约
`1.33e-15`，在浮点数误差范围内。
