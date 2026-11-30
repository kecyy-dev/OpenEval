# 评测数据集

本目录是 evaluator 的默认数据集路径（`OPE_EVALUATOR_DATASET_DIR`）。每个
jsonl 文件即一个数据集，`dataset_id` 为文件名（不含扩展名）。

## 格式

每行一个 JSON 对象，至少包含输入与参考答案：

```json
{"question": "1+1=?", "answer": "2"}
{"question": "中国的首都是哪里？", "answer": "北京"}
```

字段名兼容常见写法，解析器会依次尝试：

| 角色 | 识别的字段名 |
|------|--------------|
| 输入 | `query` / `question` / `prompt` / `input` / `text` |
| 参考答案 | `answer` / `reference` / `target` / `label` / `output` |

`query` 排在最前是因为有些数据集（如 MapFinBen）同时带 `query`
（任务指令 + 输入文本）与 `text`（裸输入文本），只有前者是正确送模型的内容。
`text` 垫底，兼容只带裸文本的老数据集。

其余字段原样保留在 `sample.metadata` 里，可用于自定义指标。

**样本序号（`idx`）是有效样本序号，从 0 连续编号**，不是文件行号 —— 空行与
`null` 字段行会被跳过，不会让进度分母与实际样本数脱节。

## MapFinBen 类数据集

分类任务（`mapfin_AS` / `mapfin_SA` / `mapfin_TC`）除上述列外还需要：

| 列 | 说明 |
|----|------|
| `choices` | 选项标签数组 |
| `gold` | 正确项在 `choices` 里的下标 |
| `mapfin_task` | 任务身份，决定用哪套抽取器与指标 |

原始数据（ShareGPT 的 `conversations`、缺 `choices` 的 train 集等）用
`evaluator.normalize` 规范化后再放进本目录。格式规格、字段映射规则、
选项集推导策略与校验报告见 [docs/mapfinben.md](../../docs/mapfinben.md)。

## 内置指标

| 指标 | 判定方式 |
|------|----------|
| `exact_match` | 规范化（去首尾空白、压缩空白、折叠大小写）后完全相等 |
| `contains` | 规范化后参考答案被预测包含 |
| `number_match` | 抽取预测与参考中的首个数字比较，忽略千分位与单位 |

## Prompt 模板

任务创建时要选一个模板，可用内置三选一，也可以直接传自定义字符串：

| id | 用途 |
|----|------|
| `plain` | 直接把问题发给模型（`{question}`） |
| `qa` | 追加「请直接给出最终答案，不要解释推理过程」 |
| `cot` | 追加「请一步步推理，最后一行用『答案：X』给出结论」 |

自定义模板**只能使用 `{question}` 一个占位符**。参考答案一旦能进 prompt，
评测就变成了自问自答。未知占位符（含 `{question.upper}` 这类属性访问）在
建任务时就会报 422。

用 `number_match` 判数学题时建议选 `cot`：模型末行输出「答案：X」，数字抽取
才稳定。

## 多指标与最终分

任务可同时启用多个指标，逐样本分数存在 `task_result.scores`，
再按 `score_aggregation` 压成一个最终分存 `task_result.score`：

| method | 含义 |
|--------|------|
| `mean` | 各启用指标的简单平均（默认） |
| `first` | 取第一个指标（"主指标"语义） |
| `weighted` | 按权重加权，如 `{"method":"weighted","weights":{"exact_match":0.7}}` |

`weighted` 下某个指标缺分时，会按剩余指标的权重重新归一，不会平白稀释总分。

## 注意事项

- **单文件上限 100 MB**，超限会报错并提示拆分
- 非法 JSON 会在报错中指出行号
- 不做自动分片，数据集一次性读入内存
- `dataset_id` 只允许字母、数字、`.`、`_`、`-`，且首尾必须是字母数字。
  不接受绝对路径与 `..`

数据集**不会被自动下载**。如需从 HuggingFace 获取，用下载服务
（端口 8003，WebUI「资源下载」页）显式下载到本目录：

```bash
uv run python scripts/hf_download.py <repo-id> --file data.jsonl --dest data/datasets
```

注意下载服务不会把 parquet 转成 jsonl —— 需要自己转好再放进本目录。