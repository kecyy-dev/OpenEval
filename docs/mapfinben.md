# MapFinBen 数据集格式与规范化

MapFinBen 的五个金融任务如何映射到 OpenEval 的数据集格式，以及
`evaluator.normalize` 怎么把各种源数据整成这个格式。

参考实现：`reference/MapFinBen`（`main/src/tasks/mapfin.py`、
`README.md` §3–§4）。**只取评测语义，不移植代码** —— 参考实现顶层依赖
torch / datasets / sklearn / seqeval / openai。

---

## 一、任务与指标口径

| 任务 ID | 形态 | 指标 | 任务得分 |
|---------|------|------|---------|
| `mapfin_AS` | 金融选择问答（分类） | choice_match、weighted-F1、macro-F1、MCC | 四项均值 |
| `mapfin_SA` | 金融情感分析（分类） | 同上 | 四项均值 |
| `mapfin_TC` | 金融主题分类（分类） | 同上 | 四项均值 |
| `mapfin_QA` | 金融文本问答 | exact_match、norm_exact、token_f1、match_correct | `match_correct` |
| `mapfin_TS` | 金融文本摘要 | cosine_sim | `cosine_sim` |

任务得分口径来自 `README.md` §4.2：任务得分 = 该任务全部指标的平均值。
分类任务的 `missing` 率（预测里找不到任何选项的样本占比）单列展示，
**不计入**任务得分 —— 与参考实现的 `report_module/generate.py` 一致。

指标分两类，区别在**求值时机**：

| scope | 签名 | 何时算 | 指标 |
|-------|------|--------|------|
| `sample` | `(prediction, reference, sample) -> float` | 逐样本，落 `task_result.scores` | exact_match、contains、number_match、norm_exact、token_f1、match_correct、choice_match |
| `corpus` | `[(pred_label, gold_label)] -> float` | 全部样本跑完后一次 | weighted_f1、macro_f1、mcc |

指标实现见 `evaluator/scoring.py`，口径由 `evaluator/normalize/profiles.py`
声明、由测试直接断言。

### 抽取器：预测先变成标签

分类任务不是拿预测和答案比相等，而是**取第一个作为子串出现在预测里的选项**
当预测标签，一个都没命中记 `missing`。严格复刻 MapFinBen
`Classification.process_results`：

- 预测与选项都做 NFKC + 去空白 + 小写折叠
- 按 `choices` 的**数组顺序**取第一个命中的 —— 顺序敏感，
  `["positive", "negative"]` 遇到 "not positive" 会判成 positive，这是官方口径
- 空选项会匹配任何字符串，必须跳过

抽取结果逐样本落在 `task_result.extracted`（`{"label", "matched", "gold"}`）。
语料级指标靠它重建混淆矩阵 —— 逐样本存一个语料级分数没有意义（每个样本都等于
全体的分数），不存又算不出来。

`missing` 自成一个类别参与 MCC，而不是被当成「全错」。这与 MapFinBen 把
`preds` 里查不到的标签映到 `-1` 再交给 sklearn 的效果相同。

### 语料级指标为什么不用 sklearn

三个指标都能从混淆矩阵手算（各二十来行），而 evaluator 零科学计算依赖；
为一个包拉进 sklearn + scipy 不划算，天池的评测环境反倒把它列成了基础包。
实现逐位对齐 sklearn，含两个容易写错的地方：

```
cov_ytyp = n_correct * n - dot(row_sums, col_sums)   # 注意不是反过来
cov_ypyp = n² - dot(col_sums, col_sums)
cov_ytyt = n² - dot(row_sums, row_sums)
mcc = cov_ytyp / sqrt(cov_ypyp * cov_ytyt)
```

分母为 0（全预测同一类，或只有一个类）时无定义，返回 0.0，与 sklearn 一致。
`tools/verify_corpus_metrics.py` 在随机用例上与 sklearn 对照。运行该工具时可以用 `uv run --with scikit-learn` 临时安装验证依赖。

---

## 二、输出格式

每个任务一个 jsonl 文件，落在 `OPE_EVALUATOR_DATASET_DIR`（默认
`data/datasets`）。列顺序固定，便于人工 diff：

```json
{"id":"CroFinAS0","query":"...","answer":"B","choices":["A","B","C","D"],"gold":1,"mapfin_task":"mapfin_AS"}
{"id":"CroFinQA0","query":"...","answer":"2024","mapfin_task":"mapfin_QA"}
```

| 列 | 必填 | 说明 |
|----|------|------|
| `id` | 是 | 源数据没有时按 `<dataset_id>-<序号>` 补 |
| `query` | 是 | **完整的任务指令 + 输入文本**，直接送模型 |
| `answer` | 是 | 参考答案 |
| `text` | 否 | 裸输入文本。完整包含在 `query` 里时默认省略（无损） |
| `choices` | 分类任务 | 选项标签数组 |
| `gold` | 分类任务 | 正确项在 `choices` 里的下标，**一律重算** |
| `mapfin_task` | 是 | 任务身份。打分层据此选抽取器与指标组 |

`choices` / `gold` / `mapfin_task` 之外的源字段原样保留，落进
`Sample.metadata`。

### 为什么要加 `query` 这一列

运行时 `datasets.INPUT_KEYS` 的识别顺序是
`query → question → prompt → input → text`。`query` 必须排在 `text` 前面：
MapFinBen 一类数据集同时带 `query`（指令 + 文本）与 `text`（裸文本），
两者都命中时只有 `query` 是正确的送模型内容。

这条顺序对**既有数据集**也是兼容的 —— 只有同时含 `query` 与 `text` 的
数据集会受影响，而这类数据集此前读到的 `text` 本来就是错的。

### 产物必须能被直接读回

`evaluator.datasets.load_dataset(dataset_dir, dataset_id)` 能无配置加载
规范化产物。这是硬契约，由 `tests/test_evaluator/test_normalize.py::
TestNormalizeEndToEnd::test_output_is_loadable_by_runtime` 守住。

---

## 三、源格式与字段映射

### 支持的容器

| 源 | 说明 |
|----|------|
| `.jsonl` / `.ndjson` | 每行一个 JSON 对象，空行跳过 |
| `.json` 顶层数组 | |
| `.json` 顶层对象 | 依次找 `data` / `train` / `valid` / `validation` / `test` 里的数组 |

### 字段候选键

候选键按序尝试，取第一个存在且非 `None` 的值：

| 目标 | 默认候选键 |
|------|-----------|
| `query` | `query`、`question`、`prompt`、`input`、`conversations[human].value`、`text` |
| `answer` | `answer`、`reference`、`target`、`label`、`output`、`conversations[agent].value` |
| `text` | `text` |
| `id` | `id` |

候选键支持两种路径语法：

- `a.b.c` —— 逐层取字典键
- `turns[human].value` —— 在数组里找第一条 `from` 等于 `human` 的元素再取 `value`

第二种是为 ShareGPT 格式准备的。MapFinBen 的 **train 集** 就是
`conversations: [{"from": "human", ...}, {"from": "agent", ...}]` + `label`，
而 valid/test 才是规范化形态 —— 这也是需要规范化工具的直接原因。

> **`conversations[human].value` 排在 `text` 前面不是偶然。** train 集同时有
> `text`（裸金融文本）和 `conversations`（含完整指令），`text` 排在前面就会
> 把指令丢掉、把裸文本当问题送进模型，而且不报任何错，只是分数变得毫无意义。

---

## 四、选项集（`choices`）的推导

分类任务的评测正确性完全取决于 `choices` 与 `gold`，而源数据常常两者都没有。
三条策略按优先级排列，任一命中即止：

| 顺序 | 策略 | 做法 |
|------|------|------|
| 1 | `vocab` | 人工给定的词表文件，键是指令前缀或 `*` |
| 2 | `harvest` | 从**已经带 `choices`** 的数据采集 `前缀 → 选项集` 表 |
| 3 | `letters` | 从题面里的选项标记数推出 `A` ~ `N` |

**指令前缀** = `query` 中 `text` 首次出现位置之前的部分；找不到就取
`query` 的前 120 个字符。同一数据集里同一段指令对应的选项集是固定的，
因此前缀足够当键。

### 词表从哪来

1. **源文件自带 `choices` 时只认源文件。** 这类源（valid/test）本来就是
   权威副本，让同级文件一起投票只会把准确的数据稀释成众数。
2. 源文件没有 `choices`（train 集）时，在**同级目录**找同任务的其它 split
   （`*_valid` / `*_validation` / `*_test` / `*_dev`），只认与源文件共享文件
   名前缀的。
3. 都不行就给 `--vocab` 词表文件。

### 前缀冲突时整个前缀作废

同一前缀给出多个不同选项集时，**该前缀不进表**，由 `letters` 逐条推断。
这不是可以靠投票解决的问题 —— 前缀此时根本不是有效的键。

实测：MapFinAS 有一段希腊语指令同时对应 2 / 4 / 5 / 8 个选项的题目共 285 条。
取众数会让其中 47 条拿到错误的选项集；把整个前缀排除掉后，错的数量降到 16 条。
冲突原样记进校验报告的 `conflicts`。

### 字母推断的三条约束

`letters` 只在选项就是字母序时才适用（MapFinAS 的题量在 2~6 之间浮动）。
选项标记形如 `A:` / `B.` / `C)` / `D、`，三个约束缺一不可：

- **只认大写** —— 正文里小写的 `s.`、`a:` 俯拾皆是
- **左侧不能紧贴字母数字** —— 否则 `AO:` 里的 `O` 会被当成选项
- **右侧必须紧跟分隔符** —— 否则 `Answer:` 里的 `A` 会被当成选项

从第一个 `A` 开始，只沿着「下一个字母确实在后面出现过」的连续序列走，
遇到缺口即停。**只认出一个字母时返回空** —— 那是把 `S.A. de C.V.` 这样的
缩写误认成选项，而单项选择的分类任务本身没有意义。

**希腊字母按序号折成拉丁字母。** MapFinBen 的希腊语选择题用希腊字母当选项
标签，第 i 个选项既可能是拉丁 `A+i` 也可能是希腊字母表第 i 个字母。按序号
认而不是按读音映射：读音表既不完整也会把 `Θ` 硬塞成某个不相干的拉丁字母。
返回值一律是拉丁字母 —— 这是**有意的归一**，MapFinAS 有一批样本把第 5 个选项
写成希腊 Epsilon，模型输出的是拉丁 `E`，不归一会让子串匹配失效。

### `gold` 一律重算

`gold = choices.index(answer)`，先精确匹配、再退回忽略大小写（MapFinBen 的
判定逻辑会把选项与预测一并小写）。两者都不中时 `gold` 留空并计入
`answer_outside_choices`。源数据自带的 `gold` 只用来**核对**，不一致就记进
报告的 `gold_mismatch` —— MapFinAS 的 valid 集就有 3 条自相矛盾。

---

## 五、校验报告

`normalize()` 与 `validate_only()` 返回同一份报告，也是 `validate` 端点的出参。
**报告不隐藏任何异常**：推导不出选项集、`gold` 与标注不一致、`id` 重复、
源记录缺字段，全部计数并列出样本 id，不静默修正也不静默丢弃。

```json
{
  "ok": false,
  "dataset_id": "mapfin_tc_train",
  "profile": "mapfin_TC",
  "kind": "classification",
  "n_source": 7611, "n_written": 7611, "n_skipped": 0,
  "truncated": false, "size_bytes": 8388608, "max_bytes": 104857600,
  "reference_files": [".../MapFinTC_valid.json", ".../MapFinTC_test.json"],
  "harvest_prefixes": 44,
  "reference_prefixes": 44,
  "choices": {
    "covered": 7604, "uncovered": 7,
    "by_strategy": {"harvest": 7604},
    "gold_recomputed": 7604, "gold_mismatch": 0,
    "answer_outside_choices": 0, "duplicate_ids": 0
  },
  "conflicts": [{"prefix": "...", "variants": [{"choices": ["A","B","C","D"], "count": 120}]}],
  "mismatched_sample_ids": [],
  "skipped_sample_ids": [],
  "warnings": ["7 条样本没推导到选项集，..."],
  "errors": []
}
```

`ok` 为 false 的条件：有 `errors`、被 `limit` 截断、产物体积超上限、
或分类任务存在未覆盖样本。

---

## 六、真实数据验收结果

### 规范化（阶段 A）

对 `reference/MapFinBen/data` 五个任务 × 三个 split 全量跑规范化：

| 任务 | split | 条数 | jsonl | 选项覆盖 |
|------|-------|------|-------|---------|
| `mapfin_AS` | train / valid / test | 2932 / 1200 / 1200 | 2.25 / 0.93 / 0.93 MB | 100% |
| `mapfin_SA` | train / valid / test | 19464 / 1200 / 1200 | 8.42 / 0.58 / 0.57 MB | 100% |
| `mapfin_TC` | train / valid / test | 7611 / 1200 / 1200 | 8.00 / 1.18 / 1.21 MB | train 7604/7611，valid 与 test 100% |
| `mapfin_QA` | train / valid / test | 9260 / 1200 / 1200 | 32.24 / 3.95 / 3.94 MB | 不适用 |
| `mapfin_TS` | train / valid / test | 11797 / 1200 / 1200 | 26.67 / 3.44 / 3.22 MB | 不适用 |

产物与原文件**逐条**比对 `query` / `answer` / `choices` / `gold`：

- `mapfin_SA`、`mapfin_TC`、`mapfin_QA`、`mapfin_TS`：**全部逐条一致**
- `mapfin_AS`：2400 条中 16 条（0.67%）选项集内容不同，全部来自上述那段
  希腊语指令前缀冲突 —— 其中 10 条是有意的希腊 Epsilon → 拉丁 E 归一，
  4 条是推断多出一个选项，2 条是希腊语双字母编号（`ΣΤ`）超出单字母范围。
  这些样本的正确项都在 A~D 区间，第 5 个及以后的选项标签不影响判定。

体积全部在 `MAX_DATASET_BYTES`（100 MB）之下，不需要分片。

### 打分闭环（阶段 C）

规范化 → 加载 → 假推理 → 打分 → 报告，用真实 MapFinBen valid 数据的前 300 条：

**MapFinAS**（脚本化输出，验证子串匹配与 missing 率）

```
ACC=0.7500（期望 0.7500）  wF1=0.8563  mF1=0.8963  MCC=0.7191
missing=0.2500（期望 0.2500）  任务得分=0.8054
```

「我不知道」与「答案是 选项不存在」都记 missing —— 两者都是预测里没有命中
任何选项，诊断上不该区分。

**MapFinQA**（验证 MatchCorrect 的 0.9 阈值）

| 脚本输出 | ACC | NORM_ACC | token_F1 | MatchCorrect | 任务得分 |
|---------|-----|----------|----------|--------------|---------|
| 只输出答案 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| ` 答案。 `（多空白与标点） | 0.0000 | 0.0000 | 1.0000 | **1.0000** | 1.0000 |
| `根据上下文，答案是 X。` | 0.0000 | 0.0000 | 0.6706 | **0.0000** | 0.0000 |
| 完全不同的答案 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

0.9 阈值只容忍标点与空白差异，**不容忍多说的话** —— 这是官方口径，
MapFinBen 的指令本来就要求「只输出答案」。

---

## 七、用法

阶段 E 会提供 HTTP 端点与 `openeval-cli dataset` 子命令。当前阶段的入口是
Python API：

```python
from evaluator.normalize import default_request, normalize

# 预设与输出名都从文件名推断：MapFinAS_train.json → mapfin_as_train
report = normalize(default_request(
    "reference/MapFinBen/data/MapFinAS/MapFinAS_train.json",
    dataset_dir="data/datasets",
))
print(report.ok, report.choices.to_json())
```

常用参数：

| 参数 | 作用 |
|------|------|
| `profile_id` | 任务预设，默认按文件名猜 |
| `output_name` | 输出数据集 id，默认 `<profile>_<split>` |
| `mapping` | 覆盖字段映射 |
| `vocab_path` | 选项词表 JSON，键是指令前缀或 `*` |
| `reference_paths` | 显式指定参考 split，默认在同级目录自动找 |
| `limit` | 只处理前 N 条，报告会标 `truncated`，产物不可用于正式评测 |
| `force` | 覆盖已存在的输出文件 |
| `drop_redundant_text` | `text` 已被 `query` 完整包含时省略该列，默认开 |

---

## 八、刻意不做

- 不移植参考实现 vendored 的 `financial_evaluation`（改自 lm_eval）与
  `factscore_package`
- 不做 few-shot 与去污染（`decontamination_ngrams_path`）—— 随阶段 6 lm_eval 再议
- 不做 `AdvExt` / `AnaGen` / `CritPred` / `PDRC` / `ReadCom` / `PoeGen` /
  `PoePred` / `TPoe`（参考实现的 `Matching` 类）—— 参考仓库**没有对应的数据目录**；
  `verbatim` 抽取器（`strip` 后精确相等）会在阶段 C 顺带给出
- 不修参考实现的已知缺陷（`Recognition.process_results` 调用未定义的
  `process_text`；`evaluator.py` 用 `reqs` 而非 `filtered_reqs` 发请求），
  只保证本项目不重蹈
