# 数据模型（SQLite）

评测数据库 `data/eval.db`（由 `OPE_EVALUATOR_SQLITE_PATH` 覆盖），承载
评测任务、样本结果、报告和事件；`setting` 表目前预留。**evaluator 独占写入**，WebUI 及其他服务只经 HTTP 访问。

---

## ER 图

```mermaid
erDiagram
    TASK ||--o{ TASK_RESULT : "包含"
    TASK ||--o| REPORT : "产出"
    TASK ||--o{ TASK_EVENT : "记录"

    TASK {
        TEXT id PK
        TEXT name
        TEXT status "pending|running|completed|failed|cancelled"
        TEXT model_id
        TEXT dataset_id
        TEXT backend "auto|lm_eval|hf|vllm"
        INTEGER total "样本总数，-1 表示未知"
        TEXT error
        TEXT created_at
        TEXT updated_at
        TEXT started_at
        TEXT finished_at
        TEXT prompt_template "v2：冻结的模板，空串=plain"
        TEXT metrics "v2：JSON 数组"
        TEXT score_aggregation "v2：JSON，method+weights"
        INTEGER max_tokens "v2：NULL=用模型默认值"
        REAL temperature "v2：NULL=用模型默认值"
        REAL top_p "v2：NULL=用模型默认值"
        INTEGER enable_thinking "v2：0/1"
        TEXT task_profile "v3：空串=按数据集自动识别"
        TEXT scoring_protocol "v4：冻结评分协议"
        TEXT runtime_config "v5：JSON 模型地址、API 模式和插件版本"
    }

    TASK_RESULT {
        TEXT task_id FK
        INTEGER idx "样本序号，PK 的一部分"
        TEXT status "pending|done|failed|skipped"
        TEXT output "模型原始输出"
        REAL score "聚合后的最终分"
        TEXT scores "v2：JSON，逐指标分数"
        TEXT extracted "v3：JSON，抽取结果 {label, matched, gold}"
        TEXT input_snapshot "v6：JSON，实际输入与消息"
        TEXT input_hash "v6：输入快照 SHA256"
        TEXT generation "v7：JSON，生成耗时、用量与配置"
        TEXT error
        TEXT finished_at
    }

    TASK_EVENT {
        INTEGER id PK
        TEXT task_id FK
        TEXT kind
        TEXT detail
        TEXT created_at
    }

    REPORT {
        TEXT task_id PK "FK -> TASK"
        TEXT task_name "冗余，便于列表展示"
        TEXT metrics "JSON"
        TEXT created_at
    }

    SETTING {
        TEXT scope "llm_server|webui|evaluator"
        TEXT key
        TEXT value "JSON"
        TEXT updated_at
    }
```

---

## 表定义

### `task` — 评测任务

| 列 | 类型 | 约束 | 说明 |
|----|------|------|------|
| `id` | TEXT | PK | uuid4 hex |
| `name` | TEXT | NOT NULL | 用户命名 |
| `status` | TEXT | NOT NULL, CHECK | 见状态机 |
| `model_id` | TEXT | NOT NULL | 送入 llm_server 的模型名 |
| `dataset_id` | TEXT | NOT NULL | 评测任务名，如 `gsm8k` |
| `backend` | TEXT | NOT NULL | 执行后端，默认 `auto` |
| `total` | INTEGER | NOT NULL, DEFAULT -1 | 样本总数，未知为 -1 |
| `error` | TEXT | | 失败原因 |
| `created_at` | TEXT | NOT NULL | ISO8601 UTC |
| `updated_at` | TEXT | NOT NULL | |
| `started_at` | TEXT | | 首次进入 running |
| `finished_at` | TEXT | | 进入终态 |
| `prompt_template` | TEXT | NOT NULL, DEFAULT `''` | v2。冻结的 prompt 模板，空串等价 `plain` |
| `metrics` | TEXT | NOT NULL, DEFAULT `'["exact_match"]'` | v2。启用的指标名，JSON 数组 |
| `score_aggregation` | TEXT | NOT NULL, DEFAULT `'{"method":"mean"}'` | v2。最终分聚合方式，JSON |
| `max_tokens` | INTEGER | | v2。NULL 表示用 llm_server 默认值 |
| `temperature` | REAL | | v2。NULL 表示用默认值 |
| `top_p` | REAL | | v2。NULL 表示用默认值 |
| `enable_thinking` | INTEGER | NOT NULL, DEFAULT 1 | v2。0/1 |
| `task_profile` | TEXT | NOT NULL, DEFAULT `''` | v3。覆写数据集自带的 `mapfin_task`。空串 = 自动识别 |
| `scoring_protocol` | TEXT | NOT NULL, DEFAULT `'openeval-v1'` | v4。冻结评分协议；兼容任务使用 `mapfinben-v1`，旧任务行为不变 |
| `runtime_config` | TEXT | NOT NULL, DEFAULT `'{}'` | v5。模型地址、API 模式、嵌入实例、插件版本快照 |

索引：`idx_task_status_created (status, created_at DESC)` — 列表页按状态筛选。

#### 为什么 v2 要冻结这些字段

评测结论必须可复现。若生成参数只存在 llm_server 的运行期配置里，那么改了
默认温度再重跑同一个任务，得到的是另一场实验，两份数字却并排躺在报告列表里，
无法区分是模型变了还是配置变了。故创建任务时把模板与生成参数一并冻结。

`score_aggregation` 是 JSON 而非独立列，因为它总是整体读写、从不单独查询其中
一个字段。格式：

```json
{"method": "mean"}
{"method": "first"}
{"method": "weighted", "weights": {"exact_match": 0.7, "contains": 0.3}}
```

- `mean` — 各启用指标的简单平均
- `first` — 取第一个指标（"主指标"语义）
- `weighted` — 按 `weights` 加权；某指标缺分时按剩余权重重新归一

### `task_result` — 样本级结果

断点续评的最小单位。已存在且 `status='done'` 的 `(task_id, idx)` 在重跑时跳过。

| 列 | 类型 | 约束 | 说明 |
|----|------|------|------|
| `task_id` | TEXT | PK(部分), FK → task ON DELETE CASCADE | |
| `idx` | INTEGER | PK(部分) | 样本序号 |
| `status` | TEXT | NOT NULL, CHECK | `pending` / `done` / `failed` / `skipped` |
| `output` | TEXT | | 模型原始输出 |
| `score` | REAL | | **聚合后的最终分**，由 `task.score_aggregation` 决定 |
| `scores` | TEXT | | v2。逐指标分数 JSON，如 `{"exact_match":1.0,"contains":0.0}` |
| `extracted` | TEXT | | v3。抽取结果 JSON `{"label": "...", "matched": true, "gold": "..."}` |
| `input_snapshot` | TEXT | 可为空 | v6。原始输入、参考答案、实际消息及冻结配置 JSON |
| `input_hash` | TEXT | 可为空 | v6。输入快照 SHA256，用于续评核验 |
| `generation` | TEXT | 可为空 | v7。生成耗时、Token 用量、配置等元数据 JSON |
| `error` | TEXT | | |
| `finished_at` | TEXT | | |

索引：`idx_result_score (task_id, score DESC)` — 计算聚合指标时用。

`score` 与 `scores` 并存是有意的：报告需要多指标全貌，但排序、筛选和
`idx_result_score` 索引只需要一个标量。v1 的历史行 `scores` 为 NULL，
汇总时按只有 `score` 处理。

`extracted` 与 `scores` 分开存的理由同上，但多一层：一个存**标签**，一个存
**分数**。语料级指标（weighted-F1 / macro-F1 / MCC）要靠它重建完整混淆矩阵，
逐样本算不出来；混进 `scores` 那张 `{str: float}` 的 map 会破坏「逐样本分数」
这个约定，也会让 `float()` 转换在字符串标签上炸掉。详见
[mapfinben.md](mapfinben.md)。

### `task_event` — 状态变更流水

只追加，不更新。用于排查"任务为什么停了"，也是断点续评判断依据。

| 列 | 类型 | 说明 |
|----|------|------|
| `id` | INTEGER PK AUTOINCREMENT | |
| `task_id` | TEXT, FK → task ON DELETE CASCADE | |
| `kind` | TEXT | `created` / `started` / `sample_done` / `resumed` / `cancelled` / `failed` / `completed` |
| `detail` | TEXT | JSON 补充信息 |
| `created_at` | TEXT NOT NULL | |

### `report` — 评测报告

| 列 | 类型 | 说明 |
|----|------|------|
| `task_id` | TEXT PK, FK → task ON DELETE CASCADE | 一个任务一份报告 |
| `task_name` | TEXT NOT NULL | 冗余，避免列表查询 JOIN |
| `metrics` | TEXT NOT NULL | JSON，见下方「报告结构」 |
| `created_at` | TEXT NOT NULL | |

`task_name` 是**有意冗余**：前端 `Reports.vue` 直接展示任务名，
冗余可让列表查询免于 JOIN `task`。任务改名时不回溯（历史报告记录当时的名字）。

### 报告结构

`metrics` 是自由 JSON，形状由 `evaluator/metrics.py` 的 `summarize()` 决定。
**没有任务身份的数据集**（没有 `mapfin_task` 列）报告形状与 v2 完全一致：

```json
{
  "n_total": 3, "n_scored": 3, "n_failed": 0, "n_skipped": 0,
  "final":      {"score": 0.8333, "stderr": 0.3333, "n": 3},
  "per_metric": {"exact_match": {"mean": 0.8333, "stderr": 0.3333, "n": 3}},
  "aggregation": {"method": "mean"},
  "metrics": ["exact_match", "contains"]
}
```

**带任务预设的数据集**多两块。`per_corpus_metric` 只在有抽取结果时出现，
`missing_rate` 只在分类任务上出现（问答与摘要任务的抽取器永远「命中」，
报一个恒为 0 的数字只是噪声）：

```json
{
  "n_total": 300, "n_scored": 300, "n_failed": 0, "n_skipped": 0,
  "final":      {"score": 0.75, "stderr": 0.0253, "n": 300},
  "per_metric": {"choice_match": {"mean": 0.75, "stderr": 0.0253, "n": 300}},
  "per_corpus_metric": {
    "weighted_f1":   {"value": 0.8563, "n": 300},
    "macro_f1":      {"value": 0.8963, "n": 300},
    "mcc":           {"value": 0.7191, "n": 300},
    "missing_rate":  {"value": 0.25,   "n": 300}
  },
  "task_score": {
    "score": 0.8054,
    "metrics": ["choice_match", "weighted_f1", "macro_f1", "mcc"],
    "components": {"choice_match": 0.75, "weighted_f1": 0.8563,
                   "macro_f1": 0.8963, "mcc": 0.7191}
  },
  "aggregation": {"method": "mean"},
  "metrics": ["choice_match", "weighted_f1", "macro_f1", "mcc"]
}
```

- `final.score` 是聚合后的最终分，`per_metric` 给全貌
- `final`（排序依据）与 `task_score`（MapFinBen 对外汇报口径）**不是一回事**：
  前者由 `task.score_aggregation` 决定，后者由预设定义
- `per_corpus_metric` **不给 `stderr`**：语料级指标依赖整个标签分布，对它做
  自助重采样得到的置信区间并不比原值更有信息量，反而容易被当成精度承诺
- `n_failed` / `n_skipped` 计入 `n_total` 但不参与计分
- `stderr` 在 `n < 2` 时为 `null` —— 样本量不足时不编造数字
- 只有任务正常跑完才写报告；**取消不写**（`cancelled` 任务半份报告比没有更危险）
- `task_score` 缺任一构成项时**整个字段不出现**，而不是报一个残缺的分

### `setting` — 运行期配置

| 列 | 类型 | 说明 |
|----|------|------|
| `scope` | TEXT | `llm_server` / `webui` / `evaluator`，PK 之一 |
| `key` | TEXT | PK 之一 |
| `value` | TEXT | JSON 编码 |
| `updated_at` | TEXT NOT NULL | |

用 KV 而非宽表：三个服务的字段集完全不同且持续演进，宽表要不停加列。

---

## 状态机

```
                    ┌──────────────┐
      create ──────▶│   pending    │
                    └──────┬───────┘
                           │ run
                           ▼
                    ┌──────────────┐
         ┌─────────▶│   running    │◀──────┐
         │          └───┬──────┬───┘       │
         │              │      │           │ run / resume
         │  all done    │      │ error     │（跳过已完成样本）
         │              ▼      ▼           │
         │     ┌──────────┐ ┌────────┐─────┘
         │     │completed │ │ failed │
         │     └──────────┘ └────────┘
         │
         │ cancel
    ┌────┴─────┐
    │pending   │
    └──────────┘
         │ cancel
         ▼
    ┌──────────┐
    │cancelled │── run ──▶ running（续评）
    └──────────┘
```

### 合法转移

| 从 | 到 | 触发 | 说明 |
|----|----|------|------|
| — | `pending` | `POST /tasks` | |
| `pending` | `running` | `POST /tasks/{id}/run` | 首次运行，记 `started` 事件 |
| `pending` | `cancelled` | `POST /tasks/{id}/cancel` | 未开始即可取消 |
| `running` | `completed` | 全部样本有终态结果 | 同时写报告 |
| `running` | `failed` | 数据集/指标/模型校验失败、推理整体不可用、看门狗超时 | `error` 记原因 |
| `running` | `cancelled` | `POST /tasks/{id}/cancel` | **不写报告**，避免半份结果被当成完整结论 |
| `running` | `running` | `POST /tasks/{id}/run` | 断点续评，跳过已完成样本 |
| `failed` | `running` | `POST /tasks/{id}/run` | 断点续评 |
| `cancelled` | `running` | `POST /tasks/{id}/run` | 断点续评 |
| `completed` | — | — | **终态，不可再 `run`** |
| 其余 | — | — | **非法，repository 层抛错** |

只有 `completed` 是真正的终态。`cancelled` 保留了已完成的 `task_result`，
与 `failed` 一样可以续评 —— 取消是"暂停"而非"作废"。相应地，
`models.py` 里用两个集合表达这个区别：

- `SETTLED_STATUSES = {completed, cancelled}` — 已结束，进入即写 `finished_at`
- `RESUMABLE_STATUSES = {pending, running, failed, cancelled}` — 可被 `run` 再次驱动

`transition(RUNNING)` 会清掉 `finished_at` 并保留首次 `started_at`，
否则续评中的任务会带着上一轮的结束时间。

约束实现：`task_status_check` 用 `CHECK` 保证取值合法，状态**转移**的合法性
由 repository 层的显式判断保证（SQLite 无法用 CHECK 表达跨行转移规则）。
两层都做：DB 挡非法值，repository 挡非法路径。

`task_event.kind` 里 `started` 与 `resumed` 的区分：从 `pending` 进来记
`started`，从任何已有一次尝试的状态（`running`/`failed`/`cancelled`）进来
记 `resumed` —— 排查"这任务跑过几轮"靠它。

---

## `setting` 持久化范围

`setting` 表已经创建，但当前业务没有使用它保存通用设置。不能根据建表或字段设计
推断生成参数、后端配置已持久化。实际落点如下：

| 文件 | 拥有者 | 实际保存内容 |
|------|--------|--------------|
| `data/ports.json` | 公共配置模块 | 四个内部服务端口；`start.sh` 首次向导或 `--ports` 写入 |
| `data/llm_server.json` | 模型服务 | 模型扫描目录 `model_dir` |
| `data/downloader.json` | 下载服务 | 模型/数据集目录、HF 来源/endpoint、HF 与 ModelScope 独立访问令牌 |
| `data/eval.db` | evaluator | 任务与冻结配置、样本答案/输入快照/计分、事件、报告 |
| `data/task-center.db` | WebUI | 统一任务、来源凭据、评测目录与批次 |
| `data/public-api.sqlite` | 模型服务 | 对外 API 开关、监听设置、Key 哈希、配额策略与请求用量 |

表中为默认路径。`public-api.sqlite` 默认放在模型服务 `state_file` 旁，可由
`OPE_LLM_PUBLIC_API_DB` 指定；其他路径对应各服务配置。不要跨服务直连这些数据库。

### 运行参数与任务快照

- 模型服务 `/config` 改动的生成参数以及加载时的后端参数保存在当前进程设置中，
  不是 `setting` 表的持久化记录；重新启动后使用代码默认值和环境配置。
- `model_name`、`model_path` 和已加载权重不自动恢复；重启后需要重新部署。
- 每次评测实际使用的参数、模型地址、评分协议与指标版本随任务冻结在评测库中。
  WebUI 的任务类、评测任务及综合评测模板保存在自己的任务库；改模板不会改旧快照。
- 端口修改需重启内部服务。端口文件或进程环境变量会同步默认内部地址，
  既有任务和外部来源中的显式地址不会自动迁移，见 [端口配置](cli.md#本机服务端口)。
- 对外 API 开关、独立端口和 Key 策略通过页面即时应用；用量按请求接收时的 UTC 日期归属。

### 目录与下载设置

模型目录与下载目录由各自服务独立持有，默认都可指向 `<repo>/models`，但不共享设置。
下载完成后在“本地模型库”扫描目标目录。`OPE_LLM_MODEL_DIR` 显式指定时优先于保存值；
启动回填仅替换默认目录，失效的模型目录不会用于自动加载权重。

模型与下载 JSON 使用 `common.state.StateStore` 原子替换。配置优先级与
环境变量锁定规则见 [服务说明](services.md)。`ports.json`、对外 API 数据库
不使用这个 JSON 存储器，不应套用同一套错误降级规则。

### WebUI 独立任务数据库

| 表 | 内容 |
|----|------|
| `job` | 统一任务 JSON：状态、前置依赖、执行器 ID、事件和产物 |
| `resource` | 资源/模型实例等 JSON 配置 |
| `model_source` | 外部来源名称、地址、API 类型、配置模型与调用凭据 |
| `evaluation_catalog` | metrics/classes/definitions/suites 分类配置 |
| `evaluation_batch` | 批次、请求幂等标识和执行/综合评测快照 |

`model_source.api_key` 需要用于向上游发送请求，因此是服务端可读取的凭据，
不同于本机对外 API 只存哈希的密钥。`task-center.db` 不可作为公开报告分享。

### 对外 API 独立数据库

| 表 | 内容 |
|----|------|
| `config` | 公共监听开关、host、port 的配置 JSON |
| `api_key` | Key ID、SHA-256 哈希、短前缀、限额策略、创建时间 |
| `request` | 每次接受请求的 Key、接收时间/UTC 日、状态、预扣输出、输入与输出用量 |

配额预扣与状态变更使用 SQLite 事务；同一模型服务进程拥有这个数据库。
重启把未结束请求标记失败并保留预扣预算；停用 Key 不删除用量。
详细结算规则见 [对外 API](services.md#对外-openai-api)。

---

## 并发约束

| 约束 | 实现 |
|------|------|
| 单库多进程 | `PRAGMA journal_mode=WAL`，允许读写并行 |
| 写竞争 | evaluator 单进程 + `asyncio.Lock` 串行化状态变更 |
| 样本结果写入 | 每样本一次 UPSERT，`task_id+idx` 主键保证幂等 |
| 推理并发 | 受 llm_server 的 `inference_max_concurrency`（默认 1）约束 |
| 跨进程读 | WebUI 经 HTTP，**不直接打开 eval.db** |

最后一条是硬约束：WebUI 若直连 SQLite，会绕过状态机校验并与 evaluator 争写锁。

---

## 迁移

用 `PRAGMA user_version` 做单向迁移，启动时执行：

```sql
PRAGMA user_version;   -- 0 = 未初始化
```

| 从 | 到 | 内容 |
|----|----|------|
| `0` | `1` | 建全部表 |
| `1` | `2` | `task` 增 7 列（prompt 模板、生成参数、指标、聚合方式），`task_result` 增 `scores` |
| `2` | `3` | `task_result` 增 `extracted`（抽取结果），`task` 增 `task_profile`（预设覆写） |
| `3` | `4` | task 增 scoring_protocol，默认 openeval-v1 |
| `4` | `5` | task 增 runtime_config JSON，默认空对象，保留旧任务 |
| `5` | `6` | task_result 增 input_snapshot / input_hash，保存输入与续评核验值 |
| `6` | `7` | task_result 增 generation，保存生成元数据 |
| `7` | — | 当前版本，无需变更 |
| 更高版本 | — | 拒绝启动并报错（防止旧代码写坏新库） |

当前使用内置增量迁移，不引入 Alembic。迁移真实运行数据库前应备份并确认兼容性；
`data/` 被 Git 忽略不意味着可以删除，其中包含唯一答案、任务配置与用量记录。

### v1 → v2 用 `ALTER TABLE ADD COLUMN`

SQLite 的 `ADD COLUMN` 要求 `DEFAULT` 是常量，所以 JSON 默认值写成字面量：

```sql
ALTER TABLE task ADD COLUMN metrics TEXT NOT NULL DEFAULT '["exact_match"]';
ALTER TABLE task ADD COLUMN score_aggregation TEXT NOT NULL DEFAULT '{"method":"mean"}';
```

新列追加在表尾，因此现有代码用显式列名 `INSERT`、用 `row["key"]` 读取，
读写语句一行都不用改。

`ADD COLUMN` 没有 `IF NOT EXISTS` 变体。为让"迁移执行到一半进程被杀"
的库能自愈，`db.migrate()` 逐条执行 DDL 并吞掉 `duplicate column name`：
该列既然已存在，跳过即可。这使整条迁移链可以安全重放。

---

## 已确认

1. **`total` 与 `progress` 的来源**：先 `pending` 建任务，`run` 时加载数据集后
   回填 `total`。已实现于 `TaskRepository.set_total()`。`progress` 是 API 计算值（0～100），不是 task 表列。
2. **`dataset_id` 语义**：存数据集标识，即 `OPE_EVALUATOR_DATASET_DIR` 下的
   文件名（不含 `.jsonl`）。已实现于 `datasets.resolve_dataset_path()`。
3. **`task_profile` 与数据集身份的关系**：数据集经 `evaluator.normalize`
   规范化后自带 `mapfin_task` 列，`task_profile` 留空即自动识别；显式填值用于
   「用 MapFinBen 的口径评一个普通数据集」。已实现于
   `runner.build_scoring_plan()`。

WebUI 使用独立 `data/task-center.db` 保存调度记录、来源、评测配置与批次，
不参与 evaluator 表迁移，不读写评测库。见 [任务式 WebUI](task-workflow.md)。
