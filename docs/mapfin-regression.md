# MapFinBen 固定样本兼容验收

本工具核对五类任务的抽取、逐样本指标、语料指标和任务得分。仅重放固定输出，
不加载模型、不访问外网、不运行完整评测。

## 固定基线

`tests/fixtures/mapfin_regression.json` 固定 62 条评分样本及 4 条异常输入：

- AS、SA、TC 各 13 条：大小写、选项顺序、同时命中、全角、lower 与 casefold
  差异、空输出、未命中、空选项、未知预测类别及 missing 哨兵。
- QA 14 条：strip、NFKC、内部空白、空文本、纯标点、中文分词、重复 token、
  F1 恰好 0.9 和低于阈值。
- TS 9 条：相同、相反、正交及普通向量，空文本，4000 字符截断顺序。
- 全部回归输入为合成样本，摘要使用固定向量。真实 MapFinBen 数据可作为可选示例按需导入，参阅 [数据导入](mapfin-stage12.md#数据导入)。
- 异常输入包括缺 choices、gold 越界、负数 gold、布尔 gold。

`mapfin_regression_expected.json` 是实际执行参考评分代码生成的冻结基线，
包括逐条结果、聚合指标和由原始报告汇总函数生成的任务得分。
样本文件按 LF 换行计算 SHA256。样本内容变化会阻止验收，更新期望值须显式刷新基线。

## 执行

```powershell
# 无需参考项目或 sklearn/pandas：对固定基线运行 OpenEval 完整评分执行链
uv run --no-sync python scripts/mapfin_regression.py --output comparison.json

# 额外重新执行只读参考项目的原始评分方法，核对它与冻结基线
uv run --no-sync python scripts/mapfin_regression.py --reference reference/MapFinBen --output comparison-live.json

uv run --no-sync pytest tests/test_evaluator/test_mapfin_regression.py
```

命令生成同名 JSON 和 Markdown 报告，拒绝覆盖已有文件。存在缺键、抽取差异、
非有限数字或绝对误差超过 `1e-12` 时退出码为 1。报告包含每项指标的双方数值、
差值、最大误差、逐样本对照及异常诊断。

参考方法通过 AST 只加载已审阅的 `process_results`、聚合方法、QA 函数和
`build_summary_table`；不 import 整个第三方任务模块，不执行下载或任务初始化。
执行前验证三份参考源码的固定 SHA256。参考评分需要本地 numpy、sklearn、pandas；
它们只用于验收工具，不添加到 evaluator 的运行期依赖。

更新基线必须先审阅参考变更与样本变更，然后显式使用 `--record-expected`，
并以 `--expected` 指定新的基线文件。工具拒绝覆盖已有基线。

## 验收边界与有意差异

摘要双方使用相同的固定向量，SDK 与 HTTP 调用均由本地测试适配器返回。
这核对实际参考余弦代码与 OpenEval 异步嵌入评分规则，不证明正式嵌入服务或
模型质量等价。正式嵌入服务的接入方式见 [外部生成与嵌入配置](external-hf-embedding.md)，
但固定向量回归不能证明真实嵌入模型验收完成。

有效输入要求评分一致。非法 gold 另有两项有意收紧：参考实现允许 Python
负数索引，并把 bool 当作整数；OpenEval 明确拒绝。这两项在报告中列为
有意差异，不混入有效输入评分。缺 choices 与越界 gold 两边均拒绝，异常类型不同。

环境不可用时先在项目根运行 `uv sync --frozen --all-packages` 修复环境，
再执行上述命令。报告建议放入项目允许写入的产物目录；一次性复核输出可放 `temp/`，不覆盖既有报告或基线。
