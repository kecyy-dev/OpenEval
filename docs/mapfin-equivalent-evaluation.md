# 在 OpenEval 中进行 MapFinBen 等效测评

目标是在当前框架内承载 MapFinBen 的数据、任务定义、评分与综合汇总，使用统一的模型来源、任务中心和报告流程。

## 准备数据与关联任务

从 [MapFinBen](https://github.com/HgITSE/MapFinBen) 准备数据，按[导入说明](mapfin-stage12.md#数据导入)导入 test 划分并关联对应任务。完整 test 划分的五项任务各有 1,200 条，共 6,000 条。

| 任务 | 数据集 ID | 任务类 | 原版任务得分 |
|---|---|---|---|
| 金融选择问答 MapFinAS | `mapfin_as_test` | 选择 | ACC、weighted-F1、macro-F1、MCC 的平均值 |
| 金融文本问答 MapFinQA | `mapfin_qa_test` | 问答 | MatchCorrect |
| 金融情感分析 MapFinSA | `mapfin_sa_test` | 选择 | ACC、weighted-F1、macro-F1、MCC 的平均值 |
| 金融主题分类 MapFinTC | `mapfin_tc_test` | 选择 | ACC、weighted-F1、macro-F1、MCC 的平均值 |
| 金融文本摘要 MapFinTS | `mapfin_ts_test` | 总结 | 嵌入余弦相似度 |

转换保留原始 query、answer、choices 顺序、gold、任务身份、test 划分与源文件 SHA256。数据可在数据集页面预览、检查和下载，创建评测前将导入的数据集与对应任务关联。

## 运行方式与等效边界

在“创建评测”选择模型和 MapFinBen 综合评测；摘要任务另外选择嵌入模型。系统展开五项任务到任务中心，全部完成后按原版子任务得分等权平均。缺失、失败或未完成的子任务不会被当作零分提前汇总。

默认类使用 `mapfinben-v1`。分类按原选项顺序进行 lower 后子串匹配；QA 同时报告严格 ACC、规范化 ACC、Token-F1 和 MatchCorrect；摘要按原实现截取前 4,000 字符并计算余弦相似度。

要对齐正式结果，应保持同一生成模型、相同提示与生成参数、相同嵌入模型和版本。评分口径等效不保证不同推理后端或不同模型输出相同预测。

## 可编辑指标与版本

所有指标统一为可编辑、可独立运行的 Python 脚本，旧计算函数绑定会迁移为对应源码，用户已编辑的脚本保持原样。脚本通过 SCOPE 声明逐样本或语料级计算，通过 REQUIRES_EMBEDDINGS 声明嵌入需求，通过 MIN_SCORE / MAX_SCORE 声明值域；MCC 与余弦允许负值。嵌入向量由框架提供，网络配置和凭据不会传入脚本。任务类通过下拉添加指标，已选项显示为标签；权重在聚合方式下方单独配置。

原版默认规则保持 `mapfinben-v1`。修改指标实现、指标选择或得分聚合后，后续运行使用 `openeval-v1` 并保存实际选中的指标和实现；不将自定义运行标记为原版 MapFinBen。已提交任务冻结指标源码、函数绑定、版本和任务定义，修改目录或重建旧报告不会改写旧任务所用实现。

参阅 [合成样本评分回归](mapfin-regression.md)。
