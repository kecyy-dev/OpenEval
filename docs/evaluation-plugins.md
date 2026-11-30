# 评测代码插件

本文介绍启动级插件：服务启动时显式导入的 Python 模块，须在 evaluator 的 Python 环境中可导入。
另外，WebUI 的“评测指标”支持单独管理任务级 Python 逐样本指标，任务类引用指标，评测任务不填写脚本。两者互不覆盖。
启动级插件不扫描任意目录；加载失败会使启动失败，避免缺指标仍继续评分。

在 evaluator 环境配置中设置 JSON 列表后重启：

```dotenv
OPE_EVALUATOR_PLUGINS=["evaluator.example_plugin"]
```

内置可选示例 `apps/evaluator/src/evaluator/example_plugin.py` 注册 `demo_qa`，
支持答案前缀处理、`demo_answer_length` 逐样本指标和 `demo_corpus_accuracy` 语料级指标。
示例默认不加载；启用后在评测页选择“示例自定义问答”即可验证。

自己的模块提供：

```python
from evaluator.metrics import Metric
from evaluator.plugins import TaskPlugin

PLUGIN_VERSION = "1.0.0"


def my_metric(prediction, reference, sample):
    return float(prediction.strip() == reference.strip())


def register(registry):
    registry.metric(Metric("my_accuracy", "我的准确率", my_metric))
    registry.task(TaskPlugin(
        id="my_qa", label="我的问答", metrics=("my_accuracy",),
        prompt_template="回答问题：{question}",
    ))
```

`Metric(scope=MetricScope.CORPUS)` 的函数接收抽取后的 `(预测标签, 参考标签)` 列表；
将它列入 `TaskPlugin.corpus_metrics`，报告计算一次，不作为逐样本分数。
任务类可引用逐样本与语料级指标，但必须至少包含一个逐样本指标；任务类型的语料级指标也会按预设补入。

`TaskPlugin` 支持 `prepare_sample(sample)`、`render_messages(sample)`、
`process_output(output, sample)`。使用标准 `Sample`（idx、question、reference、metadata）；
样本预处理可返回替换后的 Sample；消息钩子返回 role/content 消息列表。
输出处理影响答案抽取和评分，原始模型输出仍保存在样本结果中。
`kind` 可选择 QA、CLASSIFICATION、SUMMARIZATION，控制标准抽取器。
Prompt 必须包含 `{question}`。任务与指标名称不能覆盖其他插件或内置实现。
注册中途失败会回滚当前模块的注册修改。

UI 选择自定义任务时显式使用 `openeval-v1`，不冒充 MapFinBen 原版协议。
API 直接创建任务时也应显式设置 `scoring_protocol="openeval-v1"`。
任务与报告保存已加载插件的版本；版本不匹配会在推理前拒绝续评，也拒绝重算。
修改评分实现时必须更新 `PLUGIN_VERSION`，并为新口径创建新任务。


## 任务级 Python 指标

在“评测指标”创建英文标识、说明和 Python 源码，也可导入 `.py` 文件。入口：

```python
def score(prediction, reference, sample):
    return float(prediction.strip() == reference.strip())
```

`sample` 是含 `idx`、`question`、`reference`、`metadata` 的字典。
返回值必须是 0～1 的有限数值；布尔、字符串、NaN、越界值和执行异常均判定该样本评分失败。
保存只校验语法与入口；“测试指标”使用填写的预测和参考答案执行一次。

源码在创建执行任务时冻结进配置，并在报告记录 SHA-256。指标编辑只影响后续运行，续评与报告重算沿用原源码；不污染其他任务或内置指标注册表。
每次调用由独立 Python 子进程执行，3 秒超时后终止，评分在线程中等待以避免阻塞服务事件循环。
子进程不继承模型 API Key 等应用环境变量，正常标准输出被丢弃，只返回 JSON 评分结果。
这是当前用户权限下的可信代码执行机制，不是阻止文件、网络访问的安全沙箱；只运行自己信任的代码。
复杂的任务预处理、消息构造及语料级新指标仍可使用上文的启动级插件。
