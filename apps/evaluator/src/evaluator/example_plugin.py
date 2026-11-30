"""可选示例插件：配置 evaluator.example_plugin 后启用。"""

from collections.abc import Sequence

from .datasets import Sample
from .metrics import Metric, MetricScope
from .plugins import PluginRegistry, TaskPlugin

PLUGIN_VERSION = "1.0.0"


def answer_length(prediction: str, reference: str, sample: Sample) -> float:
    """参考长度为零时只接受空答案，否则按长度接近程度评分。"""
    return 1.0 - min(1.0, abs(len(prediction) - len(reference)) / max(1, len(reference)))


def corpus_accuracy(pairs: Sequence[tuple[str, str]]) -> float:
    return sum(pred == gold for pred, gold in pairs) / len(pairs) if pairs else 0.0


def process_output(output: str, sample: Sample) -> str:
    return output.removeprefix("答案：").strip()


def register(registry: PluginRegistry) -> None:
    registry.metric(Metric("demo_answer_length", "示例：答案长度接近程度", answer_length))
    registry.metric(
        Metric(
            "demo_corpus_accuracy",
            "示例：全体抽取答案准确率",
            corpus_accuracy,
            scope=MetricScope.CORPUS,
        )
    )
    registry.task(
        TaskPlugin(
            id="demo_qa",
            label="示例自定义问答",
            metrics=("exact_match", "demo_answer_length"),
            corpus_metrics=("demo_corpus_accuracy",),
            process_output=process_output,
            prompt_template="请回答以下问题，只返回答案：{question}",
        )
    )
