"""固定输出的双框架评分回归：小样本、无模型调用、无外部网络。"""
from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import math
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from evaluator.datasets import Sample
from evaluator.db import Database
from evaluator.embeddings import EmbeddingClient
from evaluator.inference import Completion
from evaluator.mapfin_protocol import PROTOCOL, strict_choice
from evaluator.models import TaskStatus
from evaluator.repository import Repository
from evaluator.runner import TaskRunner

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/mapfin_regression.json"
EXPECTED = ROOT / "tests/fixtures/mapfin_regression_expected.json"
TASKS = ("AS", "SA", "TC", "QA", "TS")
QA_NAMES = {"acc": "mapfin_acc", "norm_acc": "norm_exact",
            "token_f1": "token_f1", "final_correct": "match_correct"}


def fingerprint(path: Path) -> str:
    """记录只读参考源码的原始字节身份。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_fingerprint(path: Path) -> str:
    """统一 Git 检出的行尾，保留样本文本及其他字节参与校验。"""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def vector_table(fixture: dict[str, Any]) -> dict[str, list[float]]:
    """两个评分框架使用相同的固定嵌入响应。"""
    table = {}
    for case in fixture["cases"]:
        if case["task"] != "TS":
            continue
        texts = [case["doc"]["answer"], case["prediction"]]
        for text, vector in zip(texts, case["vectors"], strict=True):
            text = text[:4000].strip()
            if text in table and table[text] != vector:
                raise ValueError("固定嵌入表存在冲突")
            table[text] = vector
    return table


def load_reference(reference: Path, fixture: dict[str, Any]) -> dict[str, Any]:
    """加载已审阅且哈希固定的评分方法；不执行导入、下载或任务初始化。"""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score, matthews_corrcoef

    for relative, expected in fixture["reference_sha256"].items():
        if fingerprint(reference / relative) != expected:
            raise ValueError(f"参考代码发生变化，须重新审阅后更新基线：{relative}")
    table = vector_table(fixture)

    def create_embeddings(*, input: list[str], **_: Any) -> SimpleNamespace:
        return SimpleNamespace(data=[SimpleNamespace(embedding=table[text]) for text in input])

    context = {"np": np, "f1_score": f1_score, "matthews_corrcoef": matthews_corrcoef,
               "re": re, "unicodedata": unicodedata, "Counter": Counter, "pd": pd,
               "os": SimpleNamespace(getenv=lambda key, default=None: default),
               "mean": lambda values: sum(values) / len(values),
               "OpenAI": lambda **_: SimpleNamespace(
                   embeddings=SimpleNamespace(create=create_embeddings))}
    qa_path = reference / "main/src/metrics/qa.py"
    qa_tree = ast.parse(qa_path.read_text(encoding="utf-8"))
    nodes = [node for node in qa_tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(qa_path), "exec"), context)
    task_path = reference / "main/src/tasks/mapfin.py"
    task_tree = ast.parse(task_path.read_text(encoding="utf-8"))
    methods = {"process_results", "weighted_f1", "macro_f1", "matthews_corrcoef",
               "cosine_score", "aggregation"}
    nodes = []
    for node in task_tree.body:
        if isinstance(node, ast.ClassDef) and node.name in {
            "Classification", "QAEval", "Summarization"
        }:
            node.bases = []
            node.body = [item for item in node.body if isinstance(item, ast.Assign)
                         or isinstance(item, ast.FunctionDef) and item.name in methods]
            nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(task_path), "exec"), context)
    report_path = reference / "main/src/report_module/generate.py"
    report_tree = ast.parse(report_path.read_text(encoding="utf-8"))
    nodes = [node for node in report_tree.body if (
        isinstance(node, ast.FunctionDef) and node.name in {"_short_task", "build_summary_table"}
        or isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in {"TASKS_ORDER", "PRIMARY_METRIC"}
            for target in node.targets
        )
    )]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(report_path), "exec"), context)
    return context


def error_result(call: Any) -> dict[str, Any]:
    """错误类型用于诊断；异常文案不作为兼容契约。"""
    try:
        call()
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        return {"state": "rejected", "exception": type(exc).__name__}
    return {"state": "accepted"}


def score_reference(reference: Path, fixture: dict[str, Any]) -> dict[str, Any]:
    """原始 process_results、aggregation 和报告汇总代码独立产生基线。"""
    context = load_reference(reference, fixture)
    result: dict[str, Any] = {"rows": {}, "tasks": {}, "errors": {}}
    summary_rows = []
    for task in TASKS:
        scorer = context[{"QA": "QAEval", "TS": "Summarization"}.get(
            task, "Classification")]()
        processed = []
        for case in (row for row in fixture["cases"] if row["task"] == task):
            raw = scorer.process_results(case["doc"], [case["prediction"]])
            processed.append(raw)
            if task in {"AS", "SA", "TC"}:
                row = {"acc": float(raw["acc"]), "missing": float(raw["missing"]),
                       "label": raw["f1"][0], "gold": raw["f1"][1]}
            elif task == "TS":
                row = {"cosine_score": scorer.cosine_score([raw["cosine_score"]])}
            else:
                row = {key: float(value) for key, value in raw.items()}
            result["rows"][case["id"]] = row
        aggregated = {key: float(fn([row[key] for row in processed]))
                      for key, fn in scorer.aggregation().items()}
        result["tasks"][task] = {"metrics": aggregated}
        summary_rows.append({"模型": "fixed-replay", "任务": f"mapfin_{task}", **aggregated})
    summary = context["build_summary_table"](summary_rows)
    for task in TASKS:
        result["tasks"][task]["task_score"] = float(summary.loc["fixed-replay", task])
    for case in fixture["error_cases"]:
        result["errors"][case["id"]] = error_result(lambda: context[
            "Classification"]().process_results(case["doc"], ["B"]))
    return result


class ReplayClient:
    """只重放固定输出；不加载模型、不触网。"""

    def __init__(self, cases: list[dict[str, Any]]) -> None:
        self.cases = cases
        self.calls = 0
        self.base_url = "http://fixed-replay.invalid"

    async def ensure_model(self, model_id: str) -> str:
        return model_id

    async def complete(self, **_: Any) -> Completion:
        output = self.cases[self.calls]["prediction"]
        self.calls += 1
        return Completion(output, "fixed-replay", "stop", 0, 0, 0)


async def score_openeval(
    fixture: dict[str, Any], work: Path, python_metrics: bool = False,
) -> dict[str, Any]:
    """通过真实 TaskRunner、评分计划、SQLite 和报告聚合计算。"""
    table = vector_table(fixture)
    result: dict[str, Any] = {"rows": {}, "tasks": {}, "errors": {}}
    directory = work / "datasets"
    directory.mkdir()
    repo = Repository(Database(work / "eval.db"))
    await repo.connect()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(200, json={"data": [
            {"index": index, "embedding": table[text]}
            for index, text in enumerate(body["input"])
        ]})

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            embeddings = EmbeddingClient("http://fixed-embedding.invalid", client=http)
            for task in TASKS:
                cases = [row for row in fixture["cases"] if row["task"] == task]
                with (directory / f"regression_{task}.jsonl").open("x", encoding="utf-8") as handle:
                    for case in cases:
                        row = {**case["doc"], "mapfin_task": f"mapfin_{task}",
                               "scoring_protocol": PROTOCOL}
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                client = ReplayClient(cases)
                runner = TaskRunner(repo, client, directory, embeddings=embeddings)
                try:
                    from evaluator.mapfin_protocol import protocol_metrics
                    from evaluator.metric_script_catalog import script_catalog
                    definitions = {name: {"code": script_catalog()[name]["code"]}
                                   for name in protocol_metrics(f"mapfin_{task}")}
                    created = await repo.tasks.create(
                        name=f"固定回归 {task}", model_id="fixed-replay",
                        dataset_id=f"regression_{task}", task_profile=f"mapfin_{task}",
                        scoring_protocol=PROTOCOL,
                        runtime_config=({"metric_definitions": definitions}
                                        if python_metrics else {}),
                    )
                    await runner.start()
                    await runner.submit(created.id)
                    async def wait_for_completion() -> Any:
                        while True:
                            state = await repo.tasks.get(created.id)
                            if state.status in {TaskStatus.COMPLETED, TaskStatus.FAILED}:
                                return state
                            await asyncio.sleep(0.01)
                    state = await asyncio.wait_for(wait_for_completion(), timeout=15)
                    if state.status != TaskStatus.COMPLETED or client.calls != len(cases):
                        raise ValueError(f"{task} 未完整执行：{state.error}")
                    report = await repo.reports.get(created.id)
                    if report is None or not report.metrics.get("complete"):
                        raise ValueError(f"{task} 缺少完整报告")
                    result["tasks"][task] = {
                        "metrics": report.metrics["reference_metrics"],
                        "task_score": report.metrics["task_score"]["score"],
                    }
                    rows = await repo.results.list(created.id)
                    for case, stored in zip(cases, rows, strict=True):
                        scores = json.loads(stored["scores"])
                        extracted = json.loads(stored["extracted"])
                        if task in {"AS", "SA", "TC"}:
                            row = {"acc": scores["mapfin_choice_match"],
                                   "missing": float(extracted["label"] == "missing"),
                                   "label": extracted["label"], "gold": extracted["gold"]}
                        elif task == "QA":
                            row = {alias: scores[name] for alias, name in QA_NAMES.items()}
                        else:
                            row = {"cosine_score": scores["cosine_sim"]}
                        result["rows"][case["id"]] = row
                finally:
                    await runner.shutdown()
            await embeddings.aclose()
    finally:
        await repo.close()
    for case in fixture["error_cases"]:
        doc = case["doc"]
        sample = Sample(0, doc["query"], doc["answer"], doc)
        result["errors"][case["id"]] = error_result(lambda: strict_choice("B", sample))
    return result


def compare(expected: Any, actual: Any, path: str = "", tolerance: float = 1e-12) -> list[dict]:
    """缺键、抽取差异及超过容差的数字均视为失败。"""
    if isinstance(expected, dict) and isinstance(actual, dict):
        differences = []
        for key in sorted(expected.keys() | actual.keys()):
            label = f"{path}.{key}" if path else key
            if key not in expected or key not in actual:
                differences.append({"path": label, "expected": expected.get(key),
                                    "actual": actual.get(key)})
            else:
                differences.extend(compare(expected[key], actual[key], label, tolerance))
        return differences
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if (math.isfinite(expected) and math.isfinite(actual)
                and abs(expected - actual) <= tolerance):
            return []
    elif expected == actual:
        return []
    return [{"path": path, "expected": expected, "actual": actual}]


async def verify(fixture_path: Path, expected_path: Path, reference: Path | None = None,
                 tolerance: float = 1e-12, python_metrics: bool = False) -> dict[str, Any]:
    """比较固定基线；可额外从只读参考代码重新产生独立结果。"""
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    baseline = json.loads(expected_path.read_text(encoding="utf-8"))
    if baseline["fixture_sha256"] != fixture_fingerprint(fixture_path):
        raise ValueError("样本与已冻结基线不对应")
    expected = baseline["reference"]
    differences = []
    if reference is not None:
        current = score_reference(reference, fixture)
        differences.extend(compare(expected, current, "reference_vs_frozen", tolerance))
    with tempfile.TemporaryDirectory(prefix="mapfin-regression-") as temporary:
        actual = await score_openeval(fixture, Path(temporary), python_metrics)
    differences.extend(compare(expected["rows"], actual["rows"], "rows", tolerance))
    differences.extend(compare(expected["tasks"], actual["tasks"], "tasks", tolerance))
    errors = []
    for case in fixture["error_cases"]:
        original = expected["errors"][case["id"]]
        ours = actual["errors"][case["id"]]
        intentional = case.get("intentional_difference", "")
        correct = ours["state"] == "rejected" and (
            original["state"] == "rejected" or bool(intentional)
        )
        if not correct:
            differences.append({"path": f"errors.{case['id']}", "expected": original,
                                "actual": ours})
        errors.append({"id": case["id"], "reference": original, "openeval": ours,
                       "intentional_difference": intentional, "passed": correct})
    comparisons = {}
    for task in TASKS:
        left, right = expected["tasks"][task], actual["tasks"][task]
        comparisons[task] = {
            key: {"reference": value, "openeval": right["metrics"][key],
                  "delta": right["metrics"][key] - value}
            for key, value in left["metrics"].items()
        }
        comparisons[task]["task_score"] = {
            "reference": left["task_score"], "openeval": right["task_score"],
            "delta": right["task_score"] - left["task_score"],
        }
    sample_comparisons = {
        key: {"reference": value, "openeval": actual["rows"][key]}
        for key, value in expected["rows"].items()
    }
    deltas = [abs(row["delta"]) for task in comparisons.values() for row in task.values()]
    deltas.extend(
        abs(actual["rows"][case][metric] - value)
        for case, row in expected["rows"].items() for metric, value in row.items()
        if isinstance(value, (int, float))
    )
    return {"passed": not differences, "samples": len(fixture["cases"]),
            "reference_executed": reference is not None, "tolerance": tolerance,
            "max_abs_difference": max(deltas),
            "fixture_sha256": fixture_fingerprint(fixture_path),
            "reference_sha256": fixture["reference_sha256"],
            "tasks": actual["tasks"], "comparisons": comparisons,
            "sample_comparisons": sample_comparisons,
            "differences": differences, "error_cases": errors}


def render_report(result: dict[str, Any]) -> str:
    """汇总报告保留实际差值，不把浮点误差显示成完全相等。"""
    lines = ["# MapFinBen 小样本评分兼容验收", "",
             f"结果：{'通过' if result['passed'] else '失败'}；评分样本 {result['samples']} 条；"
             f"异常用例 {len(result['error_cases'])} 条。",
             f"最大绝对数值差异：`{result['max_abs_difference']:.17g}`；"
             f"容差：`{result['tolerance']}`。", "",
             "仅重放固定输出；不加载模型、不访问外网、不运行完整评测。",
             "OpenEval 经真实 TaskRunner、评分计划、SQLite 结果保存与报告聚合计算。",
             "参考侧只执行已审阅且哈希固定的原始评分方法及报告汇总方法，"
             "不执行第三方导入、下载或任务初始化。",
             "摘要双方使用同一固定嵌入响应，仅验证截断、空文本和余弦规则，"
             "不代表正式嵌入模型质量。", "",
             "| 任务 | 指标 | MapFinBen | OpenEval | 差值 |",
             "| --- | --- | ---: | ---: | ---: |"]
    for task, metrics in result["comparisons"].items():
        for metric, row in metrics.items():
            lines.append(f"| {task} | {metric} | {row['reference']:.12g} | "
                         f"{row['openeval']:.12g} | {row['delta']:.3g} |")
    lines += ["", "## 异常处理", "",
              "| 用例 | MapFinBen | OpenEval | 说明 |", "| --- | --- | --- | --- |"]
    for case in result["error_cases"]:
        original, ours = case["reference"], case["openeval"]
        lines.append(f"| {case['id']} | {original.get('exception', original['state'])} | "
                     f"{ours.get('exception', ours['state'])} | "
                     f"{case['intentional_difference'] or '两边均拒绝，异常类型不同。'} |")
    lines += ["", "## 基线身份", "", f"固定样本 SHA256：`{result['fixture_sha256']}`。", ""]
    for path, digest in result["reference_sha256"].items():
        lines.append(f"- `{path}`：`{digest}`")
    lines += ["", "逐样本的抽取及指标对照保存在同名 JSON 报告的 `sample_comparisons` 中。",
              f"原始参考方法本轮执行：`{result['reference_executed']}`。", ""]
    if result["differences"]:
        lines += ["## 未通过的差异", "", "```json",
                  json.dumps(result["differences"], ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main() -> int:
    """报告使用独占创建，避免覆盖已有验证结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--expected", type=Path, default=EXPECTED)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--record-expected", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--python-metrics", action="store_true")
    args = parser.parse_args()
    if args.output and (args.output.exists() or args.output.with_suffix(".md").exists()):
        parser.error("输出已存在，拒绝覆盖；请使用新的报告文件名")
    if args.record_expected:
        if args.reference is None:
            parser.error("冻结基线必须显式提供 --reference")
        fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
        baseline = {"fixture_sha256": fixture_fingerprint(args.fixture),
                    "reference": score_reference(args.reference, fixture)}
        with args.expected.open("x", encoding="utf-8") as handle:
            json.dump(baseline, handle, ensure_ascii=False, indent=2, allow_nan=False)
    result = asyncio.run(verify(
        args.fixture, args.expected, args.reference, python_metrics=args.python_metrics
    ))
    result["python_metrics"] = args.python_metrics
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        with args.output.with_suffix(".md").open("x", encoding="utf-8") as handle:
            handle.write(render_report(result))
    summary = {key: result[key] for key in (
        "passed", "samples", "reference_executed", "max_abs_difference", "tolerance"
    )}
    summary["differences"] = result["differences"]
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
