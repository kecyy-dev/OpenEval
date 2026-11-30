"""用参考项目已保存的预测回放评分；不执行参考代码、不调用模型服务。"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from evaluator.datasets import Sample
from evaluator.mapfin_protocol import strict_acc, strict_mcc
from evaluator.scoring import macro_f1, match_correct, norm_exact, token_f1, weighted_f1


def verify(reference_root: Path) -> list[dict]:
    """对照四个不需要嵌入模型的任务；TS 由固定向量测试验收。"""
    output = reference_root / "main/src/report_module/output"
    checked = []
    for task in ("AS", "QA", "SA", "TC"):
        profile = f"mapfin_{task}"
        reports = sorted(output.glob(f"*~{profile}~*.json"))
        if not reports:
            raise ValueError(f"缺少参考报告 {profile}")
        for report_path in reports:
            writeout = output / "write_out" / f"{report_path.stem}~write_out_info.json"
            rows = json.loads(writeout.read_text(encoding="utf-8"))
            expected = json.loads(report_path.read_text(encoding="utf-8"))["results"][profile]
            if not rows:
                raise ValueError(f"预测文件为空：{writeout}")
            if task == "QA":
                metrics = {"acc": [], "norm_acc": [], "token_f1": [], "final_correct": []}
                for row in rows:
                    sample = Sample(0, "", row["truth"])
                    for key, fn in zip(
                        metrics, (strict_acc, norm_exact, token_f1, match_correct), strict=True
                    ):
                        metrics[key].append(fn(row["logit_0"], sample.reference, sample))
                actual = {key: sum(values) / len(values) for key, values in metrics.items()}
            else:
                pairs = [ast.literal_eval(row["f1"]) for row in rows]
                # 保存的 prompt 有编码损坏与附加后缀，无法可靠关联原始样本。
                # 这里回放已保存的标签对；抽取规则由独立 Unicode/选项顺序用例验证。
                acc = [float(pred == gold) for pred, gold in pairs]
                actual = {
                    "acc": sum(acc) / len(acc),
                    "f1": weighted_f1(pairs), "macro_f1": macro_f1(pairs), "mcc": strict_mcc(pairs),
                    "missing": sum(pair[0] == "missing" for pair in pairs) / len(pairs),
                }
            differences = {key: actual[key] - expected[key] for key in actual}
            checked.append({
                "report": report_path.name, "samples": len(rows), "metrics": actual,
                "max_abs_difference": max(abs(value) for value in differences.values()),
            })
    return checked


def main() -> int:
    """命令行入口；差异超过数值误差则返回非零。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    checked = verify(args.reference)
    print(json.dumps(checked, ensure_ascii=True, indent=2))
    return int(any(item["max_abs_difference"] > 1e-12 for item in checked))


if __name__ == "__main__":
    raise SystemExit(main())
