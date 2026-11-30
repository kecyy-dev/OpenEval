"""对拍：把 scoring 的语料级指标与 sklearn 逐一比对。

只在开发期跑一次（sklearn 不是 evaluator 的依赖）。用法：

    uv run --with scikit-learn python tools/verify_corpus_metrics.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path("apps/evaluator/src").resolve()))

from evaluator.scoring import MISSING_LABEL, macro_f1, mcc, weighted_f1  # noqa: E402
from sklearn.metrics import f1_score, matthews_corrcoef  # noqa: E402

TRIALS = 300
LABELS = ["a", "b", "c", "d", MISSING_LABEL]


def main() -> int:
    rng = random.Random(1234)
    worst = {"weighted_f1": 0.0, "macro_f1": 0.0, "mcc": 0.0}
    for _ in range(TRIALS):
        size = rng.randint(4, 60)
        # 标签数在 2~5 之间浮动，含 missing；故意让部分样本无 gold，
        # 与真实数据里「没推导出 choices」的样本一致。
        categories = rng.sample(LABELS, rng.randint(2, len(LABELS)))
        pairs = []
        for _ in range(size):
            gold = rng.choice(categories[:-1])
            if rng.random() < 0.05:
                continue
            pred = gold if rng.random() < 0.6 else rng.choice(categories)
            pairs.append((pred, gold))
        if not pairs:
            continue
        y_pred = [p for p, _ in pairs]
        y_true = [g for _, g in pairs]
        labels = sorted(set(y_true))
        worst["weighted_f1"] = max(
            worst["weighted_f1"],
            abs(f1_score(y_true, y_pred, average="weighted", labels=labels) - weighted_f1(pairs)),
        )
        worst["macro_f1"] = max(
            worst["macro_f1"],
            abs(f1_score(y_true, y_pred, average="macro", labels=labels) - macro_f1(pairs)),
        )
        worst["mcc"] = max(worst["mcc"], abs(matthews_corrcoef(y_true, y_pred) - mcc(pairs)))

    print(f"随机用例 {TRIALS} 组，与 sklearn 的最大绝对偏差：")
    ok = True
    for name, delta in worst.items():
        flag = "OK" if delta < 1e-9 else "不一致"
        ok = ok and delta < 1e-9
        print(f"  {name:<12} {delta:.3e}  {flag}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
