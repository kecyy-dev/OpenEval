"""固定评分基线与实际参考方法的独立验收，不调用模型。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.mapfin_regression import (
    EXPECTED,
    FIXTURE,
    ROOT,
    compare,
    score_reference,
    verify,
)


@pytest.mark.parametrize("line_ending", [b"\n", b"\r\n"], ids=["lf", "crlf"])
async def test_frozen_scoring_baseline_through_runner(tmp_path: Path, line_ending: bytes) -> None:
    fixture = tmp_path / FIXTURE.name
    fixture.write_bytes(FIXTURE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", line_ending))
    result = await verify(fixture, EXPECTED)
    assert result["passed"], result["differences"]
    assert result["samples"] == 62
    assert set(result["tasks"]) == {"AS", "SA", "TC", "QA", "TS"}
    assert not result["reference_executed"]
    assert len(result["error_cases"]) == 4
    assert all(case["passed"] for case in result["error_cases"])


def test_actual_reference_matches_frozen_baseline() -> None:
    reference = ROOT / "reference/MapFinBen"
    if not (reference / "main/src/tasks/mapfin.py").is_file():
        pytest.skip("只读参考项目未随 Git checkout 提供")
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))["reference"]
    assert compare(expected, score_reference(reference, fixture)) == []


def test_comparison_detects_missing_metrics_labels_and_nonfinite_scores() -> None:
    assert compare({"acc": 1}, {})[0]["path"] == "acc"
    assert compare({"label": "a"}, {"label": "b"})
    assert compare({"mcc": 0}, {"mcc": float("nan")})
    assert compare({"mcc": 0}, {"mcc": float("inf")})
    assert compare({"acc": 1}, {"acc": 1 + 1e-10})
    assert compare({"acc": 1}, {"acc": 1 + 1e-14}) == []


async def test_fixture_change_requires_explicit_baseline_refresh(tmp_path: Path) -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    fixture["cases"][0]["prediction"] = "changed"
    changed = tmp_path / "fixture.json"
    changed.write_text(json.dumps(fixture), encoding="utf-8")
    with pytest.raises(ValueError, match="不对应"):
        await verify(changed, EXPECTED)
