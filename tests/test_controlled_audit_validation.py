"""Regression tests for the known-truth audit validation experiment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.controlled_audit_validation import run


def test_known_truth_verdicts_are_recovered() -> None:
    _, summary = run(list(range(42, 50)), n=600, bound=0.02)
    assert summary["verdict_correct"].all()
    assert list(summary["audit_verdict"]) == ["retain", "ablate", "inconclusive"]
