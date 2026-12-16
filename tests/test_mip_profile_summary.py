"""Regression checks for the serial profile export."""
import runpy
from pathlib import Path


def test_best_bound_and_variable_bound_violation_are_distinct():
    script = Path(__file__).resolve().parents[1] / "scripts" / "mip_profile_summary.py"
    summary = runpy.run_path(str(script))["summary"]
    record = dict(objective=100, bound=75, gap=.25, check=dict(feasible=True, bound=1e-10))
    row = summary(record, 80)
    assert row["bound"] == 75
    assert row["bound_violation"] == 1e-10
    assert row["absolute_gap"] == 25
    assert row["bound_rel_error"] == 5 / 80
