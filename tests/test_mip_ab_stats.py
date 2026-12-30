"""scripts/mip_ab_stats.py: signs, senses, and the test's error rate."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mip_ab_stats import by_model, differences, summary  # noqa: E402


def row(arm, m, o, obj, bound, work=100.0, status="time_limit"):
    return dict(arm=arm, instance=m, order=o, status=status, objective=obj, bound=bound, nodes=1, seconds=1.0, work=work)


@pytest.mark.parametrize("sense", [1, -1])
def test_positive_favours_the_candidate(sense):
    rows = [row("a", "m", 0, sense * 120.0, sense * 50.0), row("b", "m", 0, sense * 100.0, sense * 75.0),
            row("a", "s", 0, sense * 5.0, sense * 5.0, 200.0, "optimal"), row("b", "s", 0, sense * 5.0, sense * 5.0, 100.0, "optimal"),
            row("a", "u", 0, None, sense * 1.0), row("b", "u", 0, sense * 9.0, sense * 9.0, 10.0, "optimal")]
    d = differences(rows, "a", "b")
    assert d["bound"]["m"] == pytest.approx([0.5]) and d["primal"]["m"] == pytest.approx([1 / 6])
    assert d["work"] == {"s": pytest.approx([np.log(2)])}
    assert d["solved"] == {"m": [0.0], "s": [0.0], "u": [1.0]} and d["primal"]["u"] == [1.0]


def test_only_common_orderings_pair():
    rows = [row("a", "m", 0, 2.0, 1.0), row("a", "m", 1, 2.0, 1.0), row("b", "m", 1, 1.5, 1.0)]
    assert len(differences(rows, "a", "b")["primal"]["m"]) == 1


def test_models_are_the_units():
    """Repeats of one lucky model prove nothing: under no effect, with model
    effects shared by its orderings, the test keeps its error rate."""
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(400):
        d = {str(m): list(rng.normal(rng.normal(0, 1), 0.2, 8)) for m in range(20)}
        hits += summary(d)["p"] < 0.05
    assert hits / 400 < 0.09
    d = {str(m): list(rng.normal(0.8, 1, 8)) for m in range(20)}
    s = summary(d)
    assert s["p"] < 0.01 and s["low"] > 0 and s["models"] == 20 and s["pairs"] == 160


def test_adjusted_p_values():
    t = by_model({"x": [1.0, 1.1, 0.9, 1.0], "y": [1.0, -1.0, 0.5, -0.4], "z": [0.0, 0.0]})
    assert [r[0] for r in t] == ["x", "y", "z"] and t[0][5] == pytest.approx(3 * t[0][4]) and t[2][4] == 1.0
