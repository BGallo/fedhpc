"""pareto.parallel_epsilon_frontier's box bookkeeping, without a solver: the
schedules are a table of points, a solve picks any optimal one, and the
solves in flight finish in random order. Boxes share their end points, so an
end can move while a solve of the neighbouring box is under way."""
import math
import random

import pytest

from fedhpc import pareto
from fedhpc.model import Solution


class TablePool:
    """_SolvePool's interface over a list of (f1, f2) points."""

    def __init__(self, points, rng, lie=None):
        self.points, self.rng, self.lie, self.jobs = points, rng, lie, []

    def __len__(self):
        return len(self.jobs)

    def submit(self, args, tag):
        self.jobs.append((args, tag))

    def shutdown(self):
        pass

    def wait(self):
        done = []
        for _ in range(self.rng.randint(1, len(self.jobs))):
            (obj, second, capped, cap, _seeds), tag = self.jobs.pop(self.rng.randrange(len(self.jobs)))
            i = 0 if obj == "f1" else 1
            pts = [p for p in self.points if cap is None or p[1 - i] <= cap + 1e-9]
            assert capped in (None, "f2" if i == 0 else "f1") and pts
            best = min(p[i] for p in pts)
            ties = [p for p in pts if p[i] == best]
            pt = min(ties, key=lambda p: p[1 - i]) if second else self.rng.choice(ties)
            if self.lie and not second:
                pt = self.lie(pt)
            done.append((tag, (Solution(status="optimal", objective=None, f1=float(pt[0]), f2=float(pt[1]),
                                        assignment={}, completion={}), self.rng.random())))
        return done


def _search(monkeypatch, points, seed, direction, n_workers, lie=None):
    monkeypatch.setattr(pareto, "_SolvePool", lambda *a, **k: TablePool(points, random.Random(seed), lie))
    monkeypatch.setattr(pareto, "objective_step", lambda inst, which: 1.0)
    monkeypatch.setattr(pareto, "grid_floor", lambda inst, which, v: float(math.floor(v + 1e-6)))
    st, seen = {}, []
    front = pareto.parallel_epsilon_frontier(None, n_workers, direction=direction, stats=st,
                                             on_point=lambda s: seen.append((s.f1, s.f2)))
    return [(s.f1, s.f2) for s in front], seen, st


def _table(rng):
    n, hi = rng.randint(1, 40), rng.choice([6, 15, 40])
    return [(rng.randint(0, hi), rng.randint(0, hi)) for _ in range(n)]


def _front(points):
    return sorted((float(a), float(s)) for a, s in set(points)
                  if not any((x <= a and y <= s) and (x, y) != (a, s) for x, y in points))


@pytest.mark.parametrize("n_workers", [1, 2, 3, 8])
@pytest.mark.parametrize("direction", ["adaptive", "f1", "f2", "random"])
def test_exact_front_in_any_completion_order(monkeypatch, direction, n_workers):
    for seed in range(1000):
        points = _table(random.Random(seed))
        front, seen, st = _search(monkeypatch, points, seed, direction, n_workers)
        want = _front(points)
        assert sorted(front) == want, seed
        assert sorted(seen) == want, seed          # each point announced once, and only Pareto points
        assert st.get("open_boxes", 0) == 0 and st["n_unresolved"] == 0
        # (two anchors; then a bounded number of solves a point)
        assert st["n_solves"] <= 2 + 6 * len(want) + 4 * n_workers, seed


@pytest.mark.parametrize("direction", ["f1", "f2"])
def test_a_wrong_solve_is_still_caught(monkeypatch, direction):
    """A solver answer below a proven optimum raises."""
    points = [(k, 40 - 2 * k) for k in range(20)]
    lie = (lambda p: (-5, p[1])) if direction == "f1" else (lambda p: (p[0], -5))
    with pytest.raises(RuntimeError, match="contradicts"):
        _search(monkeypatch, points, 0, direction, 2, lie)
