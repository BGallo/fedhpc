"""fedlp's general-model and MIP-facing interface: ranged rows, rows added
and removed after construction (cuts), basis save/restore and tableau rows,
each against Gurobi or a dense numpy computation."""
from __future__ import annotations

import random

import numpy as np
import pytest

gp = pytest.importorskip("gurobipy")
from gurobipy import GRB  # noqa: E402

from fedhpc.formulations import configure_env  # noqa: E402

try:
    from fedhpc import _fedlp
except ImportError:  # extension not built
    _fedlp = None

pytestmark = pytest.mark.skipif(_fedlp is None, reason="_fedlp extension not built")
configure_env()
INF = float("inf")
OPT = int(_fedlp.Status.OPTIMAL) if _fedlp else 0


def random_lp(rng, m, n, ranged=0.3):
    """A feasible bounded LP: rows lo <= A x <= hi around a known point."""
    A = np.zeros((m, n))
    for i in range(m):
        for j in rng.sample(range(n), max(1, n // 3)):
            A[i, j] = rng.uniform(-2, 3)
    x0 = np.array([rng.uniform(0, 2) for _ in range(n)])
    act = A @ x0
    lo, hi = np.empty(m), np.empty(m)
    for i in range(m):
        k = rng.random()
        if k < ranged:
            lo[i], hi[i] = act[i] - rng.uniform(0, 1), act[i] + rng.uniform(0, 1)
        elif k < 0.6:
            lo[i], hi[i] = -INF, act[i] + rng.uniform(0, 1)
        elif k < 0.85:
            lo[i], hi[i] = act[i] - rng.uniform(0, 1), INF
        else:
            lo[i] = hi[i] = act[i]
    c = np.array([rng.uniform(-1, 2) for _ in range(n)])
    ub = np.array([rng.choice([INF, x0[j] + rng.uniform(0.5, 2)]) for j in range(n)])
    return A, lo, hi, c, ub


def fedlp_of(A, lo, hi, c, ub):
    lp = _fedlp.Solver.ranged(lo.tolist(), hi.tolist())
    for j in range(A.shape[1]):
        nz = np.nonzero(A[:, j])[0]
        lp.add_column(float(c[j]), 0.0, float(ub[j]), nz.tolist(), A[nz, j].tolist())
    return lp


def gurobi_of(A, lo, hi, c, ub):
    from fedhpc import formulations
    g = gp.Model(env=formulations._shared_env)
    g.Params.OutputFlag = 0
    x = g.addMVar(A.shape[1], lb=0.0, ub=ub, obj=c)
    for i in range(A.shape[0]):
        if lo[i] == hi[i]:
            g.addConstr(A[i] @ x == lo[i])
        else:
            if np.isfinite(lo[i]):
                g.addConstr(A[i] @ x >= lo[i])
            if np.isfinite(hi[i]):
                g.addConstr(A[i] @ x <= hi[i])
    return g, x


def check_feasible(lp, A, lo, hi, ub, tol=1e-6):
    x = np.asarray(lp.x())
    act = A @ x
    assert np.all(x >= -tol) and np.all(x <= ub + tol)
    assert np.all(act >= lo - tol * (1 + np.abs(lo))) and np.all(act <= hi + tol * (1 + np.abs(hi)))


@pytest.mark.parametrize("seed", range(25))
def test_ranged_rows_match_gurobi(seed):
    rng = random.Random(seed)
    A, lo, hi, c, ub = random_lp(rng, rng.randint(3, 20), rng.randint(3, 30))
    lp = fedlp_of(A, lo, hi, c, ub)
    g, _ = gurobi_of(A, lo, hi, c, ub)
    g.optimize()
    st = lp.solve()
    if g.Status != GRB.OPTIMAL:
        assert st != OPT
        return
    assert st == OPT
    assert lp.objective == pytest.approx(g.ObjVal, abs=1e-6 * (1 + abs(g.ObjVal)))
    check_feasible(lp, A, lo, hi, ub)


@pytest.mark.parametrize("seed", range(20))
def test_cut_rounds_add_and_remove_rows(seed):
    """Rows appended after a solve (as cuts are) and removed again: every
    re-solve matches Gurobi on the same rows, keeps the basis (few pivots),
    and column ids stay put."""
    rng = random.Random(100 + seed)
    m, n = rng.randint(4, 15), rng.randint(5, 25)
    A, lo, hi, c, ub = random_lp(rng, m, n)
    ub = np.minimum(ub, 5.0)
    lp = fedlp_of(A, lo, hi, c, ub)
    assert lp.solve() == OPT
    rows_A, rows_lo, rows_hi = [A], [lo], [hi]
    for _round in range(4):
        # a few rows that cut off the current optimum (or nothing at all)
        x = np.asarray(lp.x())
        k = rng.randint(1, 3)
        C = np.zeros((k, n))
        for t in range(k):
            for j in rng.sample(range(n), max(1, n // 4)):
                C[t, j] = rng.uniform(-1, 2)
        a = C @ x
        clo = np.full(k, -INF)
        chi = a - np.array([rng.uniform(-0.2, 0.3) for _ in range(k)])
        start = [0]
        idx, val = [], []
        for t in range(k):
            nz = np.nonzero(C[t])[0]
            idx += nz.tolist()
            val += C[t, nz].tolist()
            start.append(len(idx))
        first = lp.add_rows(clo, chi, np.array(start), np.array(idx, dtype=np.int32), np.array(val))
        assert first == sum(len(r) for r in rows_lo)
        rows_A.append(C), rows_lo.append(clo), rows_hi.append(chi)
        AA, LL, HH = np.vstack(rows_A), np.concatenate(rows_lo), np.concatenate(rows_hi)
        assert lp.rows == AA.shape[0] and lp.cols == n
        g, _ = gurobi_of(AA, LL, HH, c, ub)
        g.optimize()
        lp.reset_stats()
        st = lp.solve()
        if g.Status != GRB.OPTIMAL:
            assert st != OPT
            return
        assert st == OPT, lp.stats()
        assert lp.objective == pytest.approx(g.ObjVal, abs=1e-6 * (1 + abs(g.ObjVal)))
        check_feasible(lp, AA, LL, HH, ub)
    # drop the cuts again: back to the original LP's optimum
    lp.remove_rows(list(range(m, lp.rows)))
    assert lp.rows == m
    g, _ = gurobi_of(A, lo, hi, c, ub)
    g.optimize()
    assert lp.solve() == OPT
    assert lp.objective == pytest.approx(g.ObjVal, abs=1e-6 * (1 + abs(g.ObjVal)))


@pytest.mark.parametrize("seed", range(10))
def test_basis_roundtrip_and_restore(seed):
    """get_basis / set_basis: restoring an optimal basis re-solves in zero
    pivots, after other solves moved the LP elsewhere."""
    rng = random.Random(200 + seed)
    A, lo, hi, c, ub = random_lp(rng, rng.randint(4, 15), rng.randint(5, 25))
    ub = np.minimum(ub, 5.0)   # bounded: an optimum exists
    lp = fedlp_of(A, lo, hi, c, ub)
    assert lp.solve() == OPT
    obj, (rs, cs) = lp.objective, lp.get_basis()
    for j in range(A.shape[1]):   # move it: tighten everything, re-solve
        lp.set_bounds(j, 0.0, float(min(ub[j], 0.5)))
    lp.solve()
    for j in range(A.shape[1]):
        lp.set_bounds(j, 0.0, float(ub[j]))
    assert lp.set_basis(rs, cs)
    lp.reset_stats()
    assert lp.solve() == OPT
    assert lp.stats()["iterations"] == 0
    assert lp.objective == pytest.approx(obj, abs=1e-9 * (1 + abs(obj)))


@pytest.mark.parametrize("seed", range(10))
def test_tableau_rows_equal_dense_inverse(seed):
    """tableau_row(i) is row i of B^-1 [A sigma I] over the nonbasic
    columns, B the basic columns of [A sigma I] (sigma_r = -1 for >= rows)."""
    rng = random.Random(300 + seed)
    m, n = rng.randint(3, 12), rng.randint(4, 20)
    A, lo, hi, c, ub = random_lp(rng, m, n)
    ub = np.minimum(ub, 5.0)
    lp = fedlp_of(A, lo, hi, c, ub)
    assert lp.solve() == OPT
    sigma = np.array([-1.0 if (np.isfinite(lo[r]) and not np.isfinite(hi[r])) else 1.0 for r in range(m)])
    full = np.hstack([np.diag(sigma), A])           # logicals first, as fedlp

    def col(code):
        return code + m if code >= 0 else -1 - code

    heads = lp.basic_heads()
    B = full[:, [col(h) for h in heads]]
    Binv = np.linalg.inv(B)
    rs, cs = lp.get_basis()
    status = np.concatenate([rs, cs])
    for i in range(m):
        ids, vals = lp.tableau_row(i)
        got = {col(k): v for k, v in zip(ids, vals)}
        want = Binv[i] @ full
        for j in range(m + n):
            if status[j] == 0:
                continue
            assert got.get(j, 0.0) == pytest.approx(want[j], abs=1e-8 * (1 + abs(want[j])))



def _tree_replay(rng, lp, A, lo, hi, c, ub, steps=40):
    """A branch-and-bound replay on lp: from a stored basis, tighten one
    column's bounds (chosen by rng alone, so every configuration solves the
    same LPs), solve, then keep the child (a dive) or restore. Each child's
    status and objective are checked against a fresh solver's."""
    n = A.shape[1]
    lb_now, ub_now = np.zeros(n), np.array(ub, dtype=float)
    assert lp.solve() == OPT
    saved = [lp.get_basis()]
    updated = 0
    for _ in range(steps):
        j = rng.randrange(n)
        cut = rng.uniform(0.0, 2.0)
        if rng.random() < 0.5:
            new = (lb_now[j], max(lb_now[j], min(ub_now[j], cut)))
        else:
            new = (min(ub_now[j], max(lb_now[j], cut)), ub_now[j])
        old = (lb_now[j], ub_now[j])
        lp.set_bounds(j, *new)
        before = lp.stats()["warm_updated"]
        assert lp.set_basis(*saved[rng.randrange(len(saved))])
        updated += lp.stats()["warm_updated"] - before
        st = lp.solve()
        ref = fedlp_of(A, lo, hi, c, ub)
        ref.options.warm_max_updates, ref.options.residual_tol = 0, 0.0
        for k in range(n):
            ref.set_bounds(k, float(lb_now[k]), float(ub_now[k]))
        ref.set_bounds(j, *new)
        assert st == ref.solve()
        if st == OPT:
            assert lp.objective == pytest.approx(ref.objective, abs=1e-7 * (1 + abs(ref.objective)))
        if st == OPT and rng.random() < 0.6:
            lb_now[j], ub_now[j] = new
            saved.append(lp.get_basis())
        else:
            lp.set_bounds(j, *old)
    return updated


@pytest.mark.parametrize("factor", [1, 2, 3], ids=["dense", "pfi", "lu"])
@pytest.mark.parametrize("seed", range(12))
def test_warm_start_by_updates_and_residual_confirmation(seed, factor):
    """Restoring bases by factor updates (warm_max_updates) and confirming
    solves on the updated factor (residual_tol) give, along a
    branch-and-bound replay, the statuses and objectives of a solver built
    afresh for each LP; most restores go by updates. And an optimal basis
    restored after a short excursion re-solves in 0 pivots."""
    rng = random.Random(900 + seed)
    m, n = rng.randint(5, 30), rng.randint(8, 40)
    A, lo, hi, c, ub = random_lp(rng, m, n)
    ub = np.minimum(ub, 6.0)
    lp = fedlp_of(A, lo, hi, c, ub)
    lp.options.factor = factor
    lp.reset_stats()
    assert _tree_replay(random.Random(seed), lp, A, lo, hi, c, ub) > 0
    lp = fedlp_of(A, lo, hi, c, ub)
    lp.options.factor = factor
    assert lp.solve() == OPT
    obj, (rs, cs) = lp.objective, lp.get_basis()
    j = int(np.argmax(lp.x()))
    lp.set_bounds(j, 0.0, float(np.floor(lp.x()[j] * 0.5)))
    lp.solve()
    lp.set_bounds(j, 0.0, float(ub[j]))
    assert lp.set_basis(rs, cs)
    lp.reset_stats()
    assert lp.solve() == OPT
    assert lp.stats()["iterations"] == 0
    assert lp.objective == pytest.approx(obj, abs=1e-9 * (1 + abs(obj)))


def _badly_scaled(rng, m, n):
    """random_lp with rows and columns multiplied by factors over 1e-3..1e3:
    the same LP up to scaling, coefficients over six orders of magnitude."""
    A, lo, hi, c, ub = random_lp(rng, m, n)
    r = np.array([10.0 ** rng.uniform(-3, 3) for _ in range(m)])
    s = np.array([10.0 ** rng.uniform(-3, 3) for _ in range(n)])
    # x = s * x'': column j of A times s_j, bounds and cost follow
    return (r[:, None] * A * s[None, :], lo * r, hi * r, c * s, ub / s)


@pytest.mark.parametrize("factor", [1, 3], ids=["dense", "lu"])
@pytest.mark.parametrize("seed", range(15))
def test_scaling_keeps_every_value_in_model_units(seed, factor):
    """Options.scale = 1 on a badly scaled LP: the objective of Gurobi, and
    x, logicals, duals, reduced costs and tableau rows in model units (the
    optimality certificate of the unscaled LP, the tableau against a dense
    inverse); appended rows and an exported model keep them."""
    rng = random.Random(1100 + seed)
    m, n = rng.randint(4, 14), rng.randint(5, 24)
    A, lo, hi, c, ub = _badly_scaled(rng, m, n)
    ub = np.minimum(ub, 1e4)
    lp = fedlp_of(A, lo, hi, c, ub)
    lp.options.factor, lp.options.scale = factor, 1
    assert lp.solve() == OPT
    assert lp.scaled()
    g, x = gurobi_of(A, lo, hi, c, ub)
    g.optimize()
    assert lp.objective == pytest.approx(g.ObjVal, rel=1e-7, abs=1e-7)
    xs = lp.x()
    act = A @ xs
    tol = 1e-6
    assert np.all(act >= lo - tol * (1 + np.abs(lo))) and np.all(act <= hi + tol * (1 + np.abs(hi)))
    # reduced costs: d = c - A'y, with the signs of optimality at the bounds
    y, d = lp.duals(), lp.reduced_costs()
    np.testing.assert_allclose(d, c - A.T @ y, atol=1e-6 * (1 + np.abs(c).max()))
    rs, cs = lp.get_basis()
    for j in range(n):
        if cs[j] == 1:
            assert d[j] >= -1e-6 * (1 + abs(c[j]))
        elif cs[j] == 2:
            assert d[j] <= 1e-6 * (1 + abs(c[j]))
    # the tableau in model units against B^-1 [A sigma I]
    sigma = np.array([-1.0 if (np.isfinite(lo[r]) and not np.isfinite(hi[r])) else 1.0 for r in range(m)])
    full = np.hstack([np.diag(sigma), A])

    def col(code):
        return code + m if code >= 0 else -1 - code

    heads = lp.basic_heads()
    Binv = np.linalg.inv(full[:, [col(h) for h in heads]])
    status = np.concatenate([rs, cs])
    for i in range(m):
        ids, vals = lp.tableau_row(i)
        got = {col(k): v for k, v in zip(ids, vals)}
        want = Binv[i] @ full
        for j in range(m + n):
            if status[j] != 0:
                assert got.get(j, 0.0) == pytest.approx(want[j], rel=1e-6, abs=1e-8 * (1 + np.abs(want).max()))
    # a row appended after scaling: x_0 + x_1 <= half their current sum
    k = min(2, n)
    cut = float(xs[:k].sum()) * 0.5
    lp.add_rows(np.array([-INF]), np.array([cut]), np.array([0, k], dtype=np.int32),
                np.arange(k, dtype=np.int32), np.ones(k))
    g.addConstr(x[:k].sum() <= cut)
    g.optimize()
    st = lp.solve()
    if g.Status != GRB.OPTIMAL:   # the row may cut off every point
        assert st == int(_fedlp.Status.INFEASIBLE)
        return
    assert st == OPT
    assert lp.x()[:k].sum() <= cut + 1e-6 * (1 + abs(cut))
    assert lp.objective == pytest.approx(g.ObjVal, rel=1e-7, abs=1e-7)
    # the export is unscaled: rebuilt with the basis, optimal at once
    T = _fedlp.Solver.from_model(lp.export_model())
    T.options.factor, T.options.scale = factor, 1
    assert T.set_basis(*lp.get_basis())
    T.reset_stats()
    assert T.solve() == OPT
    assert T.objective == pytest.approx(lp.objective, rel=1e-9, abs=1e-9)
    d = lp.export_model()
    np.testing.assert_allclose(d["row_lo"][:m], lo, rtol=1e-15)
    np.testing.assert_allclose(d["obj"], c, rtol=1e-15)


@pytest.mark.parametrize("seed", range(10))
def test_scaling_off_unless_asked_or_wide(seed):
    """Unset (the default) and 0 never scale; 1 leaves a matrix within
    scale_min_ratio alone (fedlp's own masters keep their numbers)."""
    rng = random.Random(1300 + seed)
    A, lo, hi, c, ub = random_lp(rng, rng.randint(4, 10), rng.randint(5, 15))
    A = np.sign(A) * np.ceil(np.abs(A))   # entries +-1..3: within the ratio
    ub = np.minimum(ub, 5.0)
    for scale in (-1, 0, 1):
        lp = fedlp_of(A, lo, hi, c, ub)
        lp.options.scale = scale
        lp.solve()
        assert not lp.scaled()
    A, lo, hi, c, ub = _badly_scaled(rng, 6, 8)
    lp = fedlp_of(A, lo, hi, c, np.minimum(ub, 1e4))
    lp.solve()
    assert not lp.scaled()   # unset
    lp = fedlp_of(A, lo, hi, c, np.minimum(ub, 1e4))
    lp.options.scale = 1
    lp.solve()
    assert lp.scaled()


def arc_flow_lp(rng, nodes, k, extra_arcs, demands):
    """A DAG flow LP like an arc-flow model: k units from node 0 to the last
    node, inflow - outflow rows (equalities), a zero-cost chain i -> i+1 and
    random forward arcs with costs, plus demand rows (>= 1) over arcs."""
    arcs = [(i, i + 1, 0.0, float(k)) for i in range(nodes - 1)]
    for _ in range(extra_arcs):
        a, b = sorted(rng.sample(range(nodes), 2))
        arcs.append((a, b, float(rng.randint(1, 50)), float(rng.choice([1, 2]))))
    n = len(arcs)
    m = nodes + demands
    A = np.zeros((m, n))
    for j, (a, b, _c, _u) in enumerate(arcs):
        A[b, j], A[a, j] = 1.0, -1.0
    lo, hi = np.zeros(m), np.zeros(m)
    lo[0] = hi[0] = -k
    lo[nodes - 1] = hi[nodes - 1] = k
    for d in range(demands):
        for j in rng.sample(range(nodes - 1, n), 3):
            A[nodes + d, j] = 1.0
        lo[nodes + d], hi[nodes + d] = 1.0, INF
    c = np.array([a[2] for a in arcs])
    ub = np.array([a[3] for a in arcs])
    return A, lo, hi, c, ub


def _solve_dense(A, lo, hi, c, lb, ub, **opts):
    S = _fedlp.Solver.ranged(list(lo), list(hi))
    for k, v in dict(threads=1, **opts).items():
        setattr(S.options, k, v)
    for j in range(A.shape[1]):
        nz = np.nonzero(A[:, j])[0]
        S.add_column(float(c[j]), float(lb[j]), float(ub[j]), list(map(int, nz)), list(A[nz, j]))
    st = S.solve()
    return st, S.objective, S.stats()


@pytest.mark.parametrize("seed", range(30))
def test_network_crash_same_optimum(seed):
    """The shortest-path-tree crash (network LPs) starts the dual from a
    dual-feasible tree basis: same optimum as the slack start, and it fires
    on arc-flow-like LPs."""
    rng = random.Random(9300 + seed)
    k = rng.randint(1, 4)
    A, lo, hi, c, ub = arc_flow_lp(rng, rng.randint(70, 120), k, rng.randint(150, 400), rng.randint(0, k))
    lb = np.zeros(A.shape[1])
    s0, o0, _ = _solve_dense(A, lo, hi, c, lb, ub, network_crash=False, scale=seed % 2)
    s1, o1, st1 = _solve_dense(A, lo, hi, c, lb, ub, network_crash=True, scale=seed % 2)
    assert s0 == s1
    if s0 == OPT:
        assert o1 == pytest.approx(o0, rel=1e-9, abs=1e-7)
    assert st1["network_crashes"] == 1
