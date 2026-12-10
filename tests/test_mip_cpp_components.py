"""The C++ components of fedmip (src/fedhpc/_ext/mip) against their Python
references: the same results on random problems (the interval-block
detection and network form, the LP relaxation, Gomory, cover, c-MIR and
clique cuts, the cut pool, implied integers, cliques), and validity by
enumeration for the separators (no cut removes an integer point)."""
from __future__ import annotations

import random

import numpy as np
import pytest
import scipy.sparse as sp

from test_mip_components import fixed_charge, integer_points, packing_ip, random_ip
from test_mip_reformulate import NET, ti_problem

from fedhpc.mip._native import _fedlp, _fedmip
from fedhpc.mip.problem import INF, MipProblem

pytestmark = pytest.mark.skipif(_fedmip is None or not hasattr(_fedmip, "LpRelaxation") or _fedlp is None,
                                reason="_fedmip / _fedlp not built")


def cpp(P):
    from fedhpc.mip._native import model
    return model(P)


def same_cuts(a, b, atol=1e-9):
    """Python Cut objects a against C++ tuples b: the same cuts in order."""
    assert len(a) == len(b), (len(a), len(b))
    for ca, (cols, coef, rhs, _origin, _rank) in zip(a, b):
        oa, ob = np.argsort(ca.cols, kind="stable"), np.argsort(cols, kind="stable")
        np.testing.assert_array_equal(np.asarray(ca.cols)[oa], cols[ob])
        np.testing.assert_allclose(np.asarray(ca.coef)[oa], coef[ob], atol=atol, rtol=1e-9)
        assert rhs == pytest.approx(ca.rhs, abs=atol, rel=1e-9)


def valid(cuts, pts, x=None):
    for cols, coef, rhs, origin, _rank in cuts:
        for pt in pts:
            assert coef @ pt[cols] >= rhs - 1e-7, (origin, cols, coef, rhs)
        if x is not None:
            assert rhs - coef @ x[cols] > 0, origin


# ------------------------------------------------------------ reformulation
@pytest.mark.parametrize("seed", range(20))
def test_interval_blocks_and_network_form_match(seed):
    from fedhpc.mip.reformulate import detect_interval_blocks, network_form
    rng = random.Random(4100 + seed)
    nj = rng.randint(2, 6)
    P, _ = ti_problem(rng, nj, rng.randint(8, 20), rng.randint(1, 3), side_rows=rng.randint(0, 2),
                      coef=rng.choice([1.0, 2.0]))
    for kw in (NET, {}, dict(min_len=3, max_ratio=0.9, link_share=0.3)):
        a = detect_interval_blocks(P, **kw)
        blocks, before, after = _fedmip.detect_interval_blocks(cpp(P), **kw)
        assert [tuple(b) for b in blocks] == [tuple(b) for b in a.blocks]
        assert (before, after) == (a.nnz_before, a.nnz_after)
        if not a.blocks:
            continue
        N = network_form(P, a)
        d = _fedmip.network_form(cpp(P), a.blocks)
        B = sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=(P.m, P.n))
        assert (abs(B - N.A) > 0).nnz == 0
        np.testing.assert_array_equal(d["row_lo"], N.row_lo)
        np.testing.assert_array_equal(d["row_hi"], N.row_hi)
        np.testing.assert_array_equal(d["slack_row"], N.slack_row)
        np.testing.assert_array_equal(d["slack_ub"], N.slack_ub)
        np.testing.assert_array_equal(d["block_row"].astype(bool), N.block_row)


# ---------------------------------------------------------------- the LP
def _free_mixed(rng):
    P, _ = random_ip(rng, rng.randint(2, 9), rng.randint(2, 10), box=rng.choice([2, 4]), mixed=True)
    Q = P.copy()
    free = rng.sample(range(P.n), max(1, P.n // 4))
    Q.lb[free], Q.ub[free] = -INF, INF
    return Q


@pytest.mark.parametrize("seed", range(30))
def test_lp_relaxation_matches_python(seed):
    """Built the same way, the two relaxations are the same fedlp model:
    the same objective and point, before and after cuts and bound changes."""
    from fedhpc.mip.lp import OPTIMAL, LpRelaxation
    rng = random.Random(5200 + seed)
    if seed % 3 == 0:
        P, _ = ti_problem(rng, rng.randint(2, 5), rng.randint(8, 16), 2, side_rows=1)
        net = NET
    else:
        P, net = _free_mixed(rng), True
    a = LpRelaxation(P, network=net)
    b = _fedmip.LpRelaxation(cpp(P), {}, True, net if isinstance(net, dict) else {})
    assert b.network == (a.net is not None)
    assert b.rows == a.rows and b.cols == a.lp.cols
    sa, sb = a.solve(), b.solve()
    assert sa == sb
    if sa != OPTIMAL:
        return
    assert b.objective == a.objective
    np.testing.assert_array_equal(b.x(), a.x())
    # tighter bounds on some columns, then a row
    lb, ub = P.lb.copy(), P.ub.copy()
    for j in rng.sample(range(P.n), max(1, P.n // 3)):
        if np.isfinite(ub[j]) and ub[j] > lb[j]:
            ub[j] = max(lb[j], ub[j] - 1)
    a.set_bounds(lb, ub)
    b.set_bounds(lb, ub)
    cols = np.array(sorted(rng.sample(range(P.n), min(3, P.n))))
    coef = np.ones(len(cols))
    a.add_rows([(cols, coef, -INF, 3.0)])
    b.add_rows([(cols, coef, -INF, 3.0)])
    sa, sb = a.solve(), b.solve()
    assert sa == sb
    if sa == OPTIMAL:
        assert b.objective == a.objective
        np.testing.assert_array_equal(b.x(), a.x())


# ---------------------------------------------------------------- Gomory
@pytest.mark.parametrize("seed", range(60))
def test_gomory_matches_python_and_is_valid(seed):
    from fedhpc.mip.cuts import CutParams, gomory_cuts, implied_integers
    from fedhpc.mip.lp import OPTIMAL, LpRelaxation
    rng = random.Random(900 + seed)
    if seed % 4 == 3:
        P, _ = ti_problem(rng, rng.randint(2, 4), rng.randint(8, 12), 1, side_rows=1)
        net = NET
    else:
        P, _ = random_ip(rng, rng.randint(2, 5), rng.randint(3, 8), box=1 if seed % 2 else 3)
        net = True
    pts = list(integer_points(P)) if P.n <= 12 else []
    par = CutParams(min_efficacy=1e-7, gomory_max_support=1.0)
    pard = dict(min_efficacy=1e-7, gomory_max_support=1.0)
    impint = implied_integers(P)
    a = LpRelaxation(P, network=net)
    b = _fedmip.LpRelaxation(cpp(P), {}, True, net if isinstance(net, dict) else {})
    for _round in range(4):
        if a.solve() != OPTIMAL:
            assert b.solve() == a.status
            break
        assert b.solve() == OPTIMAL
        x = a.x()
        ca = gomory_cuts(a, P, x, par, impint)
        cb = b.gomory_cuts(cpp(P), impint.astype(np.int8), pard)
        same_cuts(ca, cb)
        valid(cb, pts, x)
        if not ca:
            break
        rows = a.add_rows([(c.cols, c.coef, c.rhs, INF) for c in ca])
        for r, c in zip(rows, ca):
            a.cut_rank[r] = c.rank
        b.add_rows([(cols, coef, rhs, INF, rank) for cols, coef, rhs, _o, rank in cb])
        assert [c.rank for c in ca] == [t[4] for t in cb]


# ------------------------------------------------------------ cover, c-MIR
@pytest.mark.parametrize("seed", range(60))
def test_cover_matches_python(seed):
    from fedhpc.mip.cuts import CutParams, cover_cuts
    from fedhpc.mip.lp import OPTIMAL, LpRelaxation
    rng = random.Random(9700 + seed)
    P = packing_ip(rng, rng.randint(5, 9), rng.randint(3, 7)) if seed % 2 else \
        random_ip(rng, rng.randint(2, 5), rng.randint(3, 8), box=1)[0]
    pts = list(integer_points(P))
    lp = LpRelaxation(P)
    if lp.solve() != OPTIMAL:
        return
    x = lp.x()
    ca = cover_cuts(P, x, P.lb, P.ub, CutParams(min_efficacy=1e-7))
    cb = _fedmip.cover_cuts(cpp(P), x, P.lb, P.ub, dict(min_efficacy=1e-7))
    same_cuts(ca, cb)
    valid(cb, pts, x)


@pytest.mark.parametrize("seed", range(60))
def test_cmir_valid_and_close_to_python(seed):
    """c-MIR: every C++ cut is valid and violated; against Python the same
    number of cuts (the aggregation's ties break by column there and by set
    order in Python, so the cuts themselves may differ on ties)."""
    from fedhpc.mip.cuts import CutParams, cmir_cuts, variable_bounds
    from fedhpc.mip.lp import OPTIMAL, LpRelaxation
    rng = random.Random(1500 + seed)
    if seed % 3 == 0:
        P = fixed_charge(rng, rng.randint(3, 5))
        pts = None
    else:
        P, _ = random_ip(rng, rng.randint(2, 5), rng.randint(3, 7), box=rng.choice([2, 3]))
        pts = list(integer_points(P))
    lp = LpRelaxation(P)
    if lp.solve() != OPTIMAL:
        return
    x = lp.x()
    par = CutParams(min_efficacy=1e-7)
    ca = cmir_cuts(P, x, P.lb, P.ub, par, vb=variable_bounds(P))
    cb = _fedmip.cmir_cuts(cpp(P), x, P.lb, P.ub, dict(min_efficacy=1e-7), True)
    assert len(ca) == len(cb)
    if pts is not None:
        valid(cb, pts, x)
    for c in cb:
        assert c[2] - c[1] @ x[c[0]] > 0


@pytest.mark.parametrize("seed", range(120))
def test_cuts_valid_with_fractional_sides(seed):
    """Rows with integral coefficients over integers and a fractional side
    (cut rows are such): the row activity is an integer variable, and the
    cut generator complementing it at an unrounded side treated values in
    0.43 + Z as integers - tableau cuts that cut off neos-3004026-krka's
    optimum. Every c-MIR and tableau cut must hold at every integer point."""
    from fedhpc.mip.lp import OPTIMAL, LpRelaxation
    rng = random.Random(7100 + seed)
    P, _ = random_ip(rng, rng.randint(2, 5), rng.randint(3, 6), box=rng.choice([2, 3]))
    # the same integer points: each finite side moved outward by a fraction
    for i in range(P.m):
        f = rng.choice([0.25, 0.4, 0.5714285714, 0.8])
        if np.isfinite(P.row_lo[i]):
            P.row_lo[i] -= f
        if np.isfinite(P.row_hi[i]):
            P.row_hi[i] += f
    pts = list(integer_points(P))
    lp = LpRelaxation(P)
    if lp.solve() != OPTIMAL:
        return
    x = lp.x()
    for use_vb in (True, False):
        cb = _fedmip.cmir_cuts(cpp(P), x, P.lb, P.ub, dict(min_efficacy=1e-7), use_vb)
        valid(cb, pts, x)
    # tableau cuts: every nonbasic logical's row activity enters the base row
    M = cpp(P)
    tl = _fedmip.LpRelaxation(M, {"threads": 1}, False)
    tl.set_bounds(P.lb, P.ub)
    if tl.solve(0, 10.0) != 0:
        return
    valid(tl.tableau_cuts(M, np.asarray(P.integer, np.int8), P.lb, P.ub), pts)


@pytest.mark.parametrize("seed", range(40))
def test_cmir_on_fixed_charge_valid(seed):
    """c-MIR with variable bounds on fixed-charge flows: valid for every
    feasible (binary, flow) point found by enumerating the binaries."""
    from fedhpc.mip.lp import OPTIMAL, LpRelaxation
    from fedhpc.mip.cuts import cmir_cuts, CutParams, variable_bounds
    rng = random.Random(2600 + seed)
    P = fixed_charge(rng, rng.randint(3, 6))
    lp = LpRelaxation(P)
    if lp.solve() != OPTIMAL:
        return
    x = lp.x()
    cb = _fedmip.cmir_cuts(cpp(P), x, P.lb, P.ub, dict(min_efficacy=1e-7), True)
    ca = cmir_cuts(P, x, P.lb, P.ub, CutParams(min_efficacy=1e-7), vb=variable_bounds(P))
    assert len(ca) == len(cb)
    # validity: the flows are continuous; check against the LP over each binary pattern
    import itertools
    from fedhpc.mip.problem import MipProblem as MP
    ii = np.nonzero(P.integer)[0]
    for pat in itertools.product(*[range(int(P.lb[j]), int(P.ub[j]) + 1) for j in ii]):
        Q = P.copy()
        Q.lb[ii] = Q.ub[ii] = pat
        for cols, coef, rhs, _o, _r in cb:
            # min coef'x over Q's LP must be >= rhs (or Q infeasible)
            q = MP(Q.A, Q.row_lo, Q.row_hi, Q.lb, Q.ub, np.zeros(P.n), np.zeros(P.n, bool))
            c = np.zeros(P.n)
            c[cols] = coef
            q.c = c
            lq = LpRelaxation(q)
            if lq.solve() == OPTIMAL:
                assert lq.objective >= rhs - 1e-7


# ----------------------------------------------------- implied ints, pool
@pytest.mark.parametrize("seed", range(20))
def test_implied_integers_match(seed):
    from fedhpc.mip.cuts import implied_integers
    rng = random.Random(3300 + seed)
    P, _ = random_ip(rng, rng.randint(3, 8), rng.randint(4, 10), mixed=True)
    # unit continuous columns in integral equality rows
    A = P.A.tolil()
    lo, hi = P.row_lo.copy(), P.row_hi.copy()
    cont = np.nonzero(~P.integer)[0]
    for i in range(min(len(cont), P.m)):
        A[i, int(cont[i])] = 1.0
        lo[i] = hi[i] = float(rng.randint(0, 5))
    Q = MipProblem(A.tocsr(), lo, hi, P.lb, P.ub, P.c, P.integer)
    np.testing.assert_array_equal(_fedmip.implied_integers(cpp(Q)).astype(bool), implied_integers(Q))


@pytest.mark.parametrize("seed", range(30))
def test_pool_selects_like_python(seed):
    from fedhpc.mip.cuts import CutParams, CutPool, Cut
    rng = np.random.default_rng(seed)
    n = 8
    x = rng.random(n)
    cuts = []
    for _ in range(25):
        k = int(rng.integers(1, n))
        cols = np.sort(rng.choice(n, k, replace=False))
        coef = np.round(rng.normal(size=k), 1)
        coef[coef == 0] = 1.0
        rhs = float(coef @ x[cols] + rng.random() * 0.5)
        cuts.append(Cut(cols, coef, rhs))
        if rng.random() < 0.3:   # a near-parallel twin
            cuts.append(Cut(cols, coef * 2.0, 2 * rhs))
    want = [id(c) for c in CutPool(CutParams()).select(cuts, x, 10)]
    got = _fedmip.select_cuts([(c.cols, c.coef, c.rhs) for c in cuts], x, 10)
    assert [id(cuts[k]) for k in got] == want


# ------------------------------------------------------------------ cliques
@pytest.mark.parametrize("seed", range(60))
def test_cliques_match_python(seed):
    from fedhpc.mip.cliques import CliqueTable, probe_cliques, row_cliques
    from fedhpc.mip.propagate import Propagator
    rng = random.Random(9500 + seed)
    P = packing_ip(rng, rng.randint(4, 8), rng.randint(2, 6))
    t = CliqueTable(P.n)
    nr = row_cliques(P, P.lb, P.ub, t)
    npb = probe_cliques(P, Propagator(P), P.lb, P.ub, t)
    got, nr2, np2 = _fedmip.cliques(cpp(P), P.lb, P.ub, 1_000_000)
    assert (nr2, np2) == (nr, npb)
    assert len(got) == t.size
    for (lits, is_row), c, r in zip(got, t.cliques, t.from_row):
        np.testing.assert_array_equal(lits, c)
        assert is_row == r


@pytest.mark.parametrize("seed", range(60))
def test_clique_cuts_match_python(seed):
    from fedhpc.mip.cliques import CliqueTable, clique_cuts, probe_cliques, row_cliques
    from fedhpc.mip.cuts import CutParams
    from fedhpc.mip.lp import OPTIMAL, LpRelaxation
    from fedhpc.mip.propagate import Propagator
    rng = random.Random(9700 + seed)
    P = packing_ip(rng, rng.randint(5, 9), rng.randint(3, 7))
    pts = list(integer_points(P))
    t = CliqueTable(P.n)
    row_cliques(P, P.lb, P.ub, t)
    probe_cliques(P, Propagator(P), P.lb, P.ub, t)
    table = [(c, r) for c, r in zip(t.cliques, t.from_row)]
    lp = LpRelaxation(P)
    for _round in range(3):
        if lp.solve() != OPTIMAL:
            break
        x = lp.x()
        ca = clique_cuts(t, x, P.lb, P.ub, CutParams(min_efficacy=1e-7))
        cb = _fedmip.clique_cuts(P.n, table, x, P.lb, P.ub, dict(min_efficacy=1e-7))
        valid(cb, pts, x)
        assert len(ca) == len(cb)
        if not ca:
            break
        lp.add_rows([(c.cols, c.coef, c.rhs, INF) for c in ca])


# --------------------------------------------------------- list scheduling
def _same_schedules(P, blocks):
    import time as _t

    from fedhpc.mip.scheduling import best_schedule, detect, orders
    S = detect(P, blocks)
    T = _fedmip.detect_schedule(cpp(P), blocks)
    if S is None:
        assert T.kind is None
        return None
    assert T.kind == ("interval" if type(S).__name__ == "IntervalStructure" else "flow")
    for a, b in zip(S.job_cols, T.job_cols()):
        np.testing.assert_array_equal(np.asarray(a), b)
    return S, T


@pytest.mark.parametrize("seed", range(20))
def test_list_schedules_match_python_ti(seed):
    import time as _t

    from fedhpc.mip.lp import LpRelaxation
    from fedhpc.mip.reformulate import detect_interval_blocks
    from fedhpc.mip.scheduling import best_schedule, orders
    rng = random.Random(500 + seed)
    nj = rng.randint(3, 7)
    P, _ = ti_problem(rng, nj, 40, nj if seed % 2 else rng.randint(1, 3), side_rows=seed % 3 == 0)
    r = _same_schedules(P, detect_interval_blocks(P, min_len=4).blocks)
    assert r is not None
    S, T = r
    lp = LpRelaxation(P, network=NET)
    lp.solve()
    for x in (None, lp.x()):
        oa, ob = orders(S, x), T.orders(x)
        assert len(oa) == len(ob)
        for a, b in zip(oa, ob):
            np.testing.assert_array_equal(np.asarray(a), b)
        for improve in (False, True):
            xa, va = best_schedule(P, S, oa, _t.perf_counter() + 1e6, improve=improve, max_evals=300)
            xb, vb = _fedmip.best_schedule(cpp(P), T, ob, 1e6, improve, 300)
            if xa is None:
                assert xb is None
                continue
            assert vb == pytest.approx(va)
            np.testing.assert_array_equal(xa, xb)


@pytest.mark.parametrize("name", ["AF_N20_M2_R4_1", "AF_N20_M5_R0_1", "TI_N20_M2_R4_1"])
def test_list_schedules_match_python_kramer(name):
    import os
    import time as _t

    from fedhpc.mip import read_mps
    from fedhpc.mip.lp import LpRelaxation
    from fedhpc.mip.reformulate import detect_interval_blocks
    from fedhpc.mip.scheduling import best_schedule, orders
    path = f"results/mip_bench/mps/{name}.mps.gz"
    if not os.path.exists(path):
        pytest.skip("bench instances not present")
    P = read_mps(path)
    r = _same_schedules(P, detect_interval_blocks(P).blocks)
    assert r is not None
    S, T = r
    lp = LpRelaxation(P)
    lp.solve()
    x = lp.x()
    oa, ob = orders(S, x), T.orders(x)
    for a, b in zip(oa, ob):
        np.testing.assert_array_equal(np.asarray(a), b)
    xa, va = best_schedule(P, S, oa, _t.perf_counter() + 1e6, improve=True, max_evals=200)
    xb, vb = _fedmip.best_schedule(cpp(P), T, ob, 1e6, True, 200)
    assert (xa is None) == (xb is None)
    if xa is not None:
        assert vb == pytest.approx(va)
        np.testing.assert_array_equal(xa, xb)


# ------------------------------------------------------------- heuristics
@pytest.mark.parametrize("seed", range(40))
def test_fix_and_propagate_and_dive_match_python(seed):
    from fedhpc.mip.heuristics import fix_and_propagate, guided_dive
    from fedhpc.mip.lp import OPTIMAL, LpRelaxation
    from fedhpc.mip.propagate import Propagator
    rng = random.Random(7100 + seed)
    P, _ = random_ip(rng, rng.randint(3, 10), rng.randint(4, 14), box=rng.choice([1, 2, 4]), mixed=seed % 2 == 0)
    a = LpRelaxation(P)
    b = _fedmip.LpRelaxation(cpp(P))
    if a.solve() != OPTIMAL:
        return
    assert b.solve() == OPTIMAL
    x, z0 = a.x(), a.objective
    ya = fix_and_propagate(P, Propagator(P), a, x, P.lb, P.ub, float("inf"))
    yb, _jumps = _fedmip.fix_and_propagate(cpp(P), b, x, P.lb, P.ub)
    assert (ya is None) == (yb is None)
    if ya is not None:
        np.testing.assert_allclose(ya, yb, atol=1e-9)
        assert P.is_feasible(yb)
    # the LPs are back where they were (bounds and basis: the optimum again)
    a.solve(), b.solve()
    assert b.objective == pytest.approx(z0) and a.objective == pytest.approx(z0)
    for rule in ("up", "nearest"):
        a, b = LpRelaxation(P), _fedmip.LpRelaxation(cpp(P))   # fresh: the same vertex to dive from
        a.solve(), b.solve()
        ya = guided_dive(P, Propagator(P), a, P.lb, P.ub, float("inf"), None, rule=rule)
        yb = _fedmip.guided_dive(cpp(P), b, P.lb, P.ub, None, round_binaries_up=rule == "up")
        assert (ya is None) == (yb is None), rule
        if ya is not None:
            np.testing.assert_allclose(ya, yb, atol=1e-9)
            assert P.is_feasible(yb)


@pytest.mark.parametrize("seed", range(30))
def test_feasibility_pump_points_are_feasible(seed):
    rng = random.Random(7300 + seed)
    P, _ = random_ip(rng, rng.randint(3, 10), rng.randint(4, 14), box=1)
    b = _fedmip.LpRelaxation(cpp(P))
    if b.solve() != 0:
        return
    z0 = b.objective
    y = _fedmip.feasibility_pump(cpp(P), b, b.x(), P.lb, P.ub, seed % 2 == 0)
    if y is not None:
        assert P.is_feasible(y)
    b.solve()
    assert b.objective == pytest.approx(z0)   # costs, bounds and basis restored


# ---------------------------------------------------------------- presolve
def _cpp_presolve(P, **opts):
    from fedhpc.mip.presolve import Postsolve
    # the basic reductions only, so a test sees the one it switches on
    for k in ("aggregate", "probe_substitute", "parallel_cols", "enumerate", "clique_merge", "dominated_cols",
              "dual_fix_probing", "dominated_general", "singleton_slack", "dual_bounds", "sparsify", "dominated_parallel", "dual_worst"):
        opts.setdefault(k, False)
    opts.setdefault("max_rounds", 20)
    opts.setdefault("probe_budget", 2_000_000)
    opts.setdefault("probe_max_calls", 1)
    opts.setdefault("probe_rounds", 20)
    Q, post, st = _fedmip.presolve(cpp(P), {k: float(v) for k, v in opts.items()})
    p = Postsolve(post["n_original"], post["kept_cols"], post["fixed_value"], post["kept_rows"],
                  [tuple(t) for t in post["stack"]])
    if Q is not None:
        d = Q.arrays()
        Q = MipProblem(sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=(Q.m, Q.n)), d["row_lo"],
                       d["row_hi"], d["lb"], d["ub"], d["c"], d["integer"].astype(bool), offset=d["offset"])
    return Q, p, st


def _cpp_presolve_full(P):
    """The C++ presolve with its own defaults (every reduction on)."""
    from fedhpc.mip.presolve import Postsolve
    Q, post, st = _fedmip.presolve(cpp(P), {})
    p = Postsolve(post["n_original"], post["kept_cols"], post["fixed_value"], post["kept_rows"],
                  [tuple(t) for t in post["stack"]])
    if Q is not None:
        d = Q.arrays()
        Q = MipProblem(sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=(Q.m, Q.n)), d["row_lo"],
                       d["row_hi"], d["lb"], d["ub"], d["c"], d["integer"].astype(bool), offset=d["offset"])
    return Q, p, st


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("seed", range(40))
def test_presolve_keeps_the_optimum(seed, full):
    from test_mip_components import brute_opt
    rng = random.Random(500 + seed)
    P, _ = random_ip(rng, rng.randint(2, 5), rng.randint(2, 5))
    want = brute_opt(P)
    Q, post, _st = _cpp_presolve_full(P) if full else _cpp_presolve(P)
    if want is None:
        assert Q is None or brute_opt(Q) is None
        return
    assert Q is not None
    got = brute_opt(Q) if Q.n else Q.offset
    assert got == pytest.approx(want)
    xq = min(integer_points(Q), key=Q.objective) if Q.n else np.zeros(0)
    x = post.expand(xq)
    assert P.is_feasible(x) and P.objective(x) == pytest.approx(want)


@pytest.mark.parametrize("seed", range(30))
def test_equation_probing_keeps_the_optimum(seed):
    """A planted equation sum_j a_j x_j + a_y y = b, its rhs midway between
    its activity bounds and |a_y| half their range: y pins every x_j to a
    bound, each substituted as an affine function of y (eq_probe)."""
    from test_mip_components import brute_opt
    rng = random.Random(900 + seed)
    P0, x0 = random_ip(rng, rng.randint(1, 3), rng.randint(2, 4), box=3)
    n0 = P0.n
    cols = rng.sample(range(n0), rng.randint(2, n0))
    a = np.zeros(n0 + 1)
    for j in cols:
        a[j] = rng.choice([-3, -2, -1, 1, 2, 3])
    width = sum(abs(a[j]) * (P0.ub[j] - P0.lb[j]) for j in cols)
    a[n0] = width * rng.choice([-1, 1])
    L = sum(min(a[j] * P0.lb[j], a[j] * P0.ub[j]) for j in range(n0 + 1) if j != n0) + min(0.0, a[n0])
    b = L + width
    A = sp.vstack([sp.hstack([P0.A, sp.csr_matrix((P0.m, 1))]), sp.csr_matrix(a.reshape(1, -1))]).tocsr()
    P = MipProblem(A, np.append(P0.row_lo, b), np.append(P0.row_hi, b), np.append(P0.lb, 0.0), np.append(P0.ub, 1.0),
                   np.append(P0.c, rng.randint(-5, 5)), np.ones(n0 + 1, dtype=bool))
    want = brute_opt(P)
    Q, post, st = _cpp_presolve(P, eq_probe=True)
    assert st["eq_probe_subs"] > 0 or Q is None or want is None or st["fixed_cols"] > 0
    if want is None:
        assert Q is None or brute_opt(Q) is None
        return
    assert Q is not None
    got = brute_opt(Q) if Q.n else Q.offset
    assert got == pytest.approx(want)
    xq = min(integer_points(Q), key=Q.objective) if Q.n else np.zeros(0)
    x = post.expand(xq)
    assert P.is_feasible(x) and P.objective(x) == pytest.approx(want)


@pytest.mark.parametrize("seed", range(40))
def test_near_parallel_rows_keep_the_optimum(seed):
    """Row k = lam * row e on their shared columns, each with singleton
    columns of its own, e an equation: e's multiple added to k cancels the
    shared part (near_parallel)."""
    from test_mip_components import brute_opt
    rng = random.Random(1300 + seed)
    P0, x0 = random_ip(rng, rng.randint(1, 2), rng.randint(2, 3), box=2)
    n0 = P0.n
    shared = rng.sample(range(n0), rng.randint(1, n0))
    e = np.zeros(n0 + 2)
    for j in shared:
        e[j] = rng.choice([-2, -1, 1, 2, 3])
    lam = rng.choice([-2.0, -1.0, 1.0, 2.0, 0.5])
    k = lam * e
    e[n0] = rng.choice([-1, 1, 2]) if rng.random() < 0.7 else 0.0   # e's singleton (or none)
    k[n0 + 1] = rng.choice([-1, 1, 3])                               # k's singleton
    be = float(e[:n0] @ x0 + e[n0] * 1)
    kk = float(k[:n0] @ x0 + k[n0 + 1] * 1)
    if rng.random() < 0.5:
        klo, khi = kk - rng.randint(0, 2), INF
    else:
        klo, khi = kk, kk
    A = sp.vstack([sp.hstack([P0.A, sp.csr_matrix((P0.m, 2))]), sp.csr_matrix(np.vstack([e, k]))]).tocsr()
    P = MipProblem(A, np.append(P0.row_lo, [be, klo]), np.append(P0.row_hi, [be, khi]), np.append(P0.lb, [0.0, 0.0]),
                   np.append(P0.ub, [2.0, 2.0]), np.append(P0.c, [rng.randint(-3, 3), rng.randint(-3, 3)]),
                   np.ones(n0 + 2, dtype=bool))
    want = brute_opt(P)
    Q, post, st = _cpp_presolve(P, near_parallel=True)
    if want is None:
        assert Q is None or brute_opt(Q) is None
        return
    assert Q is not None
    got = brute_opt(Q) if Q.n else Q.offset
    assert got == pytest.approx(want)
    xq = min(integer_points(Q), key=Q.objective) if Q.n else np.zeros(0)
    x = post.expand(xq)
    assert P.is_feasible(x) and P.objective(x) == pytest.approx(want)


@pytest.mark.parametrize("subsume", [False, True])
@pytest.mark.parametrize("seed", range(30))
def test_clique_merge_on_graph_packings_keeps_the_optimum(seed, subsume):
    """Edge rows x_i + x_j <= 1 of a random dense graph (plus a few other
    rows): clique merging lifts them into larger cliques and drops the rows
    they subsume (clique_subsume: at once, in a shuffled greedy order)."""
    from test_mip_components import brute_opt
    rng = random.Random(1700 + seed)
    n = rng.randint(5, 8)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.6]
    if not edges:
        return
    rows, lo, hi = [], [], []
    for i, j in edges:
        r = np.zeros(n); r[i] = r[j] = 1.0
        rows.append(r); lo.append(-INF); hi.append(1.0)
    if rng.random() < 0.5:   # a complemented literal: x_i - x_k <= 0
        i, k = rng.sample(range(n), 2)
        r = np.zeros(n); r[i], r[k] = 1.0, -1.0
        rows.append(r); lo.append(-INF); hi.append(0.0)
    if rng.random() < 0.5:   # a cover row
        r = np.zeros(n); r[rng.sample(range(n), 3)] = 1.0
        rows.append(r); lo.append(1.0); hi.append(INF)
    P = MipProblem(sp.csr_matrix(np.array(rows)), np.array(lo), np.array(hi), np.zeros(n), np.ones(n),
                   np.array([float(-rng.randint(1, 6)) for _ in range(n)]), np.ones(n, dtype=bool))
    want = brute_opt(P)
    Q, post, st = _cpp_presolve(P, clique_merge=True, clique_subsume=subsume, clique_subsume_min_packs=0, probing=True)
    if want is None:
        assert Q is None or brute_opt(Q) is None
        return
    assert Q is not None
    got = brute_opt(Q) if Q.n else Q.offset
    assert got == pytest.approx(want)
    xq = min(integer_points(Q), key=Q.objective) if Q.n else np.zeros(0)
    x = post.expand(xq)
    assert P.is_feasible(x) and P.objective(x) == pytest.approx(want)


@pytest.mark.parametrize("seed", range(40))
def test_dominated_parallel_columns_keep_the_optimum(seed):
    """Copies of columns with other costs (and bounds): the dearer copy is
    fixed at its lower bound where the rows' bound on the pair's sum lets
    the cheaper one take it all (dominated_parallel)."""
    from test_mip_components import brute_opt
    rng = random.Random(2100 + seed)
    P0, x0 = random_ip(rng, rng.randint(1, 3), rng.randint(2, 3), box=2)
    n0 = P0.n
    dup = rng.sample(range(n0), rng.randint(1, n0))
    A0 = P0.A.toarray()
    A = np.hstack([A0, A0[:, dup]])
    lb = np.append(P0.lb, [float(rng.randint(0, 1)) for _ in dup])
    ub = np.append(P0.ub, [lb[n0 + t] + rng.randint(0, 2) for t in range(len(dup))])
    c = np.append(P0.c, [P0.c[j] + rng.choice([-2, -1, 1, 2, 3]) for j in dup])
    lo, hi = P0.row_lo.copy(), P0.row_hi.copy()
    # mostly a row holding a pair's sum to the original's box (both columns
    # 1 there, so still identical): the cheaper one can take it all
    extra = []
    for t, j in enumerate(dup):
        if rng.random() < 0.7:
            r = np.zeros(n0 + len(dup)); r[j] = r[n0 + t] = 1.0
            extra.append(r)
    if extra:
        A = np.vstack([A, np.array(extra)])
        lo = np.append(lo, [-INF] * len(extra))
        hi = np.append(hi, [float(r[:n0] @ P0.ub) for r in extra])   # the original's upper bound
    P = MipProblem(sp.csr_matrix(A), lo, hi, lb, ub, c, np.ones(n0 + len(dup), dtype=bool))
    want = brute_opt(P)
    Q, post, st = _cpp_presolve(P, parallel_cols=True, dominated_parallel=True)
    if want is None:
        assert Q is None or brute_opt(Q) is None
        return
    assert Q is not None
    got = brute_opt(Q) if Q.n else Q.offset
    assert got == pytest.approx(want)
    xq = min(integer_points(Q), key=Q.objective) if Q.n else np.zeros(0)
    x = post.expand(xq)
    assert P.is_feasible(x) and P.objective(x) == pytest.approx(want)


@pytest.mark.parametrize("seed", range(60))
def test_worst_case_dual_bounds_keep_the_optimum(seed):
    """Columns pushed toward their cost as far as their locking rows hold for
    any values of the others (dual_worst): fixed at a bound, or an integer
    bound tightened; the optimum and the postsolved point stay right."""
    from test_mip_components import brute_opt
    rng = random.Random(3300 + seed)
    P, x0 = random_ip(rng, rng.randint(1, 4), rng.randint(2, 5), box=3)
    # loose rows, costs of every sign, some zero
    P = MipProblem(P.A, P.row_lo - rng.randint(0, 6), P.row_hi + rng.randint(0, 6), P.lb, P.ub,
                   np.array([float(rng.choice([-2, -1, 0, 0, 1, 3])) for _ in range(P.n)]), P.integer)
    want = brute_opt(P)
    Q, post, st = _cpp_presolve(P, dual_worst=True)
    if want is None:
        assert Q is None or brute_opt(Q) is None
        return
    assert Q is not None
    got = brute_opt(Q) if Q.n else Q.offset
    assert got == pytest.approx(want)
    xq = min(integer_points(Q), key=Q.objective) if Q.n else np.zeros(0)
    x = post.expand(xq)
    assert P.is_feasible(x) and P.objective(x) == pytest.approx(want)


def test_clique_merge_keeps_a_ranged_rows_other_side_valid():
    """0 <= x1 + x2 <= 1 with x1 <= x3, x2 <= x3: clique merging lifts
    1 - x3 into the packing row (x1 + x2 - x3 <= 0). Its lower side 0 no
    longer holds for the lifted row and must go: kept, it cut off the
    optimum x3 = 1, x1 = x2 = x4 = 0 (and two such lifts crossed the
    sides, physiciansched6-2's RENS sub-MIP). x3 + x4 <= 1 keeps dual
    fixing off x3."""
    from test_mip_components import brute_opt
    A = sp.csr_matrix(np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, -1.0, 0.0], [0.0, 1.0, -1.0, 0.0],
                                [0.0, 0.0, 1.0, 1.0]]))
    P = MipProblem(A, np.array([0.0, -INF, -INF, -INF]), np.array([1.0, 0.0, 0.0, 1.0]), np.zeros(4), np.ones(4),
                   np.array([1.0, 1.0, -1.0, -0.5]), np.ones(4, dtype=bool))
    assert brute_opt(P) == pytest.approx(-1.0)
    Q, post, st = _cpp_presolve(P, clique_merge=True)
    assert st["clique_lifted"] > 0
    assert Q is not None
    got = brute_opt(Q) if Q.n else Q.offset
    assert got == pytest.approx(-1.0)


# ------------------------------------------------------------- path cuts
class _C:
    """A (cols, coef, rhs, ...) tuple as the object _check_mixed_cuts reads."""

    def __init__(self, t):
        self.cols, self.coef, self.rhs = np.asarray(t[0]), np.asarray(t[1]), float(t[2])


def fixed_charge_network(rng, nodes=4, arcs=7):
    """Flows on a small digraph: node balances (supplies at one node,
    demands elsewhere), x_a <= u_a y_a, binaries y; the multi-row path
    aggregation's setting (mc11, p200x1188c)."""
    pairs = set()
    while len(pairs) < arcs:
        i, j = rng.sample(range(nodes), 2)
        pairs.add((i, j))
    pairs = sorted(pairs)
    a = len(pairs)
    n = 2 * a
    dem = [0.0] + [float(rng.randint(0, 4)) for _ in range(nodes - 1)]
    dem[0] = -sum(dem[1:])
    rows, lo, hi = [], [], []
    for v in range(nodes):   # inflow - outflow = demand
        r = [0.0] * n
        for k, (i, j) in enumerate(pairs):
            if j == v:
                r[k] += 1.0
            if i == v:
                r[k] -= 1.0
        rows.append(r), lo.append(dem[v]), hi.append(dem[v])
    u = [float(rng.randint(2, 9)) for _ in range(a)]
    for k in range(a):
        r = [0.0] * n
        r[k], r[a + k] = 1.0, -u[k]
        rows.append(r), lo.append(-INF), hi.append(0.0)
    c = [float(rng.randint(1, 3)) for _ in range(a)] + [float(rng.randint(4, 20)) for _ in range(a)]
    lb = np.zeros(n)
    ub = np.array(u + [1.0] * a)
    integer = np.array([False] * a + [True] * a)
    return MipProblem(sp.csr_matrix(np.array(rows)), np.array(lo), np.array(hi), lb, ub, np.array(c), integer)


def _path_rounds(P, check, rounds=3, use_vb=True):
    from fedhpc.mip.lp import OPTIMAL, LpRelaxation
    lp = LpRelaxation(P)
    total = 0
    for _round in range(rounds):
        if lp.solve() != OPTIMAL:
            break
        x = lp.x()
        cuts = _fedmip.path_cuts(cpp(P), x, P.lb, P.ub, use_vb)
        if not cuts:
            break
        for cols, coef, rhs, origin, _rank in cuts:
            assert origin == "path"
            assert rhs - np.asarray(coef) @ x[np.asarray(cols)] > 0   # cuts the LP point off
        check(cuts)
        total += len(cuts)
        lp.add_rows([(np.asarray(c[0]), np.asarray(c[1]), float(c[2]), INF) for c in cuts])
    return total


@pytest.mark.parametrize("seed", range(40))
def test_path_cuts_never_cut_off_an_integer_point(seed):
    """Pure integer problems: every feasible point satisfies every path cut
    (aggregations, lifted covers, c-MIR), through rounds of cuts."""
    rng = random.Random(9100 + seed)
    P, _ = random_ip(rng, rng.randint(2, 6), rng.randint(3, 7), box=1 if seed % 2 else 3)
    pts = list(integer_points(P))

    def check(cuts):
        for cols, coef, rhs, _o, _r in cuts:
            for pt in pts:
                assert np.asarray(coef) @ pt[np.asarray(cols)] >= rhs - 1e-7

    _path_rounds(P, check)


@pytest.mark.parametrize("seed", range(40))
def test_path_cuts_valid_on_mixed_problems(seed):
    """Mixed problems: for every integer assignment the cut's minimum over
    the continuous part (an LP) is at least its right-hand side."""
    from test_mip_components import _check_mixed_cuts
    rng = random.Random(9200 + seed)
    P, _ = random_ip(rng, rng.randint(2, 5), rng.randint(3, 6), box=2, mixed=True)
    _path_rounds(P, lambda cuts: _check_mixed_cuts(P, [_C(c) for c in cuts]))


@pytest.mark.parametrize("seed", range(40))
def test_path_cuts_on_fixed_charge(seed):
    """Fixed-charge flows, single node and small networks: variable-bound
    substitution and lifted mixed-binary covers give valid cuts, and the
    networks get some."""
    from test_mip_components import _check_mixed_cuts
    rng = random.Random(9300 + seed)
    P = fixed_charge(rng, rng.randint(3, 6)) if seed % 2 else fixed_charge_network(rng, rng.randint(3, 4), rng.randint(4, 6))
    _path_rounds(P, lambda cuts: _check_mixed_cuts(P, [_C(c) for c in cuts]))


def test_path_cuts_found_on_networks():
    total = 0
    for seed in range(30):
        rng = random.Random(9400 + seed)
        total += _path_rounds(fixed_charge_network(rng, 4, 6), lambda cuts: None, rounds=1)
    assert total > 0


# ------------------------------------------------------------ aggregation
def _flow_mip(rng, nodes=5, extra=4):
    """Continuous flows in two balance rows each (+1 at the head, -1 at the
    tail), integers coupling them in side rows: implied-free two-row
    columns for presolve's aggregator."""
    arcs = [(rng.randrange(nodes), rng.randrange(nodes)) for _ in range(nodes + extra)]
    arcs = [(i, j) for i, j in arcs if i != j]
    na, ni = len(arcs), rng.randint(2, 4)
    n = na + ni
    rows, lo, hi = [], [], []
    dem = [rng.randint(-3, 3) for _ in range(nodes - 1)]
    dem.append(-sum(dem))
    for v in range(nodes):
        r = [0.0] * n
        for k, (i, j) in enumerate(arcs):
            if j == v:
                r[k] += 1.0
            if i == v:
                r[k] -= 1.0
        rows.append(r), lo.append(float(dem[v])), hi.append(float(dem[v]))
    for _ in range(ni):   # sum of some flows <= U * y (integers)
        r = [0.0] * n
        for k in rng.sample(range(na), min(na, 3)):
            r[k] = 1.0
        r[na + rng.randrange(ni)] = -float(rng.randint(2, 6))
        rows.append(r), lo.append(-INF), hi.append(0.0)
    lb = np.array([0.0] * na + [0.0] * ni)
    ub = np.array([float(rng.randint(3, 9)) for _ in range(na)] + [float(rng.randint(1, 3)) for _ in range(ni)])
    c = np.array([float(rng.randint(-2, 4)) for _ in range(na)] + [float(rng.randint(1, 9)) for _ in range(ni)])
    integer = np.array([False] * na + [True] * ni)
    return MipProblem(sp.csr_matrix(np.array(rows)), np.array(lo), np.array(hi), lb, ub, c, integer)


@pytest.mark.parametrize("seed", range(40))
def test_aggregation_keeps_the_optimum(seed):
    """Presolve with aggregation: the reduced model has the original's
    optimum (Gurobi on both), and the reduced optimum, expanded, is
    feasible in the original with the same objective."""
    gp = pytest.importorskip("gurobipy")
    from test_mip_solver import gurobi_opt
    rng = random.Random(9900 + seed)
    P = _flow_mip(rng, rng.randint(3, 6), rng.randint(2, 6))
    want = gurobi_opt(P)
    Q, post, st = _cpp_presolve(P, aggregate=True)
    if want is None:
        assert Q is None or gurobi_opt(Q) is None
        return
    if Q is None:
        assert st["status"] != "infeasible"
        return
    from fedhpc import formulations
    g = gp.Model(env=formulations._shared_env)
    g.Params.OutputFlag = 0
    x = g.addMVar(Q.n, lb=Q.lb, ub=Q.ub, vtype=np.where(Q.integer, "I", "C"), obj=Q.c)
    A = Q.A.toarray()
    for i in range(Q.m):
        if np.isfinite(Q.row_lo[i]):
            g.addConstr(A[i] @ x >= Q.row_lo[i])
        if np.isfinite(Q.row_hi[i]):
            g.addConstr(A[i] @ x <= Q.row_hi[i])
    g.optimize()
    assert g.Status == 2
    assert g.ObjVal + Q.offset == pytest.approx(want, abs=1e-6 * max(1, abs(want)))
    xo = post.expand(np.asarray(x.X))
    assert P.is_feasible(xo, tol=1e-6)
    assert P.objective(xo) == pytest.approx(want, abs=1e-6 * max(1, abs(want)))


def test_aggregation_fires():
    total = 0
    for seed in range(40):
        rng = random.Random(9900 + seed)
        _Q, _p, st = _cpp_presolve(_flow_mip(rng, rng.randint(3, 6), rng.randint(2, 6)), aggregate=True)
        total += st.get("aggregated", 0)
    assert total > 0


def _parallel_mip(seed, dup=3):
    """A packing/covering MIP whose columns come in identical copies of equal cost."""
    rng = np.random.default_rng(seed)
    m, n0 = 6, 5
    A0 = rng.integers(0, 4, size=(m, n0)).astype(float)
    c0 = rng.integers(-5, 3, size=n0).astype(float)
    cols = [j for j in range(n0) for _ in range(dup)]
    A = A0[:, cols]
    c = c0[cols]
    ub = np.array([1.0 if j % 2 == 0 else 3.0 for j in cols])
    integer = np.array([j != 4 for j in cols])
    row_hi = A.sum(axis=1) * 0.6 + 1
    row_lo = np.full(m, -INF)
    row_lo[0], row_hi[0] = 1.0, INF
    return MipProblem(sp.csr_matrix(A), row_lo, row_hi, np.zeros(len(cols)), ub, c, integer)


@pytest.mark.parametrize("seed", range(6))
def test_parallel_columns_merge_and_postsolve(seed):
    from fedhpc.mip import solve
    P = _parallel_mip(seed)
    Q, post, st = _cpp_presolve(P, parallel_cols=True)
    assert st["parallel_cols"] > 0
    if Q is None:
        return
    assert Q.n < P.n
    r0 = solve(P, presolve=False, time_limit=20, verbose=False)
    r1 = solve(P, time_limit=20, verbose=False)
    assert r0.status == r1.status == "optimal"
    assert abs(r0.objective - r1.objective) <= 1e-6 * (1 + abs(r0.objective))
    x = np.asarray(r1.x)
    act = P.A @ x
    assert np.all(act >= P.row_lo - 1e-6) and np.all(act <= P.row_hi + 1e-6)
    assert np.all(x >= P.lb - 1e-9) and np.all(x <= P.ub + 1e-9)
    assert np.allclose(x[P.integer], np.round(x[P.integer]), atol=1e-6)
    # restrict then expand gives back a point of the same objective
    y = post.expand(post.restrict(x))
    assert abs(P.c @ y - P.c @ x) <= 1e-9 * (1 + abs(P.c @ x))
