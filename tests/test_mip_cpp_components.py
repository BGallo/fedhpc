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
    Q, post, st = _fedmip.presolve(cpp(P), {k: float(v) for k, v in opts.items()})
    p = Postsolve(post["n_original"], post["kept_cols"], post["fixed_value"], post["kept_rows"],
                  [(j, c, k, v) for j, c, k, v in post["stack"]])
    if Q is not None:
        d = Q.arrays()
        Q = MipProblem(sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=(Q.m, Q.n)), d["row_lo"],
                       d["row_hi"], d["lb"], d["ub"], d["c"], d["integer"].astype(bool), offset=d["offset"])
    return Q, p, st


def _same_presolve(P, **opts):
    from fedhpc.mip.presolve import presolve
    Qa, pa, sa = presolve(P, **opts)
    Qb, pb, sb = _cpp_presolve(P, **opts)
    assert sb["status"] == sa.status
    for k in ("rounds", "fixed_cols", "removed_rows", "singleton_rows", "dual_fixed", "coef_tightened",
              "bounds_tightened", "parallel_rows", "doubletons", "free_singletons", "probed", "probe_fixed",
              "probe_tightened"):
        assert sb[k] == getattr(sa, k), k
    np.testing.assert_array_equal(pb.kept_cols, pa.kept_cols)
    np.testing.assert_array_equal(pb.kept_rows, pa.kept_rows)
    np.testing.assert_allclose(pb.fixed_value, pa.fixed_value, atol=1e-9)
    assert len(pb.stack) == len(pa.stack)
    if Qa is None:
        return Qa, pa, Qb, pb
    assert (Qb.m, Qb.n) == (Qa.m, Qa.n)
    assert abs(Qb.A - Qa.A).max() <= 1e-9 if Qa.A.nnz else Qb.A.nnz == 0
    for f in ("row_lo", "row_hi", "lb", "ub", "c"):
        np.testing.assert_allclose(getattr(Qb, f), getattr(Qa, f), atol=1e-9, err_msg=f)
    np.testing.assert_array_equal(Qb.integer, Qa.integer)
    assert Qb.offset == pytest.approx(Qa.offset, abs=1e-9)
    return Qa, pa, Qb, pb


@pytest.mark.parametrize("seed", range(40))
def test_presolve_matches_python_and_keeps_the_optimum(seed):
    from test_mip_components import brute_opt
    rng = random.Random(500 + seed)
    P, _ = random_ip(rng, rng.randint(2, 5), rng.randint(2, 5))
    want = brute_opt(P)
    _Qa, _pa, Q, post = _same_presolve(P)
    if want is None:
        assert Q is None or brute_opt(Q) is None
        return
    assert Q is not None
    got = brute_opt(Q) if Q.n else Q.offset
    assert got == pytest.approx(want)
    xq = min(integer_points(Q), key=Q.objective) if Q.n else np.zeros(0)
    x = post.expand(xq)
    assert P.is_feasible(x) and P.objective(x) == pytest.approx(want)


@pytest.mark.parametrize("variant", ["all", "no_doubletons", "no_free_singletons", "no_parallel_rows", "no_probing"])
@pytest.mark.parametrize("seed", range(25))
def test_deep_presolve_matches_python(seed, variant):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_mip_solver import PRESOLVE_VARIANTS, structured_mip
    rng = random.Random(9100 + seed)
    P, x0 = structured_mip(rng)
    _same_presolve(P, **PRESOLVE_VARIANTS[variant])


@pytest.mark.parametrize("seed", range(30))
def test_presolve_matches_python_mixed(seed):
    rng = random.Random(2700 + seed)
    P, _ = random_ip(rng, rng.randint(4, 14), rng.randint(5, 20), box=rng.choice([1, 2, 5]), mixed=True)
    _same_presolve(P)
