"""fedhpc.mip end to end against Gurobi: random MIPs (pure and mixed, binary
and general integer, infeasible ones included), each component switched
off in turn (a stage must not be hiding another's bug), and a small Kramer
arc-flow model; plus the MPS reader against HiGHS's on MIPLIB files."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

gp = pytest.importorskip("gurobipy")

from fedhpc.formulations import configure_env  # noqa: E402

from fedhpc.mip._native import _fedlp
from fedhpc.mip.problem import MipProblem

pytestmark = pytest.mark.skipif(_fedlp is None, reason="_fedlp extension not built")
configure_env()
ROOT = Path(__file__).resolve().parents[1]


def gurobi_opt(P):
    from fedhpc import formulations
    g = gp.Model(env=formulations._shared_env)
    g.Params.OutputFlag = 0
    x = g.addMVar(P.n, lb=P.lb, ub=P.ub, vtype=np.where(P.integer, "I", "C"), obj=P.c)
    A = P.A.toarray()
    for i in range(P.m):
        if np.isfinite(P.row_lo[i]):
            g.addConstr(A[i] @ x >= P.row_lo[i])
        if np.isfinite(P.row_hi[i]):
            g.addConstr(A[i] @ x <= P.row_hi[i])
    g.optimize()
    return (g.ObjVal + P.offset) if g.Status == 2 else None


VARIANTS = {
    "default": {},
    "no_presolve": {"presolve": False},
    "no_cuts": {"cut_rounds": 0},
    "no_heuristics": {"heuristics": False},
    "no_rc_fixing": {"rc_fixing": False},
    "no_restart": {"restart": False},
    # a restart after every root with an incumbent: the root's cut rows go
    # down the chain of restarts (restart_keep_cuts), or do not
    "eager_restart": {"restart_min_fixed": 0.0},
    "eager_restart_no_cuts": {"restart_min_fixed": 0.0, "restart_keep_cuts": False},
    "branch_implied": {"branch_implied": True},
    "rens_all_integral": {"rens_rounded": False},
    "fj_sampling": {"fj_engine": 0},
    "no_clique_merge": {"presolve_options": {"clique_merge": False}},
    "no_dominated_cols": {"presolve_options": {"dominated_cols": False}},
    "no_dual_fix_probing": {"presolve_options": {"dual_fix_probing": False}},
    "no_singleton_slack": {"presolve_options": {"singleton_slack": False}},
    "root_perturb_lp": {"root_dual_perturb_mode": -1},
    "perturb_mode2": {"lp_options": {"dual_perturb_mode": 2}},
    "root_perturb_highs": {"root_dual_perturb_mode": 1},
    "no_lurking_bounds": {"lurking_bounds": False},
    "no_root_recut": {"root_recut": False},
    "no_node_objective_limit": {"node_objective_limit": False},
    "no_sched_proof_first": {"sched_proof_gap": 0.0},
    "sched_perturb_default": {"sched_dual_perturb_mode": -1},
    "root_stall_switch": {"root_dual_stall_mode": 2},
    "gomory_frac_001": {"gomory_min_frac": 0.001},
    "rins_after_rens": {"rins_before_rens": False},
    "eager_tree_restart": {"restart_min_fixed": 0.1, "restart_tree_nodes": 10**9},
    "late_restart": {"restart_min_fixed": 0.3},
    "sched_early_restart": {"sched_restart_min_fixed": 0.025},
    "sched_tree_restart": {"sched_restart_tree_nodes": 500},
    "restart_keeps_all_cuts": {"restart_cut_filter": 0, "restart_min_fixed": 0.0},
    "restart_keeps_short_cuts": {"restart_cut_filter": 2, "restart_min_fixed": 0.0},
    "no_root_cut_rc_fixing": {"root_cut_rc_fixing": False},
    "root_cut_propagation": {"root_cut_propagation": 1},
    "short_root_cut_propagation": {"root_cut_propagation": 2},
    "highs_cut_score": {"root_cut_score_mode": 1},
    "no_root_cut_aging": {"root_cut_age_limit": 0},
    "many_parallel_cuts": {"cuts_per_round": 200, "cut_max_parallelism": 0.99, "cut_rounds": 80},
    "no_obj_propagation": {"obj_propagation": False},
    "greedy_clique_sep": {"clique_sep": 0},
    "both_clique_seps": {"clique_sep": 2},
    "no_implied_bound_cuts": {"implied_bound_cuts": False},
    "no_dual_proofs": {"dual_proofs": 0},
    "no_arcflow": {"arcflow": False},
    "no_tableau_cuts": {"tableau_cuts": False},
    "tableau_only": {"tableau_cuts": True, "gomory": False, "cmir": False},
    "machine_sched": {"machine_sched": True},
    "farkas_proofs_only": {"dual_proofs": 1},
    "proofs_no_heuristics": {"dual_proofs": 2, "heuristics": False, "cut_rounds": 0},
    "probe_once_20_rounds": {"presolve_options": {"probe_max_calls": 1, "probe_rounds": 20}},
    "no_cliques": {"cliques": False},
    "no_conflicts": {"conflicts": False},
    "no_fj": {"fj": False},
    "bare_tree": {"heuristics": False, "cut_rounds": 0},
    "time_branching": {"time_branching": True},
    "tree_cuts": {"tree_cut_frequency": 1, "tree_cut_max_depth": 100},
    "tree_cuts_no_heuristics": {"tree_cut_frequency": 1, "tree_cut_max_depth": 100, "heuristics": False},
    "node_rc_fixing": {"node_rc_fixing": True},
    "node_rc_fixing_no_heuristics": {"node_rc_fixing": True, "heuristics": False, "cut_rounds": 0},
    # fedlp refactorising at every restore and at the end of every solve
    # (its round-8 behaviour: warm_max_updates, residual_tol off)
    "fedlp_old_restore": {"lp_options": {"warm_max_updates": 0, "residual_tol": 0.0}},
}


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("seed", range(10))
def test_random_mips_match_gurobi(seed, variant):
    import sys
    sys.path.insert(0, str(ROOT / "tests"))
    from test_mip_components import random_ip

    from fedhpc.mip import solve
    rng = random.Random(3000 + seed)
    P, _ = random_ip(rng, rng.randint(3, 12), rng.randint(4, 22), box=rng.choice([1, 3, 6]),
                     mixed=rng.random() < 0.4)
    want = gurobi_opt(P)
    r = solve(P, time_limit=30, verbose=False, **VARIANTS[variant])
    if want is None:
        assert r.status == "infeasible"
        return
    assert r.status == "optimal"
    assert r.objective == pytest.approx(want, abs=1e-6 * max(1, abs(want)))
    assert P.is_feasible(r.x)
    assert r.bound <= want + 1e-6 * max(1, abs(want))


@pytest.mark.parametrize("scale", [True, False], ids=["scaled_lp", "unscaled_lp"])
@pytest.mark.parametrize("seed", range(20))
def test_badly_scaled_mips_match_gurobi(seed, scale):
    """Rows multiplied by factors over 1e-3..1e3 and continuous columns
    substituted by multiples over 1e-2..1e2: the same MIPs to Gurobi, a
    coefficient range of up to 1e10 to fedlp, which scales them (the MIP's
    default) or not."""
    import sys

    import scipy.sparse as sps
    sys.path.insert(0, str(ROOT / "tests"))
    from test_mip_components import random_ip

    from fedhpc.mip import solve
    rng = random.Random(3500 + seed)
    P, _ = random_ip(rng, rng.randint(3, 12), rng.randint(4, 22), box=rng.choice([1, 3, 6]), mixed=True)
    r = np.array([10.0 ** rng.uniform(-3, 3) for _ in range(P.m)])
    s = np.where(P.integer, 1.0, [10.0 ** rng.uniform(-2, 2) for _ in range(P.n)])
    A = (sps.diags(r) @ sps.csr_matrix(P.A) @ sps.diags(s)).tocsr()
    Q = MipProblem(A, P.row_lo * r, P.row_hi * r, P.lb / s, P.ub / s, P.c * s, P.integer, P.offset)
    want = gurobi_opt(Q)
    res = solve(Q, time_limit=30, verbose=False, lp_options={"scale": 1 if scale else 0})
    if want is None:
        assert res.status == "infeasible"
        return
    assert res.status == "optimal"
    assert res.objective == pytest.approx(want, rel=1e-4, abs=1e-6)
    assert Q.is_feasible(res.x, tol=1e-6)


def test_kramer_arc_flow_n20():
    """A small P|r_j|sum w_j C_j arc-flow model built as bench_prjwc builds
    it, through MPS, against Gurobi's optimum."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import bench_prjwc as bp

    from fedhpc import formulations
    from fedhpc.mip import read_mps, solve
    rng = random.Random(7)
    n, m = 10, 2
    p = [rng.randint(1, 10) for _ in range(n)]
    w = [rng.randint(1, 10) for _ in range(n)]
    r = [rng.randint(0, 15) for _ in range(n)]
    T = bp.horizon(p, r, m)
    mdl = bp.build_af(p, w, r, m, T, formulations._shared_env)
    mdl.Params.OutputFlag = 0
    path = ROOT / "results" / "_test_af_n10.mps"
    path.parent.mkdir(exist_ok=True)
    mdl.write(str(path))
    try:
        mdl.optimize()
        want = mdl.ObjVal
        res = solve(read_mps(path), time_limit=60, verbose=False, gap_rel=1e-9)
    finally:
        path.unlink(missing_ok=True)
    assert res.status == "optimal"
    assert res.objective == pytest.approx(want)


@pytest.mark.parametrize("name", ["bppc4-08", "csched008", "fhnw-binpack4-4"])
def test_mps_reader_matches_highs(name):
    highspy = pytest.importorskip("highspy")
    import scipy.sparse as sp

    from fedhpc.mip import read_mps
    path = ROOT / "benchmarks" / "mip" / "miplib2017" / "benchmark-v2" / f"{name}.mps.gz"
    if not path.exists():
        pytest.skip("MIPLIB files not present")
    P = read_mps(path)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.readModel(str(path))
    lp = h.getLp()
    inf = highspy.kHighsInf

    def fix(v):
        v = np.asarray(v, float)
        return np.where(v >= inf, np.inf, np.where(v <= -inf, -np.inf, v))
    A = sp.csc_matrix((lp.a_matrix_.value_, lp.a_matrix_.index_, lp.a_matrix_.start_),
                      shape=(lp.num_row_, lp.num_col_))
    assert (P.m, P.n) == (lp.num_row_, lp.num_col_)
    assert abs(P.A - A).max() == 0
    assert np.array_equal(P.lb, fix(lp.col_lower_)) and np.array_equal(P.ub, fix(lp.col_upper_))
    assert np.array_equal(P.row_lo, fix(lp.row_lower_)) and np.array_equal(P.row_hi, fix(lp.row_upper_))
    assert np.array_equal(P.integer, np.array([int(t) == 1 for t in lp.integrality_]))


def structured_mip(rng):
    """A random MIP plus the structure the deeper presolve looks for:
    doubleton equations (continuous-integer, and integer pairs with
    integral ratios), implied-free continuous singletons in equality rows,
    scaled copies of rows (parallel rows) and binaries for probing."""
    import scipy.sparse as sp
    import sys
    sys.path.insert(0, str(ROOT / "tests"))
    from test_mip_components import random_ip

    from fedhpc.mip.problem import INF, MipProblem
    P, x0 = random_ip(rng, rng.randint(3, 8), rng.randint(4, 12), box=rng.choice([1, 3]),
                      mixed=rng.random() < 0.5)
    A = P.A.toarray()
    rows, lo, hi = list(A), list(P.row_lo), list(P.row_hi)
    lb, ub, c, integer = list(P.lb), list(P.ub), list(P.c), list(P.integer)
    x = list(x0)
    n = P.n

    def new_col(l, u, cost, isint, val):
        nonlocal n
        for r in rows:
            r.resize(n + 1, refcheck=False) if hasattr(r, "resize") else None
        lb.append(l), ub.append(u), c.append(cost), integer.append(isint), x.append(val)
        n += 1
        return n - 1
    rows = [np.append(r, np.zeros(0)) for r in rows]
    extra = []          # (dict col -> coef, lo, hi)
    for _ in range(rng.randint(1, 3)):          # doubletons x_e = r x_q + s
        q = rng.randrange(P.n)
        r = float(rng.choice([1, -1, 2, -2]))
        s = float(rng.randint(-2, 2))
        cont = rng.random() < 0.6
        e = new_col(-INF if cont else -50.0, INF if cont else 50.0, float(rng.randint(-3, 3)), not cont,
                    r * x[q] + s)
        extra.append(({e: 1.0, q: -r}, s, s))
    for _ in range(rng.randint(0, 2)):          # free singletons y = b - a'x, wide bounds
        ks = rng.sample(range(P.n), min(3, P.n))
        coef = {k: float(rng.randint(-3, 3) or 1) for k in ks}
        val = sum(coef[k] * x[k] for k in ks)
        y = new_col(-1e4, 1e4, float(rng.randint(-2, 2)), False, 0.0)
        b = val + 1.0
        x[y] = b - val
        coef[y] = 1.0
        extra.append((coef, b, b))
    if rows and rng.random() < 0.7:             # a parallel row
        i = rng.randrange(len(rows))
        lam = float(rng.choice([2, -3, 0.5]))
        l2, h2 = lam * lo[i], lam * hi[i]
        if lam < 0:
            l2, h2 = h2, l2
        extra.append(({k: lam * v for k, v in enumerate(rows[i]) if v}, l2, h2))
    M = np.zeros((len(rows) + len(extra), n))
    for i, r in enumerate(rows):
        M[i, :len(r)] = r
    for t, (cf, l, h) in enumerate(extra):
        for k, v in cf.items():
            M[len(rows) + t, k] = v
        lo.append(l), hi.append(h)
    Q = MipProblem(sp.csr_matrix(M), np.array(lo, float), np.array(hi, float), np.array(lb, float),
                   np.array(ub, float), np.array(c, float), np.array(integer, bool))
    return Q, np.array(x, float)


PRESOLVE_VARIANTS = {
    "all": {},
    "no_doubletons": {"doubletons": False},
    "no_free_singletons": {"free_singletons": False},
    "no_parallel_rows": {"parallel_rows": False},
    "no_probing": {"probing": False},
}


@pytest.mark.parametrize("variant", list(PRESOLVE_VARIANTS))
@pytest.mark.parametrize("seed", range(25))
def test_deep_presolve_keeps_the_optimum(seed, variant):
    """Presolve with substitutions: the reduced problem's optimum, mapped
    back by postsolve, is feasible for the original and matches Gurobi's
    optimum of the original."""
    from fedhpc.mip import solve
    from fedhpc.mip.presolve import presolve
    rng = random.Random(9100 + seed)
    P, x0 = structured_mip(rng)
    assert P.is_feasible(x0, 1e-6)
    want = gurobi_opt(P)
    assert want is not None                      # x0 is feasible
    Q, post, st = presolve(P, **PRESOLVE_VARIANTS[variant])
    assert st.status == "reduced"
    r = solve(P, time_limit=30, verbose=False, presolve_options=PRESOLVE_VARIANTS[variant])
    assert r.status == "optimal"
    assert r.objective == pytest.approx(want, abs=1e-6 * max(1, abs(want)))
    assert P.is_feasible(r.x, 1e-6)


@pytest.mark.parametrize("name,max_its", [("n3div36", 2000)])
def test_miplib_root_lp_pivot_count(name, max_its):
    """Root LPs the dual should finish in a few pivots. n3div36 (all costs
    positive, a handful of violated covering rows): 141 pivots; an FTRAN that
    dropped right-hand-side entries outside its pattern sent the bound-flipping
    ratio test wandering (35 k pivots in 5 s, no optimum)."""
    from fedhpc import _fedmip
    from fedhpc.mip import read_mps
    from fedhpc.mip._native import model
    path = ROOT / "benchmarks" / "mip" / "miplib2017" / "benchmark-v2" / f"{name}.mps.gz"
    if not path.exists():
        pytest.skip("MIPLIB files not present")
    lp = _fedmip.LpRelaxation(model(read_mps(path)), {"threads": 1}, False)
    st = lp.solve(10 * max_its, 60.0)
    assert st == 0 and lp.iterations <= max_its


@pytest.mark.parametrize("seed", range(12))
def test_dominated_columns_keep_the_optimum(seed):
    """Set covering with knapsack-like >= rows and a few <= rows: fixing
    dominated binaries (presolve.hpp dominated_columns) keeps the optimum."""
    import scipy.sparse as sp

    from fedhpc.mip import MipProblem, solve
    rng = np.random.default_rng(7300 + seed)
    m, n = int(rng.integers(6, 14)), int(rng.integers(12, 30))
    A = (rng.random((m, n)) < 0.3).astype(float)
    A[:, : n // 4] = A[:, n // 4: 2 * (n // 4)]               # duplicates
    A[:, 2 * (n // 4): 2 * (n // 4) + 3] *= (rng.random((m, 3)) < 0.5)   # subsets of other columns
    A *= rng.choice([1.0, 2.0], size=A.shape)                  # some 2-coefficients
    for i in range(m):
        if A[i].sum() == 0:
            A[i, rng.integers(n)] = 1.0
    lo = np.ones(m) * rng.choice([1.0, 2.0], size=m)
    hi = np.full(m, np.inf)
    # a <= row on a few columns
    k = rng.choice(n, size=min(4, n), replace=False)
    row = np.zeros(n); row[k] = 1.0
    A = np.vstack([A, row]); lo = np.append(lo, -np.inf); hi = np.append(hi, 2.0)
    c = rng.integers(1, 6, size=n).astype(float)
    P = MipProblem(c=c, A=sp.csr_matrix(A), row_lo=lo, row_hi=hi, lb=np.zeros(n), ub=np.ones(n),
                   integer=np.ones(n, bool))
    a = solve(P, time_limit=30, verbose=False, presolve_options={"dominated_cols": False})
    b = solve(P, time_limit=30, verbose=False)
    assert a.status == b.status
    if a.status == "optimal":
        assert b.objective == pytest.approx(a.objective, abs=1e-6)
        assert P.is_feasible(b.x)


def _kantorovich_cutting_stock(seed, equality):
    """K identical bins (binary y_k, cost 1), item counts x_kt with capacity
    rows sum_t w_t x_kt - C y_k <= 0 and demand rows sum_k x_kt (=, >=) d_t."""
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    T, C = int(rng.integers(2, 5)), int(rng.integers(20, 60))
    w = rng.integers(3, C // 2 + 1, size=T)
    d = rng.integers(1, 6, size=T)
    K = int(d.sum())
    n = K * (T + 1)
    rows, cols, vals = [], [], []
    for k in range(K):
        y = k * (T + 1)
        rows.append(k), cols.append(y), vals.append(-float(C))
        for t in range(T):
            rows += [k, K + t]
            cols += [y + 1 + t, y + 1 + t]
            vals += [float(w[t]), 1.0]
    A = sp.csr_matrix((vals, (rows, cols)), shape=(K + T, n))
    row_lo = np.r_[np.full(K, -np.inf), d.astype(float)]
    row_hi = np.r_[np.zeros(K), d.astype(float) if equality else np.full(T, np.inf)]
    lb = np.zeros(n)
    ub = np.array([1.0 if j % (T + 1) == 0 else float(C // w[j % (T + 1) - 1]) for j in range(n)])
    c = np.array([1.0 if j % (T + 1) == 0 else 0.0 for j in range(n)])
    return MipProblem(A, row_lo, row_hi, lb, ub, c, np.ones(n, dtype=bool))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("equality", [True, False])
def test_kantorovich_cutting_stock_matches_gurobi(seed, equality):
    from fedhpc.mip import solve
    P = _kantorovich_cutting_stock(seed, equality)
    r = solve(P, time_limit=30)
    assert "kantorovich_bins" in r.stats   # detected (kantorovich.hpp)
    assert r.status == "optimal"
    assert P.is_feasible(r.x)
    assert abs(r.objective - gurobi_opt(P)) < 1e-6


# ------------------------------------------------------------ symmetry
def _coloring(seed, nv=9, nc=5, p=0.45):
    """Graph colouring with interchangeable colours: x_vc + x_uc <= y_c per
    edge and colour, sum_c x_vc = 1, minimise sum_c y_c (a full orbitope)."""
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    edges = [(u, v) for u in range(nv) for v in range(u + 1, nv) if rng.random() < p]
    n = nv * nc + nc
    x = lambda v, c: v * nc + c   # noqa: E731
    y = lambda c: nv * nc + c     # noqa: E731
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for v in range(nv):
        for c in range(nc):
            rows.append(r), cols.append(x(v, c)), vals.append(1.0)
        lo.append(1.0), hi.append(1.0)
        r += 1
    for (u, v) in edges:
        for c in range(nc):
            rows += [r, r, r]
            cols += [x(u, c), x(v, c), y(c)]
            vals += [1.0, 1.0, -1.0]
            lo.append(-np.inf), hi.append(0.0)
            r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, n))
    c = np.r_[np.zeros(nv * nc), np.ones(nc)]
    return MipProblem(A, np.array(lo), np.array(hi), np.zeros(n), np.ones(n), c, np.ones(n, dtype=bool))


def _binpacking(seed, items=10, bins=6, cap=20):
    """Bin packing, item-to-bin binaries x_ib and bin binaries y_b: sum_b
    x_ib = 1, sum_i w_i x_ib <= cap y_b, minimise sum_b y_b (identical bins)."""
    import scipy.sparse as sp
    rng = np.random.default_rng(seed)
    w = rng.integers(3, cap // 2 + 3, size=items)
    n = items * bins + bins
    rows, cols, vals, lo, hi = [], [], [], [], []
    for i in range(items):
        for b in range(bins):
            rows.append(i), cols.append(i * bins + b), vals.append(1.0)
        lo.append(1.0), hi.append(1.0)
    for b in range(bins):
        r = items + b
        for i in range(items):
            rows.append(r), cols.append(i * bins + b), vals.append(float(w[i]))
        rows.append(r), cols.append(items * bins + b), vals.append(-float(cap))
        lo.append(-np.inf), hi.append(0.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(items + bins, n))
    c = np.r_[np.zeros(items * bins), np.ones(bins)]
    return MipProblem(A, np.array(lo), np.array(hi), np.zeros(n), np.ones(n), c, np.ones(n, dtype=bool))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("make", ["coloring", "binpacking", "kantorovich"])
def test_symmetry_handling_keeps_the_optimum(seed, make):
    from fedhpc.mip import solve
    if make == "coloring":
        P = _coloring(seed, nv=13, nc=6, p=0.5)
    elif make == "binpacking":
        P = _binpacking(seed)
    else:
        P = _kantorovich_cutting_stock(seed, seed % 2 == 0)
    opts = dict(time_limit=60, arcflow=False, restart=False)
    on = solve(P, **opts)
    off = solve(P, symmetry=False, **opts)
    z = gurobi_opt(P)
    for r in (on, off):
        assert r.status == "optimal"
        assert P.is_feasible(r.x)
        assert abs(r.objective - z) < 1e-6
    # the instance's symmetry was found (on the presolved model) when a tree ran
    if on.stats.get("nodes", 0) > 1:
        assert on.stats.get("sym_generators", 0) > 0


@pytest.mark.parametrize("seed", range(3))
def test_solves_are_deterministic_in_work_units(seed):
    # Phase budgets are work units (work.hpp), not seconds: two solves of
    # one model take the same path (same work, pivots, nodes, point)
    from fedhpc.mip import solve
    P = _coloring(seed, nv=16, nc=7, p=0.5)
    opts = dict(time_limit=60, node_limit=150, lp_options={"threads": 1})
    a = solve(P, **opts)
    b = solve(P, **opts)
    for k in ("work", "lp_iterations", "nodes", "cut_rounds", "cuts_added"):
        assert a.stats.get(k) == b.stats.get(k), k
    assert a.status == b.status and a.objective == b.objective and a.bound == b.bound
    assert a.stats["work"] > 0


@pytest.mark.parametrize("seed", range(2))
def test_worker_threads_do_not_change_the_result(seed):
    # Worker tasks (feasibility jump during the root LP) join at fixed
    # points with their work: one thread or two, the same solve
    from fedhpc.mip import solve
    P = _coloring(seed, nv=16, nc=7, p=0.5)
    opts = dict(time_limit=60, node_limit=150, lp_options={"threads": 1})
    a = solve(P, threads=1, **opts)
    b = solve(P, threads=2, **opts)
    for k in ("work", "lp_iterations", "nodes", "fj_runs"):
        assert a.stats.get(k) == b.stats.get(k), k
    assert a.status == b.status and a.objective == b.objective and a.bound == b.bound


_CONFLICT_HITS = []


@pytest.mark.parametrize("seed", range(80))
def test_conflict_analysis_keeps_the_optimum(seed):
    """The tree's reason-based conflict analysis (propagation failures and
    node LP proofs, resolved over the trail into bound-literal conflicts,
    propagated with watched literals, one-literal ones as root bounds)
    never cuts off the optimum nor proves a feasible problem infeasible:
    small general-integer problems with tight rows, a bare tree (no
    presolve, cuts or heuristics, so the tree finds the failures), against
    enumeration. Over the seeds the analysis must have learned something."""
    import sys
    sys.path.insert(0, str(ROOT / "tests"))
    from test_mip_components import brute_opt, random_ip

    from fedhpc.mip import solve
    rng = random.Random(4100 + seed)
    P, _ = random_ip(rng, rng.randint(3, 7), rng.randint(4, 8), box=rng.choice([1, 2, 3]))
    if seed % 3 == 0:   # tighten the sides: infeasible problems too
        lo, hi = P.row_lo + rng.randint(0, 2), P.row_hi - rng.randint(0, 2)
        lo = np.minimum(lo, hi)
        P = MipProblem(P.A, lo, hi, P.lb, P.ub, P.c, P.integer)
    want = brute_opt(P)
    r = solve(P, time_limit=30, verbose=False, presolve=False, heuristics=False, cut_rounds=0, fj=False)
    _CONFLICT_HITS.append((r.stats.get("conflicts") or 0) + (r.stats.get("conflict_global") or 0))
    if want is None:
        assert r.status == "infeasible"
    else:
        assert r.status == "optimal"
        assert r.objective == pytest.approx(want, abs=1e-6 * max(1, abs(want)))
    if seed == 79:
        assert sum(_CONFLICT_HITS) > 0
