"""Warm dual re-solve after adding cut rows, outside the MIP.

usage: lp_warm_cut_repro.py <lp.mps[.gz]> <k> ["<fedlp options dict>"] [network 0/1]

The model's last k rows are taken as cuts: the LP without them is solved,
the k rows are added and the LP re-solved warm (the root cut loop's step).
Prints status, objective, pivots and seconds of both solves.

results/lp_cases/bobin_cutlp_31cuts.mps.gz (neos-3402294-bobin's root LP with
its first round's 31 cuts): under dual_perturb_mode 2 (the root's) the warm
re-solve drifts (dual infeasibilities from ~1.7 k pivots, x_B to 1e12) and
never finishes; mode 0 takes ~100 pivots, HiGHS ~400 cold. FEDLP_DUAL_TRACE=1
(and FEDLP_DUAL_TRACE_FROM / _TO) prints the dual's progress.
"""
import sys
import time

from fedhpc.mip import read_mps
from fedhpc.mip.lp import LpRelaxation
from fedhpc.mip.problem import MipProblem

path, k = sys.argv[1], int(sys.argv[2])
opts = eval(sys.argv[3]) if len(sys.argv) > 3 else {}   # noqa: S307 - a debugging script's option dict
NET = bool(int(sys.argv[4])) if len(sys.argv) > 4 else False
Q = read_mps(path)
A = Q.A.tocsr()
m0 = Q.m - k
base = MipProblem(A=A[:m0], c=Q.c, lb=Q.lb, ub=Q.ub, row_lo=Q.row_lo[:m0], row_hi=Q.row_hi[:m0], integer=Q.integer)
L = LpRelaxation(base, {"threads": 1, **opts}, network=NET)
t = time.perf_counter()
st = L.solve()
it0 = L.stats.iterations
print("base", st, L.objective, it0, round(time.perf_counter() - t, 3))
rows = []
for r in range(m0, Q.m):
    s, e = A.indptr[r], A.indptr[r + 1]
    rows.append((A.indices[s:e].copy(), A.data[s:e].copy(), Q.row_lo[r], Q.row_hi[r]))
L.add_rows(rows)
t = time.perf_counter()
st = L.solve()
print("warm", st, L.objective, L.stats.iterations - it0, round(time.perf_counter() - t, 3))
