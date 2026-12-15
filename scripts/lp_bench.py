"""LP benchmark, like for like: fedlp (simplex, barrier) against HiGHS
(highspy: dual simplex, IPX + crossover) on MPS sets.

    uv run --no-sync python scripts/lp_bench.py run --set netlib --time-limit 300 --workers 4 --label netlib_v2
    uv run --no-sync python scripts/lp_bench.py report results/lp_bench/netlib_v2.jsonl

Protocol (identical for every solver):
- one subprocess per run, pinned to its own core (worker k -> the k-th core
  of this process's affinity), OMP/OpenBLAS at one thread;
- the same model: read once by fedhpc.mip.read_mps in the child and handed
  to both engines in memory (HiGHS through passModel), so parsing, the
  objective constant and bound conventions cannot differ;
- one thread: fedlp threads=1, HiGHS threads=1;
- tolerances: primal and dual feasibility 1e-7 (HiGHS's defaults; fedlp's
  own are 1e-9), barrier convergence 1e-8 (both engines' default);
- presolve: fedlp has no LP presolve, so the HiGHS solvers run with presolve
  off; "highs-*-pre" adds HiGHS with its presolve as a reference only;
- the timer covers the solve call only (model building and reading excluded
  for both);
- the result is checked by the same code on the model as read: max row and
  bound violation (relative to 1 + |bound|) and the objective c'x + offset.
  The report counts a run solved when its status is optimal, it finished
  within the time limit, its violation is <= 1e-6 and its objective agrees
  with the reference (the median of the solved runs' objectives) to 1e-6
  relative.

Solvers: fedlp-simplex, fedlp-ipm, highs-simplex, highs-ipm, highs-simplex-pre,
highs-ipm-pre. Sets: netlib, mittelmann, or list:<file> (one MPS path a line).
Results: results/lp_bench/<label>.jsonl. Time only on an otherwise idle machine.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "lpbench_data"
SETS = {"netlib": DATA / "netlib", "mittelmann": DATA / "mittelmann_mps"}
OUT = ROOT / "results" / "lp_bench"
TOL = 1e-7
SOLVERS = ("fedlp-simplex", "fedlp-ipm", "highs-simplex", "highs-ipm")

_CHILD = r"""
import json, os, sys, time
import numpy as np
from fedhpc.mip import read_mps
solver, path, tl, tol = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
opts = json.loads(sys.argv[5])
P = read_mps(path)
A = P.csc
c, lb, ub, lo, hi = (np.asarray(v, float) for v in (P.c, P.lb, P.ub, P.row_lo, P.row_hi))
out = dict(rows=P.m, cols=P.n, nnz=int(A.nnz))
if solver.startswith("fedlp"):
    from fedhpc.mip._native import _fedlp
    lp = _fedlp.Solver.ranged(list(lo), list(hi))
    o = lp.options
    o.threads, o.time_limit, o.primal_tol, o.dual_tol = 1, tl, tol, tol
    for k, v in opts.items():
        setattr(o, k, v)
    lp.add_columns(c, lb, ub, A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data.astype(float))
    t0 = time.perf_counter()
    st = int(lp.barrier(tl)) if solver == "fedlp-ipm" else int(lp.solve())
    out["seconds"] = time.perf_counter() - t0
    out["status"] = {0: "optimal", 1: "infeasible", 2: "unbounded", 3: "limit", 5: "numerical"}.get(st, str(st))
    s = lp.stats()
    out["iterations"] = s.get("iterations")
    x = np.asarray(lp.x(), float) if st == 0 else None
    if solver == "fedlp-ipm":
        info = lp.ipm_info()
        out.update(ipm_status=info["status"], ipm_iterations=info["iterations"], ipm_seconds=info["seconds"],
                   crossover_seconds=info["crossover_seconds"], iterative=info["iterative"])
        for k in ("basis_trials", "basis_swaps", "basis_factors", "basis_factor_seconds", "eta_pivots",
                  "push_refactors", "analyse_seconds", "cg_iterations", "basis_seconds", "pinf", "dinf", "push_seconds",
                  "push_ok", "reverse_pushes", "dual_push_pivots", "primal_push_pivots", "face_seconds", "face_pivots"):
            if k in info:
                out[k] = info[k]
else:
    import highspy
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", tl)
    h.setOptionValue("primal_feasibility_tolerance", tol)
    h.setOptionValue("dual_feasibility_tolerance", tol)
    h.setOptionValue("presolve", "on" if solver.endswith("-pre") else "off")
    h.setOptionValue("solver", "ipm" if "-ipm" in solver else "simplex")
    if "-ipm" in solver:
        h.setOptionValue("run_crossover", "on")
    for k, v in opts.items():
        h.setOptionValue(k, v)
    q = highspy.HighsLp()
    q.num_col_, q.num_row_ = P.n, P.m
    q.col_cost_, q.col_lower_, q.col_upper_ = c, lb, ub
    q.row_lower_, q.row_upper_ = lo, hi
    q.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    q.a_matrix_.start_, q.a_matrix_.index_, q.a_matrix_.value_ = A.indptr, A.indices, A.data
    q.offset_ = float(P.offset)
    h.passModel(q)
    t0 = time.perf_counter()
    h.run()
    out["seconds"] = time.perf_counter() - t0
    name = h.modelStatusToString(h.getModelStatus()).lower()
    out["status"] = {"optimal": "optimal", "infeasible": "infeasible", "unbounded": "unbounded",
                     "time limit reached": "limit"}.get(name, name)
    info = h.getInfo()
    out["iterations"] = int(info.simplex_iteration_count) + int(info.ipm_iteration_count)
    out["ipm_iterations"] = int(info.ipm_iteration_count)
    out["crossover_iterations"] = int(info.crossover_iteration_count)
    x = np.asarray(h.getSolution().col_value, float) if out["status"] == "optimal" else None
if x is not None:
    act = A @ x
    rv = np.maximum(np.maximum(lo - act, act - hi), 0.0) / (1.0 + np.minimum(np.abs(np.where(np.isfinite(lo), lo, 0)) + np.abs(np.where(np.isfinite(hi), hi, 0)), 1e300))
    bv = np.maximum(np.maximum(lb - x, x - ub), 0.0) / (1.0 + np.minimum(np.abs(np.where(np.isfinite(lb), lb, 0)) + np.abs(np.where(np.isfinite(ub), ub, 0)), 1e300))
    out["violation"] = float(max(rv.max(initial=0.0), bv.max(initial=0.0)))
    out["objective"] = float(c @ x + P.offset)
print(json.dumps(out))
"""


def instances(spec: str) -> list[Path]:
    if spec.startswith("list:"):
        return [Path(l.strip()) for l in open(spec[5:]) if l.strip() and not l.startswith("#")]
    d = SETS[spec]
    return sorted(p for p in d.iterdir() if p.name.endswith((".mps", ".mps.gz")))


def name_of(p: Path) -> str:
    return re.sub(r"\.mps(\.gz)?$", "", p.name)


def run_one(solver: str, path: Path, tl: float, opts: dict, core: int) -> dict:
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = ["taskset", "-c", str(core), sys.executable, "-I", "-c", _CHILD, solver, str(path), str(tl), str(TOL),
           json.dumps(opts)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=tl * 1.5 + 300, env=env)
    except subprocess.TimeoutExpired:
        return dict(status="killed", seconds=time.perf_counter() - t0)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    return dict(status="error", seconds=time.perf_counter() - t0, error=(p.stderr or "")[-600:])


def cmd_run(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.label}.jsonl"
    done = set()
    if out.exists():
        done = {(r["instance"], r["solver"]) for r in map(json.loads, open(out))}
    opts = {"fedlp": json.loads(a.fedlp_options or "{}"), "highs": json.loads(a.highs_options or "{}")}
    cores = sorted(os.sched_getaffinity(0))
    if a.workers > len(cores):
        raise SystemExit(f"{a.workers} workers but only {len(cores)} cores in the affinity mask")
    jobs = [(p, s) for p in instances(a.set) for s in a.solvers.split(",") if (name_of(p), s) not in done]
    import queue
    free = queue.Queue()
    for c in cores[:a.workers]:
        free.put(c)

    def one(job):
        p, s = job
        core = free.get()
        try:
            r = run_one(s, p, a.time_limit, opts[s.split("-")[0]], core)
        finally:
            free.put(core)
        r.update(instance=name_of(p), solver=s, time_limit=a.time_limit, protocol="v2")
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        obj = r.get("objective")
        print(f"{r['instance']:28s} {s:18s} {r['status']:10s} {r.get('seconds', 0):9.2f}s "
              f"obj {obj if obj is None else f'{obj:.10g}'} viol {r.get('violation')}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))


def solved_table(rows: list[dict]) -> tuple[dict, dict]:
    by: dict = {}
    for r in rows:
        by.setdefault(r["instance"], {})[r["solver"]] = r
    ref = {}
    for inst, d in by.items():
        objs = [r["objective"] for r in d.values() if r.get("status") == "optimal" and r.get("objective") is not None
                and (r.get("violation") or 0) <= 1e-6]
        ref[inst] = statistics.median(objs) if objs else None

    def ok(inst, r):
        if not r or r.get("status") != "optimal" or r.get("seconds", 1e30) > r["time_limit"]:
            return False
        if (r.get("violation") or 0) > 1e-6 or ref[inst] is None or r.get("objective") is None:
            return False
        return abs(r["objective"] - ref[inst]) <= 1e-6 * max(1.0, abs(ref[inst]))
    return by, {(i, s): ok(i, r) for i, d in by.items() for s, r in d.items()}


def cmd_report(a) -> None:
    rows = [json.loads(l) for f in a.files for l in open(f)]
    by, ok = solved_table(rows)
    solvers = sorted({r["solver"] for r in rows})
    print("solved (optimal, within the limit, violation <= 1e-6, objective = reference):")
    print("  ", {s: sum(ok.get((i, s), False) for i in by) for s in solvers})
    wrong = [(i, s, r.get("objective"), r.get("violation")) for i, d in by.items() for s, r in d.items()
             if r.get("status") == "optimal" and not ok[(i, s)] and r.get("seconds", 0) <= r["time_limit"]]
    print("claimed optimal but failed the check:", wrong)
    pairs = [("fedlp-simplex", "highs-simplex"), ("fedlp-ipm", "highs-ipm")]
    for x, y in pairs:
        if x not in solvers or y not in solvers:
            continue
        both = [(i, by[i][x]["seconds"], by[i][y]["seconds"]) for i in by if ok.get((i, x)) and ok.get((i, y))]
        tl = max(r["time_limit"] for r in rows)
        allv = [(min(by[i][x]["seconds"], tl) if ok.get((i, x)) else tl, min(by[i][y]["seconds"], tl) if ok.get((i, y)) else tl)
                for i in by if x in by[i] and y in by[i]]
        sg = lambda v: math.exp(sum(math.log(t + 1) for t in v) / len(v)) - 1
        nt = [b for b in both if max(b[1], b[2]) >= 0.1]
        g = math.exp(sum(math.log(b[1] / b[2]) for b in nt) / len(nt)) if nt else float("nan")
        print(f"{x} vs {y}: solved {sum(ok.get((i, x), False) for i in by)} vs {sum(ok.get((i, y), False) for i in by)}; "
              f"sgm time (shift 1 s, failures at the limit) {sg([v[0] for v in allv]):.2f} vs {sg([v[1] for v in allv]):.2f} s; "
              f"both solved and >= 0.1 s: {len(nt)}, geomean time ratio {g:.2f}")
        for i, t1, t2 in sorted(nt, key=lambda b: -b[1] / b[2])[:a.worst]:
            print(f"     {i:26s} {t1:9.2f} vs {t2:9.2f} s  ({t1 / t2:5.1f}x)")
        print("     only ours:", [i for i in by if ok.get((i, x)) and not ok.get((i, y))],
              " only HiGHS:", [i for i in by if ok.get((i, y)) and not ok.get((i, x))])
    if a.verbose:
        for inst in sorted(by):
            print(f"{inst:26s}", "  ".join(f"{s}:{'OK' if ok[(inst, s)] else by[inst][s]['status'][:5]}/{by[inst][s].get('seconds', 0):.1f}"
                                           for s in solvers if s in by[inst]))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", required=True)
    r.add_argument("--solvers", default=",".join(SOLVERS))
    r.add_argument("--time-limit", type=float, default=300.0)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--label", required=True)
    r.add_argument("--fedlp-options", default="", help="JSON dict of fedlp Options (on top of the protocol's)")
    r.add_argument("--highs-options", default="", help="JSON dict of HiGHS options (on top of the protocol's)")
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--worst", type=int, default=8)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
