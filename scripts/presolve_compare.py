"""Presolve reductions: fedmip vs Gurobi vs HiGHS, per instance.

    uv run python scripts/presolve_compare.py [--set miplib|kramer] [--limit N] [--out file.jsonl]

For each model: rows / columns / nonzeros left by each presolve, and seconds.
Gurobi: Model.presolve() (Presolve=2 is not forced: its default level, as in a
solve). HiGHS: Highs.presolve(). fedmip: the native presolve (fedmip's
defaults). The summary lists the instances where fedmip keeps the most
columns beyond the best of the other two.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIPLIB = ROOT / "benchmarks" / "mip" / "miplib2017" / "benchmark-v2"
MPS = ROOT / "results" / "mip_bench" / "mps"


def fed(path):
    from fedhpc import _fedmip
    from fedhpc.mip import read_mps
    from fedhpc.mip._native import model
    M = model(read_mps(path))
    t = time.perf_counter()
    Q, _, st = _fedmip.presolve(M, {})
    sec = time.perf_counter() - t
    if Q is None:
        return dict(rows=0, cols=0, nnz=0, sec=sec, status=st.get("status"))
    a = Q.arrays()
    return dict(rows=Q.m, cols=Q.n, nnz=len(a["indices"]), sec=sec, status=st.get("status"))


def gurobi(path, tl):
    import gurobipy as gp
    env = gp.Env(params={"OutputFlag": 0, "Threads": 1, "TimeLimit": tl})
    m = gp.read(str(path), env)
    t = time.perf_counter()
    p = m.presolve()
    sec = time.perf_counter() - t
    return dict(rows=p.NumConstrs, cols=p.NumVars, nnz=p.NumNZs, sec=sec)


def highs(path):
    import highspy
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.readModel(str(path))
    t = time.perf_counter()
    h.presolve()
    sec = time.perf_counter() - t
    lp = h.getPresolvedLp()
    return dict(rows=lp.num_row_, cols=lp.num_col_, nnz=len(lp.a_matrix_.value_), sec=sec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="miplib", choices=["miplib", "kramer"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-nnz", type=float, default=2e6, help="skip larger models (file size proxy)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    files = sorted(MIPLIB.glob("*.mps.gz")) if args.set == "miplib" else sorted(MPS.glob("*_N*_M*_R*_1.mps.gz"))
    if args.only:
        files = [f for f in files if f.name.split(".")[0] in args.only]
    if args.limit:
        files = files[: args.limit]
    out = open(args.out, "a") if args.out else None
    done = set()
    if args.out and Path(args.out).exists():
        done = {json.loads(l)["instance"] for l in open(args.out)}
    for f in files:
        name = f.name.split(".")[0]
        if name in done or f.stat().st_size > args.max_nnz * 12:
            continue
        rec = dict(instance=name)
        for k, fn in (("fed", lambda: fed(f)), ("grb", lambda: gurobi(f, 60)), ("highs", lambda: highs(f))):
            try:
                rec[k] = fn()
            except Exception as e:  # noqa: BLE001 - a failing presolve is a data point
                rec[k] = dict(error=str(e)[:200])
        print(json.dumps(rec), flush=True)
        if out:
            out.write(json.dumps(rec) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
