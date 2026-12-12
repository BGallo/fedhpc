"""LP benchmark: fedlp (dual simplex, barrier) against HiGHS (simplex, IPX)
on MPS sets, one subprocess per run (time limit enforced, memory isolated).

    uv run --no-sync python scripts/lp_bench.py run --set netlib --solvers fedlp-simplex,highs-simplex \
        --time-limit 300 --workers 4 --label netlib_v1
    uv run --no-sync python scripts/lp_bench.py report results/lp_bench/netlib_v1.jsonl

Sets: netlib, mittelmann (all MPS in the directories below), or
list:<file> with one MPS path per line. Results: results/lp_bench/<label>.jsonl,
one line per (instance, solver): status, objective, seconds (wall, in the
child), iterations. HiGHS is the patched build in ../highs-custom (bin/highs).
Timing is only meaningful on an otherwise idle machine.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "lpbench_data"
SETS = {"netlib": DATA / "netlib", "mittelmann": DATA / "mittelmann_mps"}
HIGHS = ROOT.parent / "highs-custom" / "bin" / "highs"
OUT = ROOT / "results" / "lp_bench"

# the child: fedlp on one MPS file, a JSON line on stdout
_CHILD = r"""
import json, sys, time
import numpy as np
from fedhpc.mip import read_mps
from fedhpc.mip._native import _fedlp
path, method, tl = sys.argv[1], sys.argv[2], float(sys.argv[3])
opts = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
t0 = time.perf_counter()
P = read_mps(path)
t_read = time.perf_counter() - t0
t0 = time.perf_counter()
lp = _fedlp.Solver.ranged(list(P.row_lo), list(P.row_hi))
lp.options.time_limit = tl
for k, v in opts.items():
    setattr(lp.options, k, v)
A = P.csc
lp.add_columns(P.c.astype(float), P.lb.astype(float), P.ub.astype(float), A.indptr.astype(np.int32),
               A.indices.astype(np.int32), A.data.astype(float))
st = lp.barrier(tl) if method == "ipm" else lp.solve()
secs = time.perf_counter() - t0
names = {0: "optimal", 1: "infeasible", 2: "unbounded", 3: "limit", 4: "numerical"}
s = lp.stats()
out = dict(status=names.get(int(st), str(st)), objective=lp.objective + P.offset if int(st) == 0 else None,
           seconds=secs, read_seconds=t_read, iterations=s.get("iterations"), rows=P.m, cols=P.n)
if method == "ipm":
    info = lp.ipm_info()
    out.update(ipm_status=info["status"], ipm_iterations=info["iterations"], ipm_seconds=info["seconds"],
               crossover_seconds=info["crossover_seconds"])
print(json.dumps(out))
"""


def instances(spec: str) -> list[Path]:
    if spec.startswith("list:"):
        return [Path(l.strip()) for l in open(spec[5:]) if l.strip() and not l.startswith("#")]
    d = SETS[spec]
    return sorted(p for p in d.iterdir() if p.name.endswith((".mps", ".mps.gz")))


def name_of(p: Path) -> str:
    return re.sub(r"\.mps(\.gz)?$", "", p.name)


def run_fedlp(path: Path, method: str, tl: float, opts: dict) -> dict:
    cmd = [sys.executable, "-I", "-c", _CHILD, str(path), method, str(tl), json.dumps(opts)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=tl * 1.5 + 120)
    except subprocess.TimeoutExpired:
        return dict(status="timeout", seconds=time.perf_counter() - t0)
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    return dict(status="error", seconds=time.perf_counter() - t0, error=(p.stderr or "")[-400:])


def run_highs(path: Path, method: str, tl: float) -> dict:
    cmd = [str(HIGHS), "--model_file", str(path), "--solver", "ipm" if method == "ipm" else "simplex",
           "--time_limit", str(tl), "--threads", "1"]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=tl * 1.5 + 120)
    except subprocess.TimeoutExpired:
        return dict(status="timeout", seconds=time.perf_counter() - t0)
    o = p.stdout
    get = lambda pat: (m.group(1).strip() if (m := re.search(pat, o)) else None)
    status = (get(r"Model status\s*:\s*(.*)") or "error").lower()
    status = {"optimal": "optimal", "infeasible": "infeasible", "unbounded": "unbounded",
              "time limit reached": "limit"}.get(status, status)
    obj = get(r"Objective value\s*:\s*(\S+)")
    its = get(r"Simplex\s+iterations:\s*(\d+)") if method != "ipm" else get(r"IPM\s+iterations:\s*(\d+)")
    run = get(r"HiGHS run time\s*:\s*(\S+)")
    return dict(status=status, objective=float(obj) if obj and status == "optimal" else None,
                seconds=float(run) if run else time.perf_counter() - t0, iterations=int(its) if its else None)


def cmd_run(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.label}.jsonl"
    done = set()
    if out.exists():
        for l in open(out):
            r = json.loads(l)
            done.add((r["instance"], r["solver"]))
    opts = json.loads(a.fedlp_options) if a.fedlp_options else {}
    jobs = [(p, s) for p in instances(a.set) for s in a.solvers.split(",") if (name_of(p), s) not in done]

    def one(job):
        p, s = job
        engine, method = s.split("-", 1)
        r = run_highs(p, method, a.time_limit) if engine == "highs" else run_fedlp(p, method, a.time_limit, opts)
        r.update(instance=name_of(p), solver=s, time_limit=a.time_limit)
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
        obj = r.get("objective")
        print(f"{r['instance']:28s} {s:14s} {r['status']:10s} {r['seconds']:9.2f}s "
              f"obj {obj if obj is None else f'{obj:.10g}'}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))


def cmd_report(a) -> None:
    rows = [json.loads(l) for f in a.files for l in open(f)]
    by = {}
    for r in rows:
        by.setdefault(r["instance"], {})[r["solver"]] = r
    solvers = sorted({r["solver"] for r in rows})
    print("solved:", {s: sum(1 for d in by.values() if d.get(s, {}).get("status") == "optimal") for s in solvers})
    # shifted geometric mean (shift 1 s) over instances every solver solved; failures at the limit
    for s in solvers:
        ts = [max(d[s]["seconds"], 0) if d.get(s, {}).get("status") == "optimal" else d.get(s, {}).get("time_limit", 300)
              for d in by.values() if s in d]
        print(f"{s:16s} sgm time (all, failures at limit): {math.exp(sum(math.log(t + 1) for t in ts) / len(ts)) - 1:.2f} s")
    mism = []
    for inst, d in by.items():
        objs = [(s, r["objective"]) for s, r in d.items() if r.get("objective") is not None]
        for s, v in objs:
            for s2, v2 in objs:
                if abs(v - v2) > 1e-6 * max(1.0, abs(v), abs(v2)):
                    mism.append((inst, s, v, s2, v2))
    print("objective mismatches:", sorted(set(tuple(sorted([m[:3], (m[0],) + m[3:]])) for m in mism))[:20])
    if a.verbose:
        for inst in sorted(by):
            print(f"{inst:28s}", "  ".join(f"{s}:{by[inst][s]['status'][:4]}/{by[inst][s]['seconds']:.1f}"
                                           for s in solvers if s in by[inst]))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", required=True)
    r.add_argument("--solvers", default="fedlp-simplex,fedlp-ipm,highs-simplex,highs-ipm")
    r.add_argument("--time-limit", type=float, default=300.0)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--label", required=True)
    r.add_argument("--fedlp-options", default="", help="JSON dict of fedlp Options")
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    p.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
