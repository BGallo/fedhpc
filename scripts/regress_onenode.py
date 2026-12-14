"""Regression check of the dispatch ILS and the memetic GA (ga_mid) on the
one-node generated instances (full factorial, data/generated, 108), against
the Gurobi optima of results/generated_bench/bench_io_noreduc.jsonl.

Self-contained: it imports fedhpc from whichever environment runs it, so the
same script times two builds (e.g. this tree's .venv and a baseline worktree's)
on the same cells. Per cell (instance, λ, arm) one JSON line: f1, f2, ĝ, gap to
ĝ*, wall / CPU / C++ total time, decode counts and a hash of the assignment.

    <python> scripts/regress_onenode.py --label new|base --out FILE [--threads 8] [NAME ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "data" / "generated"
BENCH = ROOT / "results" / "generated_bench" / "bench_io_noreduc.jsonl"
LAMS = ("0.25", "0.5", "0.75")
# Overseer's ga_mid preset on one-node instances (no urgent-first flag there)
GA_MID = dict(flags=12352, adapt=215, shortlist=48, pop_size=16, n_gen=120)


def ghat(lam, f1, f2, ref):
    f1_T, f2_T, f1_0, f2_0 = ref
    a = (f1 - f1_T) / (f1_0 - f1_T) if f1_0 > f1_T + 1e-9 else 0.0
    b = (f2 - f2_0) / (f2_T - f2_0) if f2_T > f2_0 + 1e-9 else 0.0
    return lam * a + (1 - lam) * b


def main():
    from fedhpc import moea
    from fedhpc.data import Instance

    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    bench = {(r := json.loads(l))["name"]: r for l in BENCH.open()}
    names = args.names or sorted(bench)
    for name in names:
        b = bench[name]
        ref = (b["lex_f1"]["f1"], b["lex_f1"]["f2"], b["lex_f2"]["f1"], b["lex_f2"]["f2"])
        inst = Instance.from_file(GEN / f"{name}.json")
        kw = dict(f1_T=ref[0], f2_T=ref[1], f1_0=ref[2], f2_0=ref[3], n_threads=args.threads, seed=args.seed,
                  return_stats=True)
        for lam in LAMS:
            gs = ghat(float(lam), b["lams"][lam]["gurobi"]["f1"], b["lams"][lam]["gurobi"]["f2"], ref)
            for arm in ("ils", "ga_mid"):
                c0, t0 = time.process_time(), time.perf_counter()
                if arm == "ils":
                    sol, st = moea.weighted_solve_dispatch(inst, float(lam), **kw)
                else:
                    sol, st = moea.weighted_solve_memetic(inst, float(lam), **GA_MID, **kw)
                wall, cpu = time.perf_counter() - t0, time.process_time() - c0
                g = ghat(float(lam), sol.f1, sol.f2, ref)
                h = hashlib.sha1(json.dumps(sorted(sol.assignment.items())).encode()).hexdigest()[:16]
                rec = dict(label=args.label, name=name, lam=lam, arm=arm, f1=sol.f1, f2=sol.f2, g=g, g_star=gs,
                           gap=100 * (g - gs) / gs if gs > 1e-12 else None, trivial=gs <= 1e-12,
                           wall=wall, cpu=cpu, total_ms=st.get("total_ms"), decodes=st.get("decodes"),
                           asgn=h, threads=args.threads)
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
