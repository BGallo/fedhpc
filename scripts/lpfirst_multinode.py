"""LP-first exact engine (fedhpc.lpfirst) on the multi-node generated instances
(data/generated_multinode), against the compact Gurobi solves of
results/generated_bench/multinode/exact.jsonl where they exist.

Per instance: reference points with reference_points_lpfirst (lex-min (f1, f2)
-> f1_T, f2_T; min f1 s.t. f2 <= 0 -> f1_0, or lex-min (f2, f1) when no
schedule is free), then the weighted sums at λ = 0.25 / 0.5 / 0.75 in the
Pareto box (f1 <= f1_0, f2 <= f2_T), each with --time-limit seconds. One
line per instance in results/generated_bench/multinode/lpfirst.jsonl.

    uv run python scripts/lpfirst_multinode.py [--threads 32] [--time-limit 900] [NAME ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bench_multinode import DATA, LAMS, OUT, ghat  # noqa: E402


def run_one(name: str, threads: int, limit: float, backend: str) -> dict:
    from fedhpc import lpfirst
    from fedhpc.data import Instance
    from fedhpc.formulations import configure_env
    from fedhpc.model import weighted_sum_terms
    configure_env()
    # REFERENCE_OPTIONS' tuned settings (no LNS sweeps, aggregated LP) on the chosen backend and threads
    opts = lpfirst.LPFirstOptions(mip_threads=threads, lp_threads=threads, backend=backend, lns_sweeps=0,
                                  aggregate_lp=True)
    inst = Instance.from_file(DATA / f"{name}.json")
    rec = dict(name=name, threads=threads, time_limit=limit, backend=backend)
    t = time.perf_counter()
    rp = lpfirst.reference_points_lpfirst(inst, time_limit=4 * limit, options=opts, require_certified=False)
    rec["refs"] = dict(values=rp.refs, certified=rp.certified, f1_0_bound=rp.f1_0_bound,
                       t=time.perf_counter() - t,
                       phases={k: v for k, v in rp.stats.items() if isinstance(v, dict)})
    print(name, "refs", rp.refs, "certified", rp.certified, "%.1fs" % rec["refs"]["t"], flush=True)
    f1_T, f2_T, f1_0, f2_0 = rp.refs
    rec["lams"] = {}
    for lam in LAMS:
        w1, w2, _c = weighted_sum_terms(lam, f1_T, f2_T, f1_0, f2_0)
        st: dict = {}
        t = time.perf_counter()
        res = lpfirst.solve_lpfirst(inst, w1, w2, f1_0, f2_T, time_limit=limit, options=opts, stats=st)
        wall = time.perf_counter() - t
        sol = lpfirst._solution(inst, res)
        inst.check_schedule(sol.assignment)
        rec["lams"][str(lam)] = dict(status=res.status, how=res.how, f1=sol.f1, f2=sol.f2,
                                     g=ghat(lam, sol.f1, sol.f2, rp.refs), t=wall,
                                     bound_gap=(res.objective - res.bound) / max(abs(res.objective), 1e-12))
        print(name, lam, res.status, res.how, "g=%.6f" % rec["lams"][str(lam)]["g"], "%.1fs" % wall, flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--time-limit", type=float, default=900.0)
    ap.add_argument("--backend", default="gurobi")
    args = ap.parse_args()
    names = args.names or sorted(p.stem for p in DATA.glob("*_mn.json"))
    path = OUT / "lpfirst.jsonl"
    for n in names:
        rec = run_one(n, args.threads, args.time_limit, args.backend)
        with path.open("a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")


if __name__ == "__main__":
    main()
