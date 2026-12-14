"""Re-solve the Gurobi cells of bench_io_noreduc that hit the 600 s limit.

For the MOSPACE (JSC) review (N2): the paper claimed all 324 weighted cells were
optimal; the bench has 8 cost-first (lex f2) reference solves and 2 weighted
solves with status "feasible". This script re-solves, per affected instance,

* the lexicographic extremes that were not optimal, then
* the three weighted cells (λ 0.25/0.5/0.75) with the new reference points,

with a longer limit (default 3600 s per solve, 4 threads, MIPGap 0) on the
reduced SpaceTime formulation (N1, R1–R3 and the lex deadlines, all exact on
these single-node instances), Presolve=0 in lex phase 2 (the dense primary-fix
row can stall presolve). Every schedule is checked against the model.

    uv run python scripts/resolve_timelimited.py [--time-limit 3600] [--workers 3]

Output: results/generated_bench/resolve_timelimited.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
GB = ROOT / "results" / "generated_bench"
BENCH = GB / "bench_io_noreduc.jsonl"
OUT = GB / "resolve_timelimited.jsonl"
LAMS = ("0.25", "0.5", "0.75")


def _g(lam, f1, f2, ref):
    f1_T, f2_T, f1_0 = ref
    if f1_0 <= f1_T + 1e-9 or f2_T <= 1e-9:
        return f2
    return lam * (f1 - f1_T) / (f1_0 - f1_T) + (1 - lam) * f2 / f2_T


def run_one(rec, threads, tl):
    from fedhpc import instance_gen as gen
    from fedhpc.data import Instance
    from fedhpc.formulations import SpaceTimeFormulation
    from fedhpc.model import solve_f1, solve_f2, solve_weighted_sum

    inst = Instance.from_file(gen.DATA / "generated" / f"{rec['name']}.json")
    fmt = SpaceTimeFormulation()
    grb = dict(OutputFlag=0, Threads=threads, TimeLimit=tl, MIPGap=0)
    p2 = dict(Presolve=0)
    out = dict(name=rec["name"], time_limit=tl, old={k: rec[k] for k in ("lex_f1", "lex_f2")},
               old_lams={l: rec["lams"][l]["gurobi"] for l in LAMS})
    new = {}
    for key, fn in (("lex_f1", solve_f1), ("lex_f2", solve_f2)):
        if rec[key]["status"] == "optimal":
            new[key] = dict(rec[key], resolved=False)
            continue
        t = time.perf_counter()
        s = fn(inst, formulation=fmt, phase2_params=p2, **grb)
        inst.check_schedule(s.assignment)
        new[key] = dict(status=s.status, f1=s.f1, f2=s.f2, t=time.perf_counter() - t, resolved=True)
    out.update(new)
    ref = (new["lex_f1"]["f1"], new["lex_f1"]["f2"], new["lex_f2"]["f1"])
    f2_0 = new["lex_f2"]["f2"]
    out["ref_changed"] = any(abs(a - b) > 1e-6 for a, b in zip(
        ref, (rec["lex_f1"]["f1"], rec["lex_f1"]["f2"], rec["lex_f2"]["f1"])))
    out["lams"] = {}
    for lam in LAMS:
        t = time.perf_counter()
        sw = solve_weighted_sum(inst, float(lam), *ref, formulation=fmt, f2_0=f2_0, **grb)
        inst.check_schedule(sw.assignment)
        out["lams"][lam] = dict(status=sw.status, f1=sw.f1, f2=sw.f2, g=_g(float(lam), sw.f1, sw.f2, ref),
                                t=time.perf_counter() - t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=3600)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    bench = [json.loads(l) for l in BENCH.read_text().splitlines() if l.strip()]
    todo = [r for r in bench if r["lex_f1"]["status"] != "optimal" or r["lex_f2"]["status"] != "optimal"
            or any(r["lams"][l]["gurobi"]["status"] != "optimal" for l in LAMS)]
    done = set()
    if OUT.exists():
        done = {json.loads(l)["name"] for l in OUT.read_text().splitlines() if l.strip()}
    todo = [r for r in todo if r["name"] not in done]
    print(f"{len(todo)} instances: {[r['name'] for r in todo]}", flush=True)
    with ProcessPoolExecutor(args.workers) as ex, open(OUT, "a") as f:
        futs = {ex.submit(run_one, r, args.threads, args.time_limit): r["name"] for r in todo}
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"{futs[fut]} FAILED {type(e).__name__}: {e}", flush=True)
                continue
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(rec["name"], rec["lex_f2"]["status"], "ref_changed", rec["ref_changed"],
                  {l: (v["status"], round(v["g"], 5), round(rec["old_lams"][l]["g"], 5))
                   for l, v in rec["lams"].items()}, flush=True)


if __name__ == "__main__":
    main()
