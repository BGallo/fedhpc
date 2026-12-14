"""GA-mid on the 108 generated instances with exact vs heuristic reference points.

For the MOSPACE (JSC) review, blocking item 1: does the paper's GA give the same
quality when it normalizes with heuristic reference points instead of Gurobi's
exact ones, and do its plans satisfy the MILP's constraints, the turnaround cap
f1 <= f1^0 included?

Per instance:

* ``exact``: the bench's Gurobi lexicographic extremes (bench_io_noreduc.jsonl),
  as in the paper's table.
* ``heur``: the best heuristic reference points. Candidates, all feasible
  schedules found without Gurobi or any MIP:
    - GA-mid itself on the raw extreme weights (time-first: w = (1, 0), then
      (1e6, 1) capped at f1_T + 0.5; cost-first: (1, 1e6)), seeds 42/1/7;
    - the dispatch-ILS estimator (moea._dispatch_raw), same weights, seeds 42/1/7;
    - the greedy earliest-completion and on-prem least-slack list schedules;
    - cost-first only, when every job has an on-prem option (min f1 on
      premises): the ILS dispatch with the urgent-first priority and SPT with
      late placement of window-tight jobs plus left shifts, both on the
      instance without its cloud types (scripts/cost_first_probe.py).
  The slot-genome estimator of moea.heuristic_weighted_sum_reference (the
  online default for one-node instances) is left out: 100-300 s per W2
  instance, and dominated by these on every instance tried.
  The time-first pair (f1_T, f2_T) is the lexicographically smallest (f1, f2)
  over the time-first candidates and the cost-first pair (f1_0, f2_0) the
  smallest (f2, f1) over the cost-first ones, each pair taken from one
  schedule so that it is attainable.

For each reference set, GA-mid (the paper's configuration) runs at
λ ∈ {0.25, 0.5, 0.75} with seeds 42/1/7. Every plan is checked against the
original model (all jobs placed, eligibility, release/horizon, capacity) and
the cap f1 <= exact f1^0, and scored with the *exact* normalized objective g
(bench convention: g = f2 on trivial instances, f2^T = 0).

    uv run python scripts/ga_ref_study.py [--workers 3] [--threads 4] [--names ...]

Output: results/generated_bench/ga_ref_study/runs.jsonl (one record per
instance; resumable).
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
OUT = GB / "ga_ref_study" / "runs.jsonl"
LAMS = ("0.25", "0.5", "0.75")
SEEDS = (42, 1, 7)
GAMID = dict(flags=12352, shortlist=48, pop_size=16, n_gen=120, adapt=215)
EPS = 1e-9


def g_exact(lam, f1, f2, ref, trivial):
    f1_T, f2_T, f1_0 = ref
    if trivial or f1_0 <= f1_T + EPS or f2_T <= EPS:
        return f2
    return lam * (f1 - f1_T) / (f1_0 - f1_T) + (1 - lam) * f2 / f2_T


def _pick(time_first, cost_first):
    """Best reference points over the candidates: the smallest f1_T (ties within
    0.5, the estimator's own cap slack, broken by the lower f2_T), and the
    smallest f2_0 (ties within a cent broken by the lower f1_0)."""
    m1 = min(p[0] for p in time_first)
    tf = min((p for p in time_first if p[0] <= m1 + 0.5), key=lambda p: (p[1], p[0]))
    m2 = min(p[1] for p in cost_first)
    cf = min((p for p in cost_first if p[1] <= m2 + 0.01), key=lambda p: (p[0], p[1]))
    return tf, cf


def _same_refs(a, b):
    return all(abs(a[k] - b[k]) <= 1e-6 * max(1.0, abs(a[k])) for k in ("f1_T", "f2_T", "f1_0", "f2_0"))


def _gamid_raw(inst, w1, w2, f1_cap, seed, threads):
    """(f1, f2) of GA-mid (the paper's configuration) at raw weights (w1, w2) and cap f1_cap."""
    from fedhpc import moea
    _a, f1, f2, _g, _st = moea._ext.weighted_memetic(
        n_jobs=len(inst.jobs), job_slots=moea._job_slots_ext(inst, require_unit=False),
        type_cap=moea._type_cap(inst, require_unit=False), init_occ=moea._init_occ(inst),
        H=inst.horizon, jobs=moea._dispatch_jobs(inst), w1=w1, w2=w2, f1_cap=f1_cap, seed=seed,
        n_threads=threads, ls_moves=8, restart_patience=6, xover_mode=2, mu=-1.0, ablate=0,
        nodes=moea._dispatch_nodes(inst), **GAMID)
    return f1, f2


def heuristic_refs(inst, name, threads):
    """Candidates as (f1, f2, source). A time-first candidate of an estimator is
    its (f1_T, f2_T) pair as moea.heuristic_weighted_sum_reference forms it: f1_T
    from the f1-only solve, f2_T the cost of the solve capped at f1_T + 0.5. A
    baseline schedule is its own (f1, f2)."""
    from fedhpc import baselines, moea

    import cost_first_probe as cfp

    t0 = time.perf_counter()
    time_first, cost_first, times = [], [], {}
    estimators = [(f"gamid_s{s}", s, "gamid") for s in SEEDS] + [(f"ils_s{s}", s, "ils") for s in SEEDS]
    for tag, seed, kind in estimators:
        tc = time.perf_counter()
        if kind == "gamid":
            solve = lambda w1, w2, cap, seed=seed: _gamid_raw(inst, w1, w2, cap, seed, threads)  # noqa: E731
        else:
            solve = lambda w1, w2, cap, seed=seed: moea._dispatch_raw(  # noqa: E731
                inst, w1, w2, cap, seed=seed, n_threads=threads)
        f1T, _ = solve(1.0, 0.0, 1e18)
        _, f2T = solve(1e6, 1.0, f1T + 0.5)
        time_first.append((f1T, f2T, tag))
        cost_first.append((*solve(1.0, 1e6, 1e18), tag))
        times[tag] = time.perf_counter() - tc
    g = baselines.greedy_earliest_completion(inst)
    time_first.append((g.f1, g.f2, "greedy")); cost_first.append((g.f1, g.f2, "greedy"))
    o = baselines.onprem_only_spt(inst)
    if len(o.assignment) == len(inst.jobs):
        cost_first.append((o.f1, o.f2, "onprem_least_slack"))
    onprem = baselines._onprem_ids(inst)
    if all(any(m in onprem for m in inst.F[j.id]) for j in inst.jobs):
        # A free schedule exists, so the cost-first extreme is min f1 on premises only:
        # the urgent-first dispatch and SPT with late placement of window-tight jobs
        # (scripts/cost_first_probe.py), on the instance without its cloud types.
        oi = cfp.onprem_instance(name)
        tc = time.perf_counter()
        f1, k = cfp.ils_raw(oi, 42, 64 | 4096 | 8192 | cfp.URGENT, threads)
        if k == len(oi.jobs):
            cost_first.append((f1, 0.0, "onprem_ils_urgent"))
        times["onprem_ils_urgent"] = time.perf_counter() - tc
        tc = time.perf_counter()
        f1, k, _r = cfp.spt_alap_shift(oi)
        if k == len(oi.jobs):
            cost_first.append((f1, 0.0, "onprem_spt_alap_shift"))
        times["onprem_spt_alap_shift"] = time.perf_counter() - tc
    tf, cf = _pick(time_first, cost_first)
    return dict(f1_T=tf[0], f2_T=tf[1], f1_0=cf[0], f2_0=cf[1], src_T=tf[2], src_0=cf[2],
                t=time.perf_counter() - t0, t_by_source=times,
                candidates=dict(time_first=time_first, cost_first=cost_first))


def run_one(rec, threads, prev=None):
    from fedhpc import instance_gen as gen
    from fedhpc.data import Instance
    from fedhpc.moea import weighted_solve_memetic

    inst = Instance.from_file(gen.DATA / "generated" / f"{rec['name']}.json")
    exact = (rec["lex_f1"]["f1"], rec["lex_f1"]["f2"], rec["lex_f2"]["f1"])
    trivial = rec["lex_f1"]["f2"] == 0
    out = dict(name=rec["name"], cls=rec["cls"], workload=rec["workload"], count=rec["count"],
               load=rec["load"], io=rec["io"], trivial=trivial, n_jobs=len(inst.jobs),
               exact_ref=dict(f1_T=exact[0], f2_T=exact[1], f1_0=exact[2], f2_0=rec["lex_f2"]["f2"],
                              status=(rec["lex_f1"]["status"], rec["lex_f2"]["status"])))
    out["heur_ref"] = h = heuristic_refs(inst, rec["name"], threads)
    refsets = {"exact": (exact[0], exact[1], exact[2], 0.0),
               "heur": (h["f1_T"], h["f2_T"], h["f1_0"], h["f2_0"])}
    out["lams"] = {}
    for lam in LAMS:
        L = float(lam)
        gur = rec["lams"][lam]["gurobi"]
        cell = dict(gurobi=dict(g=gur["g"], f1=gur["f1"], f2=gur["f2"], status=gur["status"], t=gur["t"]))
        for key, (r1, r2, r3, r4) in refsets.items():
            if prev is not None and (key == "exact" or _same_refs(prev["heur_ref"], h)):
                cell[key] = prev["lams"][lam][key]          # same reference points: same runs
                continue
            runs = []
            for seed in SEEDS:
                t = time.perf_counter()
                sol = weighted_solve_memetic(inst, L, f1_T=r1, f2_T=r2, f1_0=r3, f2_0=r4,
                                             seed=seed, n_threads=threads, **GAMID)
                dt = time.perf_counter() - t
                viol = inst.schedule_violations(sol.assignment, complete=True)
                runs.append(dict(seed=seed, f1=sol.f1, f2=sol.f2, t=dt,
                                 placed=len(sol.assignment), n_viol=len(viol), viol=viol[:3],
                                 cap_ok=sol.f1 <= exact[2] + 1e-6,
                                 g=g_exact(L, sol.f1, sol.f2, exact, trivial)))
            cell[key] = runs
        out["lams"][lam] = cell
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--names", nargs="*")
    args = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    bench = [json.loads(l) for l in BENCH.read_text().splitlines() if l.strip()]
    done = set()
    if OUT.exists():
        done = {json.loads(l)["name"] for l in OUT.read_text().splitlines() if l.strip()}
    todo = [r for r in bench if r["name"] not in done and (not args.names or r["name"] in args.names)]
    # exact-reference GA runs of earlier versions of this study are reused (same instance,
    # reference points, seeds and code); heuristic-reference runs are redone unless the
    # reference points are unchanged.
    prev = {}
    for name in ("runs_v2_bigest.jsonl", "runs_v4_gamid.jsonl"):
        f = OUT.parent / name
        if f.exists():
            for l in f.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    prev[r["name"]] = r
    with ProcessPoolExecutor(args.workers) as ex, open(OUT, "a") as f:
        futs = {ex.submit(run_one, r, args.threads, prev.get(r["name"])): r["name"] for r in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                print(f"[{k}/{len(todo)}] {futs[fut]} FAILED {type(e).__name__}: {e}", flush=True)
                continue
            f.write(json.dumps(rec) + "\n"); f.flush()
            msg = " ".join(f"{l}: ex {min(x['g'] for x in c['exact']):.4f} he {min(x['g'] for x in c['heur']):.4f} "
                           f"grb {c['gurobi']['g']:.4f}" for l, c in rec["lams"].items())
            print(f"[{k}/{len(todo)}] {rec['name']} href {rec['heur_ref']['t']:.0f}s {msg}", flush=True)


if __name__ == "__main__":
    main()
