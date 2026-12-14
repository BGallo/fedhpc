"""Multi-node generated instances (scripts/build_multinode_instances.py):
Gurobi optima against the dispatch ILS and the memetic GA (Overseer's
ga_mid), each with the fast decode engine (DEngine, default) and with the
reference decoder (flags 16384).

Phase --exact (one instance at a time, all cores by default): Gurobi lex-min
(f1, f2) and (f2, f1) anchors, then the weighted sum at each λ, with the
default SpaceTime reductions (exact). Phase 2 of each lex solve (the
secondary objective, after the primary is certified optimal) stops at a
relative gap of LEX_PHASE2_GAP; phase 1 and the weighted sums are exact.
lex_f2 starts from a heuristic schedule (Gurobi MIP start): the memetic GA
with the dispatch study's best settings (GA-quality, results/generated_bench/
dispatch_study/final/report.md) plus the urgent-first priority, at the raw
weights w1 = 1, w2 = 1e6 of the heuristic lex-min (f2, f1) point
(moea.heuristic_weighted_sum_reference). One line per instance in exact.jsonl;
one line per finished solve in exact_progress.jsonl; Gurobi's log of each
solve in gurobi_logs/<instance>__<solve>.log.

Phase --heur (one run at a time, so timings are not shared with Gurobi or
each other): at each λ, with the exact reference points, the four arms
  dispatch / dispatch_ref / ga_mid / ga_mid_ref
recording f1, f2, ĝ, the gap to the Gurobi ĝ*, wall time and decode
counts, and whether the fast arm's schedule equals the reference arm's.
One line per (instance, λ) in heur.jsonl.

ĝ = λ·(f1 − f1_T)/(f1_0 − f1_T) + (1 − λ)·(f2 − f2_0)/(f2_T − f2_0), the
normalised objective solve_weighted_sum minimises; gap = 100·(ĝ − ĝ*)/ĝ*.

    uv run python scripts/bench_multinode.py --exact [--workers 1] [--threads 32] [--time-limit 3600]
    uv run python scripts/bench_multinode.py --heur [--threads 8] [--seed 42]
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
DATA = ROOT / "data" / "generated_multinode"
OUT = ROOT / "results" / "generated_bench" / "multinode"
LAMS = (0.25, 0.5, 0.75)

GA_MID = dict(flags=12352 | (1 << 22), adapt=215, shortlist=48, pop_size=16, n_gen=120)
REF_DECODE = 16384
# lex phase 2 tolerance: these solves only set the normalisation's anchors (f2_T, f1_0); the
# exact phase 2 of lex_f2 ran into the 1 h limit at a 0.015 % gap (A_fedhpc_n100_lE_iM_mn, 2026-12-12)
LEX_PHASE2_GAP = 1e-4
# GA-quality (dispatch study final: mean gap 5.15 %, the best arm) + DF_URGENT_ADD on multi-node instances
GA_QUALITY = dict(flags=12352 | (1 << 22), adapt=215, shortlist=48, pop_size=32, n_gen=120)


def lex_f2_hint(inst, threads, seed=42):
    """Heuristic lex-min (f2, f1) schedule: the memetic GA (GA_QUALITY) at w1 = 1, w2 = 1e6."""
    from fedhpc import moea
    moea._require_ext()
    asgn, f1, f2, _g, _st = moea._ext.weighted_memetic(
        n_jobs=len(inst.jobs), job_slots=moea._job_slots_ext(inst, require_unit=False),
        type_cap=moea._type_cap(inst, require_unit=False), init_occ=moea._init_occ(inst), H=inst.horizon,
        jobs=moea._dispatch_jobs(inst), w1=1.0, w2=1e6, f1_cap=1e18, pop_size=GA_QUALITY["pop_size"],
        n_gen=GA_QUALITY["n_gen"], seed=seed, n_threads=threads, ls_moves=8, restart_patience=6,
        shortlist=GA_QUALITY["shortlist"], xover_mode=2, flags=GA_QUALITY["flags"], mu=-1.0, ablate=0,
        adapt=GA_QUALITY["adapt"], nodes=moea._dispatch_nodes(inst))
    return moea._to_solutions(inst, [(asgn, f1, f2)])[0]


def ghat(lam, f1, f2, ref):
    f1_T, f2_T, f1_0, f2_0 = ref
    a = (f1 - f1_T) / (f1_0 - f1_T) if f1_0 > f1_T + 1e-9 else 0.0
    b = (f2 - f2_0) / (f2_T - f2_0) if f2_T > f2_0 + 1e-9 else 0.0
    return lam * a + (1 - lam) * b


def _names(args):
    return args.names or sorted(p.stem for p in DATA.glob("*_mn.json"))


def _load(name):
    from fedhpc.data import Instance
    return Instance.from_file(DATA / f"{name}.json")


def exact_one(name, threads, time_limit, tag="", lex_gap=None):
    from fedhpc.formulations import SpaceTimeFormulation
    from fedhpc.model import solve_f1, solve_f2, solve_weighted_sum

    inst = _load(name)
    fmt = SpaceTimeFormulation()
    logs = OUT / f"gurobi_logs{tag}"
    logs.mkdir(parents=True, exist_ok=True)
    base = dict(OutputFlag=1, LogToConsole=0, Threads=threads, TimeLimit=time_limit, MIPGap=0)

    def grb(solve):
        return dict(base, LogFile=str(logs / f"{name}__{solve}.log"))

    def progress(solve, sol, t):
        with (OUT / f"exact{tag}_progress.jsonl").open("a") as fh:
            fh.write(json.dumps(dict(name=name, solve=solve, status=sol.status, f1=sol.f1, f2=sol.f2,
                                     t=t, build_time=sol.build_time, solve_time=sol.solve_time)) + "\n")
    rec = dict(name=name, n_jobs=len(inst.jobs), nodes_mean=sum(j.nodes for j in inst.jobs) / len(inst.jobs),
               capacity={m.id: m.capacity for m in inst.instance_types if m.capacity is not None},
               threads=threads, time_limit=time_limit)
    lex_gap = LEX_PHASE2_GAP if lex_gap is None else lex_gap
    p2 = dict(MIPGap=lex_gap) if lex_gap > 0 else None
    rec["lex_phase2_gap"] = lex_gap
    t = time.perf_counter(); s1 = solve_f1(inst, formulation=fmt, phase2_params=p2, **grb("lex_f1"))
    rec["lex_f1"] = dict(status=s1.status, f1=s1.f1, f2=s1.f2, t=time.perf_counter() - t)
    progress("lex_f1", s1, rec["lex_f1"]["t"])
    t = time.perf_counter(); hint = lex_f2_hint(inst, threads)
    inst.check_schedule(hint.assignment)
    rec["lex_f2_hint"] = dict(solver="memetic GA_QUALITY w1=1 w2=1e6", f1=hint.f1, f2=hint.f2,
                              t=time.perf_counter() - t)
    progress("lex_f2_hint", hint, rec["lex_f2_hint"]["t"])
    t = time.perf_counter(); s2 = solve_f2(inst, formulation=fmt, hint=hint, phase2_params=p2, **grb("lex_f2"))
    rec["lex_f2"] = dict(status=s2.status, f1=s2.f1, f2=s2.f2, t=time.perf_counter() - t)
    progress("lex_f2", s2, rec["lex_f2"]["t"])
    for s in (s1, s2):
        inst.check_schedule(s.assignment)
    ref = (s1.f1, s1.f2, s2.f1, s2.f2)
    rec["ref"] = ref
    rec["lams"] = {}
    for lam in LAMS:
        t = time.perf_counter()
        sw = solve_weighted_sum(inst, lam, *ref[:3], formulation=fmt, f2_0=ref[3], **grb(f"ws_{lam}"))
        progress(f"ws_{lam}", sw, time.perf_counter() - t)
        inst.check_schedule(sw.assignment)
        rec["lams"][str(lam)] = dict(status=sw.status, f1=sw.f1, f2=sw.f2, g=ghat(lam, sw.f1, sw.f2, ref),
                                     objective=sw.objective, t=time.perf_counter() - t)
    return rec


def heur_one(name, lam, ref, g_star, threads, seed):
    from fedhpc import moea

    inst = _load(name)
    kw = dict(f1_T=ref[0], f2_T=ref[1], f1_0=ref[2], f2_0=ref[3], n_threads=threads, seed=seed, return_stats=True)
    arms = {
        "dispatch": lambda: moea.weighted_solve_dispatch(inst, lam, **kw),
        "dispatch_ref": lambda: moea.weighted_solve_dispatch(inst, lam, flags=64 | 4096 | 8192 | REF_DECODE, **kw),
        "ga_mid": lambda: moea.weighted_solve_memetic(inst, lam, **GA_MID, **kw),
        "ga_mid_ref": lambda: moea.weighted_solve_memetic(inst, lam, **{**GA_MID, "flags": GA_MID["flags"] | REF_DECODE},
                                                          **kw),
    }
    rec = dict(name=name, lam=lam, g_star=g_star, seed=seed, threads=threads)
    sols = {}
    for arm, run in arms.items():
        t = time.perf_counter()
        sol, st = run()
        wall = time.perf_counter() - t
        inst.check_schedule(sol.assignment)
        g = ghat(lam, sol.f1, sol.f2, ref)
        rec[arm] = dict(f1=sol.f1, f2=sol.f2, g=g, gap=100 * (g - g_star) / g_star if g_star > 1e-12 else None,
                        t=wall, decodes=st.get("decodes"), ls_moves=st.get("ls_moves"))
        sols[arm] = sol
    rec["dispatch_same"] = sols["dispatch"].assignment == sols["dispatch_ref"].assignment
    rec["ga_mid_same"] = sols["ga_mid"].assignment == sols["ga_mid_ref"].assignment
    return rec


def main():
    ap = argparse.ArgumentParser()
    ph = ap.add_mutually_exclusive_group(required=True)
    ph.add_argument("--exact", action="store_true")
    ph.add_argument("--heur", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--time-limit", type=float, default=3600.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--tag", default="", help="suffix of the output files, e.g. _s8")
    ap.add_argument("--lex-gap", type=float, default=None,
                    help="relative gap of lex phase 2 (default LEX_PHASE2_GAP; 0 = exact)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.exact:
        path = OUT / f"exact{args.tag}.jsonl"
        done = {json.loads(l)["name"] for l in path.open()} if path.exists() else set()
        todo = [n for n in _names(args) if n not in done]
        with ProcessPoolExecutor(args.workers) as ex:
            futs = {ex.submit(exact_one, n, args.threads, args.time_limit, args.tag, args.lex_gap): n for n in todo}
            for f in as_completed(futs):
                rec = f.result()
                with path.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(rec["name"], {k: (v["status"], round(v["t"])) for k, v in rec["lams"].items()},
                      "lex", rec["lex_f1"]["status"], rec["lex_f2"]["status"], flush=True)
        return

    exact = {(r := json.loads(l))["name"]: r for l in (OUT / f"exact{args.tag}.jsonl").open()}
    path = OUT / f"heur{args.tag}.jsonl"
    done = {(r := json.loads(l))["name"] + "|" + str(r["lam"]) for l in path.open()} if path.exists() else set()
    for name in _names(args):
        if name not in exact:
            continue
        e = exact[name]
        for lam in LAMS:
            if f"{name}|{lam}" in done:
                continue
            rec = heur_one(name, lam, e["ref"], e["lams"][str(lam)]["g"], args.threads, args.seed)
            rec["gurobi_status"] = e["lams"][str(lam)]["status"]
            with path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(name, lam, {a: (round(rec[a]["gap"], 2) if rec[a]["gap"] is not None else None, round(rec[a]["t"], 1))
                              for a in ("dispatch", "dispatch_ref", "ga_mid", "ga_mid_ref")},
                  "same", rec["dispatch_same"], rec["ga_mid_same"], flush=True)


if __name__ == "__main__":
    main()
