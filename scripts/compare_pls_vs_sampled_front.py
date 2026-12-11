"""Pareto Local Search vs the exact sampled fronts of the generated instances.

Reuses the fronts cached by compare_moea_vs_sampled_front.py
(results/generated_bench/moea_vs_sampled/fronts) and scores, per instance and
seed, with the same normalisation and metrics:

  PLS             pareto_local_search from the heuristic seeds only
  <EA>            the EA alone (re-run, to have its front as seeds)
  <EA>+PLS        pareto_local_search seeded with that EA front
  <EA>-long       the EA with n_gen scaled up to the <EA>+PLS wall time
                  (equal-time control: is it PLS, or just more time?)

EA = NSGA-III-SGS (the best EA there) by default.

usage: compare_pls_vs_sampled_front.py OUT_DIR INSTANCE.json [...]
env:   TL (PLS seconds, 10), SEEDS (42), POP (200), NGEN (300),
       FRONTS (results/generated_bench/moea_vs_sampled/fronts)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from fedhpc.data import Instance
from fedhpc.metrics import compare_fronts
from fedhpc.moea import nsga2_frontier, nsga3_sgs_frontier, pareto_local_search

TL = float(os.environ.get("TL", 10))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42").split(",")]
POP, NGEN = int(os.environ.get("POP", 200)), int(os.environ.get("NGEN", 300))
FRONTS = os.environ.get("FRONTS", "results/generated_bench/moea_vs_sampled/fronts")
EAS = {
    "NSGA-III-SGS": lambda i, s, g=NGEN: nsga3_sgs_frontier(i, pop_size=POP, n_divisions=POP - 1,
                                                           n_gen=g, seed=s),
    "NSGA-II": lambda i, s, g=NGEN: nsga2_frontier(i, pop_size=POP, n_gen=g, seed=s),
}


def score(name, algo, seed, front, dt, ref, extra=None):
    ideal, nadir = ref.min(0), ref.max(0)
    span = np.where(nadir - ideal > 1e-9, nadir - ideal, 1.0)
    ea = np.array([(s.f1, s.f2) for s in front], float)
    m = compare_fronts(ea, ref, ideal=ideal, nadir=nadir)
    row = dict(instance=name, algo=algo, seed=seed, t=dt, n_ref=len(ref),
               **{k: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                  for k, v in m.items()},
               f1_miss_abs=float(ea[:, 0].min() - ideal[0]),
               f2_miss_abs=float(ea[:, 1].min() - ideal[1]),
               **(extra or {}))
    print(f"  {algo:18} s{seed:<4} card={m['card']:5d} exact={m['exact']:3d} "
          f"dom={100*m['dominated']/max(m['card'],1):5.1f}% dominates={m['dominates']} "
          f"IGD+={m['igd_plus']:.4f} eps+={m['eps_plus']:.4f} hvr={m['hvr']:.4f} ({dt:.1f}s)",
          flush=True)
    return row


def run(out_dir, path):
    name = os.path.basename(path).removesuffix(".json")
    fp = os.path.join(FRONTS, name + ".json")
    if not os.path.exists(fp):
        print(f"skip {name}: no cached front")
        return
    ref = np.array(json.load(open(fp))["points"], float)
    inst = Instance.from_file(path)
    print(f"\n=== {name}: {len(inst.jobs)} jobs, {len(ref)} exact points", flush=True)
    rows = []
    for seed in SEEDS:
        t = time.time()
        fr, st = pareto_local_search(inst, time_limit=TL, seed=seed, return_stats=True)
        rows.append(score(name, "PLS", seed, fr, time.time() - t, ref, dict(pls=st)))
        for ea_name, fn in EAS.items():
            t = time.time()
            ea = fn(inst, seed)
            t_ea = time.time() - t
            rows.append(score(name, ea_name, seed, ea, t_ea, ref))
            t = time.time()
            fr, st = pareto_local_search(inst, ea, time_limit=TL, seed=seed, return_stats=True)
            t_hyb = t_ea + time.time() - t
            rows.append(score(name, ea_name + "+PLS", seed, fr, t_hyb, ref, dict(pls=st)))
            n_long = max(NGEN, int(NGEN * t_hyb / max(t_ea, 1e-3)))
            t = time.time()
            fr = fn(inst, seed, n_long)
            rows.append(score(name, ea_name + "-long", seed, fr, time.time() - t, ref,
                              dict(n_gen=n_long)))
    with open(os.path.join(out_dir, "results.jsonl"), "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    out_dir, paths = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    rp = os.path.join(out_dir, "results.jsonl")
    done = {json.loads(l)["instance"] for l in open(rp)} if os.path.exists(rp) else set()
    for p in paths:
        if os.path.basename(p).removesuffix(".json") not in done:
            run(out_dir, p)


if __name__ == "__main__":
    main()
