"""Ablation / time-scaling harness for pareto_local_search on the generated
instances with cached exact sampled fronts.

Seeds (the EA front PLS starts from) are computed once per (instance, source,
seed) and cached as genomes, so every configuration measures PLS alone.  Each
run records archive snapshots at SNAPS seconds; every snapshot is scored with
compare_fronts against the exact sampled front (same normalisation as
compare_moea_vs_sampled_front.py).

usage: pls_ablation.py OUT_DIR CONFIG[,CONFIG...] INSTANCE.json [...]
env:   SNAPS ("1,2.5,5,10"), SEEDS ("42"), SRC (nsga2 | sgs | heur), THREADS (0)
       FRONTS (results/generated_bench/moea_vs_sampled/fronts)
Rows go to OUT_DIR/rows.jsonl; (instance, config, seed, src) already present
are skipped.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from fedhpc.data import Instance
from fedhpc.metrics import compare_fronts
from fedhpc.moea import (genomes_from_solutions, nsga2_frontier, nsga3_sgs_frontier,
                         pareto_local_search)

SNAPS = [float(x) for x in os.environ.get("SNAPS", "1,2.5,5,10").split(",")]
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42").split(",")]
SRC = os.environ.get("SRC", "nsga2")
THREADS = int(os.environ.get("THREADS", 0))
FRONTS = os.environ.get("FRONTS", "results/generated_bench/moea_vs_sampled/fronts")

BASE = dict(partners=4, moves=7, compress=1, select=0, batch=8, max_archive=0)
CONFIGS = {
    "base": {},
    # neighbourhoods
    "reloc": dict(moves=1),
    "reloc+swap": dict(moves=3),
    "reloc+eject": dict(moves=5),
    "k2": dict(partners=2),
    "k8": dict(partners=8),
    # clean-up of each accepted neighbour
    "nocompress": dict(compress=0),
    "compress_fpb": dict(compress=2),
    "compress_srpt": dict(compress=3),
    "compress_local": dict(compress=4),
    "compress_srpt_fbi": dict(compress=5),
    # re-decode from scratch (seeds + final archive [+ periodic])
    "redecode1": dict(redecode=1),
    "redecode2": dict(redecode=2),
    "redecode1_every200": dict(redecode=1, redecode_every=200),
    "redecode2_every200": dict(redecode=2, redecode_every=200),
    # exploration order
    "sel_gap": dict(select=1),
    "sel_new": dict(select=2),
    # archive
    "cap500": dict(max_archive=500),
    # parallel round size / pruning (speed)
    "batch32": dict(batch=32),
    "batch64": dict(batch=64),
    "bound": dict(bound_prune=True),
}
_extra = os.environ.get("EXTRA_CONFIGS")
if _extra:
    CONFIGS.update(json.loads(_extra))


def seeds_for(out, inst, name, seed):
    if SRC == "heur":
        return [], 0.0
    p = os.path.join(out, "seeds", f"{name}_{SRC}_{seed}.json")
    if os.path.exists(p):
        d = json.load(open(p))
        return d["genomes"], d["t"]
    t = time.time()
    if SRC == "nsga2":
        front = nsga2_frontier(inst, pop_size=200, n_gen=300, seed=seed)
    else:
        front = nsga3_sgs_frontier(inst, pop_size=200, n_divisions=199, n_gen=300, seed=seed)
    dt = time.time() - t
    g = genomes_from_solutions(inst, front)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(dict(genomes=g, t=dt), open(p, "w"))
    return g, dt


def metrics(pts, ref):
    ideal, nadir = ref.min(0), ref.max(0)
    m = compare_fronts(np.asarray(pts, float), ref, ideal=ideal, nadir=nadir)
    return {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in m.items()}


def main():
    out, cfgs, paths = sys.argv[1], sys.argv[2].split(","), sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    rp = os.path.join(out, "rows.jsonl")
    done = set()
    if os.path.exists(rp):
        for l in open(rp):
            r = json.loads(l)
            done.add((r["instance"], r["config"], r["seed"], r["src"]))
    for path in paths:
        name = os.path.basename(path).removesuffix(".json")
        ref = np.array(json.load(open(os.path.join(FRONTS, name + ".json")))["points"], float)
        if len(ref) < 2:
            continue
        inst = Instance.from_file(path)
        for seed in SEEDS:
            genomes, t_seed = seeds_for(out, inst, name, seed)
            for cfg in cfgs:
                if (name, cfg, seed, SRC) in done:
                    continue
                kw = {**BASE, **CONFIGS[cfg]}
                _, st = pareto_local_search(
                    inst, genomes, heuristic_seeds=True, time_limit=max(SNAPS), seed=seed,
                    n_threads=THREADS, snapshots=SNAPS, return_stats=True, **kw)
                snaps = st.pop("snapshots")
                rows = []
                for t_s, pts in snaps:
                    rows.append(dict(instance=name, config=cfg, seed=seed, src=SRC,
                                     t=t_s, t_seed=t_seed, n_ref=len(ref), **metrics(pts, ref)))
                rows[-1]["stats"] = st
                last = rows[-1]
                print(f"{name:22} {cfg:14} s{seed} IGD+={last['igd_plus']:.4f} "
                      f"hvr={last['hvr']:.4f} eps+={last['eps_plus']:.4f} card={last['card']} "
                      f"expl={st['explored']} conv={st['converged']}", flush=True)
                with open(rp, "a") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
