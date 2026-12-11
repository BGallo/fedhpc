"""Summarise compare_pls_vs_sampled_front.py output.

usage: analyze_pls_vs_sampled.py OUT_DIR
Means over non-trivial fronts (more than one exact point), plus head-to-head
counts of <EA>+PLS against the equal-time <EA>-long control.
"""
import collections
import json
import os
import sys

import numpy as np

rows = [json.loads(l) for l in open(os.path.join(sys.argv[1], "results.jsonl"))]
rows = [r for r in rows if r["n_ref"] > 1]
by = collections.defaultdict(list)
for r in rows:
    by[r["algo"]].append(r)

print(f"{len(rows) and len({r['instance'] for r in rows})} non-trivial instances")
print(f"{'algo':20} {'n':>3} {'t(s)':>6} {'IGD+':>7} {'eps+':>7} {'HVR':>7} {'dom%':>6} {'exact':>5}")
for algo in sorted(by, key=lambda a: np.mean([r["igd_plus"] for r in by[a]])):
    rs = by[algo]
    print(f"{algo:20} {len(rs):3d} {np.mean([r['t'] for r in rs]):6.1f} "
          f"{np.mean([r['igd_plus'] for r in rs]):7.4f} {np.mean([r['eps_plus'] for r in rs]):7.4f} "
          f"{np.mean([r['hvr'] for r in rs]):7.4f} "
          f"{100*np.mean([r['dominated']/max(r['card'],1) for r in rs]):6.1f} "
          f"{sum(r['exact'] for r in rs):5d}")

key = {(r["instance"], r["seed"], r["algo"]): r for r in rows}
for ea, ctl in [(e, c) for e in sorted({a.removesuffix("+PLS") for a in by if a.endswith("+PLS")}) for c in ("-long", "-eqtime")]:
    for metric, better in (("igd_plus", min), ("hvr", max), ("eps_plus", min)):
        w = l = t = 0
        for (inst, seed, algo), r in key.items():
            if algo != ea + "+PLS" or (inst, seed, ea + ctl) not in key:
                continue
            a, b = r[metric], key[inst, seed, ea + ctl][metric]
            if abs(a - b) < 1e-9:
                t += 1
            elif better(a, b) == a:
                w += 1
            else:
                l += 1
        print(f"{ea}+PLS vs {ea}{ctl} on {metric}: {w} wins / {l} losses / {t} ties")
