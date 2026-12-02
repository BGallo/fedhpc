"""Summarise pls_ablation.py rows: paired comparison of every config with a
reference config on the same (instance, seed), at the final snapshot.

usage: analyze_pls_ablation.py OUT_DIR [REF_CONFIG=base] [T=final]
Columns: mean IGD+ / HVR / eps+, mean paired ΔIGD+ (config - ref; < 0 is
better) with its relative change, IGD+ wins/losses vs ref (ties within 1e-4),
explored members (throughput) and converged runs.
"""
import collections
import json
import os
import sys

import numpy as np

out = sys.argv[1]
ref_cfg = sys.argv[2] if len(sys.argv) > 2 else "base"
t_sel = float(sys.argv[3]) if len(sys.argv) > 3 else None

rows = [json.loads(l) for l in open(os.path.join(out, "rows.jsonl"))]
# final snapshot (or the one closest to T) per run
runs = collections.defaultdict(list)
for r in rows:
    # non-default seed sources show up as their own config: "cfg@src"
    cfg = r["config"] if r.get("src", "nsga2") == "nsga2" else f'{r["config"]}@{r["src"]}'
    runs[(r["instance"], r["seed"], cfg)].append(r)
pick = {}
for k, rs in runs.items():
    if t_sel is None:
        pick[k] = max(rs, key=lambda r: r["t"])
    else:
        pick[k] = min(rs, key=lambda r: abs(r["t"] - t_sel))
stats = {k: next((r["stats"] for r in rs if "stats" in r), {}) for k, rs in runs.items()}

cfgs = sorted({k[2] for k in pick})
table = []
for c in cfgs:
    keys = [k for k in pick if k[2] == c and (k[0], k[1], ref_cfg) in pick]
    if not keys:
        continue
    d = np.array([pick[k]["igd_plus"] - pick[(k[0], k[1], ref_cfg)]["igd_plus"] for k in keys])
    base = np.array([pick[(k[0], k[1], ref_cfg)]["igd_plus"] for k in keys])
    rel = np.mean(d / np.maximum(base, 1e-9))
    table.append(dict(
        cfg=c, n=len(keys),
        igd=np.mean([pick[k]["igd_plus"] for k in keys]),
        hvr=np.mean([pick[k]["hvr"] for k in keys]),
        eps=np.mean([pick[k]["eps_plus"] for k in keys]),
        d=d.mean(), rel=rel,
        w=int((d < -1e-4).sum()), l=int((d > 1e-4).sum()),
        expl=np.mean([stats[k].get("explored", 0) for k in keys]),
        conv=sum(bool(stats[k].get("converged")) for k in keys),
        dom=np.mean([pick[k]["dominated"] / max(pick[k]["card"], 1) for k in keys]),
    ))
table.sort(key=lambda x: x["igd"])
print(f"reference: {ref_cfg}   snapshot: {'final' if t_sel is None else t_sel}")
print(f"{'config':22} {'n':>3} {'IGD+':>7} {'HVR':>7} {'eps+':>7} {'dom%':>5} "
      f"{'ΔIGD+':>8} {'rel':>7} {'W/L':>7} {'explored':>9} {'conv':>4}")
for x in table:
    print(f"{x['cfg']:22} {x['n']:3d} {x['igd']:7.4f} {x['hvr']:7.4f} {x['eps']:7.4f} "
          f"{100*x['dom']:5.1f} {x['d']:+8.4f} {100*x['rel']:+6.1f}% {x['w']:3d}/{x['l']:<3d} "
          f"{x['expl']:9.0f} {x['conv']:4d}")
