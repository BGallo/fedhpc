"""Root bound after cuts: fedmip vs HiGHS on given MIPLIB instances.

    uv run python scripts/root_bound_compare.py --results results/mip_bench/miplib240_v32.jsonl --out file.jsonl

Instances: HiGHS optimal, fedmip not (from the results file). Each solver
runs with a node limit of 1 (HiGHS: mip_max_nodes=1; fedmip: node_limit=1,
restarts off) for at most 30 s. The gap closed is measured against the
known optimum (HiGHS's objective in the results).
"""
import argparse
import json
import time

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tl", type=float, default=30.0)
args = ap.parse_args()

R = {}
for l in open(args.results):
    r = json.loads(l)
    R.setdefault(r["solver"], {})[r["instance"]] = r
todo = sorted(i for i, h in R["highs"].items()
              if h["status"] == "optimal" and R["fedmip"].get(i, {}).get("status") != "optimal")

import highspy
from fedhpc.mip import read_mps, solve

out = open(args.out, "w")
for name in todo:
    path = f"benchmarks/mip/miplib2017/benchmark-v2/{name}.mps.gz"
    opt = R["highs"][name]["objective"]
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 1)
    h.setOptionValue("mip_max_nodes", 1); h.setOptionValue("time_limit", args.tl)
    h.readModel(path); t = time.perf_counter(); h.run(); th = time.perf_counter() - t
    hb = h.getInfo().mip_dual_bound
    P = read_mps(path)
    t = time.perf_counter()
    r = solve(P, time_limit=args.tl, node_limit=1, restart=False, verbose=False, lp_options={"threads": 1})
    tf = time.perf_counter() - t
    rb = None
    for g, d in r.stats.items():
        if isinstance(d, dict) and "root_bound" in d: rb = d["root_bound"]
        if g == "root_bound": rb = d
    lp = None
    for g, d in r.stats.items():
        if isinstance(d, dict) and "root_bound_no_cuts" in d: lp = d["root_bound_no_cuts"]
    rec = dict(instance=name, opt=opt, highs_root=hb, highs_s=th, fed_root=rb, fed_lp=lp, fed_s=tf)
    print(json.dumps(rec), flush=True)
    out.write(json.dumps(rec) + "\n"); out.flush()
