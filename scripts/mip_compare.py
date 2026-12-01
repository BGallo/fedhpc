"""Compare solvers in a mip_bench results file.

    uv run python scripts/mip_compare.py results/mip_bench/miplib240_v25.jsonl [base_solver]

Per solver: solved / feasible / shifted geomean time. For each fedmip variant
against base_solver (default: the newest fedmip_vNN present): solved only by
either, better objective each way, faster on both-solved.
"""
import collections
import json
import math
import sys


def load(path):
    R = collections.defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        R[r["solver"]][r["instance"]] = r
    return R


def geomean(ts, shift=1.0):
    return math.exp(sum(math.log(t + shift) for t in ts) / len(ts)) - shift if ts else float("nan")


def better(a, b):
    """1 if a's objective is better (min), -1 if worse, 0 if equal/unknown."""
    oa, ob = a.get("objective"), b.get("objective")
    if oa is None and ob is None:
        return 0
    if ob is None:
        return 1
    if oa is None:
        return -1
    tol = 1e-6 * max(1.0, abs(ob))
    return 1 if oa < ob - tol else (-1 if oa > ob + tol else 0)


def main():
    R = load(sys.argv[1])
    print("| solver | runs | solved | feasible | shifted geomean s |")
    print("|---|---|---|---|---|")
    for k in sorted(R):
        rs = list(R[k].values())
        solved = sum(r["status"] == "optimal" for r in rs)
        feas = sum(r.get("objective") is not None for r in rs)
        t = [min(r.get("seconds") or r.get("time_limit") or 60, r.get("time_limit") or 60) for r in rs]
        print(f"| {k} | {len(rs)} | {solved} | {feas} | {geomean(t):.1f} |")
    olds = sorted((k for k in R if k.startswith("fedmip_v")), key=lambda s: int(s.split("_v")[1]))
    base = sys.argv[2] if len(sys.argv) > 2 else (olds[-1] if olds else None)
    if not base:
        return
    print(f"\nagainst {base}:")
    for k in sorted(R):
        if k == base or not k.startswith("fedmip") or k in olds:
            continue
        common = set(R[k]) & set(R[base])
        sa = {i for i in common if R[k][i]["status"] == "optimal"}
        sb = {i for i in common if R[base][i]["status"] == "optimal"}
        cmp = [better(R[k][i], R[base][i]) for i in common]
        both = sa & sb
        fa = sum(R[k][i]["seconds"] < R[base][i]["seconds"] * 0.9 for i in both)
        fb = sum(R[base][i]["seconds"] < R[k][i]["seconds"] * 0.9 for i in both)
        print(f"  {k}: {len(common)} common; solved {len(sa)} vs {len(sb)}"
              f" (only new {sorted(sa - sb)}, only base {sorted(sb - sa)});"
              f" better objective {cmp.count(1)} vs {cmp.count(-1)}; faster (10%) {fa} vs {fb} of {len(both)}")


if __name__ == "__main__":
    main()
