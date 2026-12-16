"""Compare two FedMIP profile runs of scripts/mip_bench.py (JSONL), paired by instance.

    .venv/bin/python scripts/mip_profile_compare.py results/mip_bench/OLD.jsonl results/mip_bench/NEW.jsonl

Reports, per set group (miplib_all, kramer) and overall:
- status counts, solved in each / only one, shifted geometric mean time (shift 1 s, unsolved at the limit);
- final gap (no incumbent counts as 1), incumbents found, primal gap against the reference optimum;
- time to first incumbent (shifted geomean ratio over models where both found one);
- node counts and deterministic work: the geomean ratio on models that hit the limit in both runs
  (throughput), and on models solved in both (search size);
- seconds per work unit on shared timeouts (speed of the same kind of work);
- summed native timers (MIP phases and fedlp t_*), totals and per-work on shared timeouts;
- per-instance outliers: status flips, large gap and node changes, failed feasibility checks.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mip_profile_summary import references  # noqa: E402


def load(path):
    return {r["instance"]: r for r in map(json.loads, Path(path).read_text().splitlines()) if r["solver"] == "fedmip"}


def gap(r):
    o, b = r.get("objective"), r.get("bound")
    if o is None or b is None or not (math.isfinite(o) and math.isfinite(b)):
        return 1.0
    return min(1.0, abs(o - b) / max(abs(o), 1e-9))


def primal_gap(r, ref):
    o = r.get("objective")
    if ref is None:
        return None
    if o is None:
        return 1.0
    if abs(o - ref) < 1e-9:
        return 0.0
    return min(1.0, abs(o - ref) / max(abs(o), abs(ref)))


def sgm(xs, shift=1.0):
    xs = list(xs)
    return math.exp(sum(math.log(x + shift) for x in xs) / len(xs)) - shift if xs else float("nan")


def gratio(pairs, shift=0.0):
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None and a + shift > 0 and b + shift > 0]
    if not pairs:
        return float("nan"), 0
    return math.exp(statistics.fmean(math.log((b + shift) / (a + shift)) for a, b in pairs)), len(pairs)


def solved_time(r):
    tl = r.get("time_limit", 60)
    return min(r["seconds"], tl) if r["status"] == "optimal" else tl


def timers(r):
    e = r.get("extra", {})
    out = {"mip." + k: v for k, v in e.get("time", {}).items()}
    out.update({"lp." + k: v for k, v in e.get("fedlp", {}).items() if k.startswith(("t_", "dftran_"))})
    out["lp_seconds"] = e.get("lp_seconds") or 0.0
    return out


def pct(x):
    return f"{(x - 1) * 100:+.1f}%" if math.isfinite(x) else "n/a"


def block(name, old, new, refs):
    keys = sorted(old.keys() & new.keys())
    if not keys:
        return
    A, B = [old[k] for k in keys], [new[k] for k in keys]
    print(f"\n=== {name}: {len(keys)} paired models ===")
    for label, rs in (("old", A), ("new", B)):
        sc = Counter(r["status"] for r in rs)
        inc = sum(r.get("objective") is not None for r in rs)
        pg = [p for r in rs if (p := primal_gap(r, refs.get(r["instance"]))) is not None]
        fi = [r["first_incumbent_seconds"] for r in rs if r.get("first_incumbent_seconds") is not None]
        print(f"{label}: {dict(sc)}  SGM time {sgm(map(solved_time, rs)):6.2f}s  mean gap {statistics.fmean(map(gap, rs)):.4f}  "
              f"with incumbent {inc}  mean primal gap vs ref {statistics.fmean(pg):.4f} (n={len(pg)})  "
              f"first-incumbent SGM {sgm(fi):.3f}s (n={len(fi)})  nodes total {sum(r.get('nodes') or 0 for r in rs):,}")
    so = {k for k in keys if old[k]["status"] == "optimal"}
    sn = {k for k in keys if new[k]["status"] == "optimal"}
    print(f"solved only old: {sorted(so - sn)}")
    print(f"solved only new: {sorted(sn - so)}")
    both = sorted(so & sn)
    tl = [k for k in keys if old[k]["status"] == "time_limit" and new[k]["status"] == "time_limit"]
    r, n = gratio([(solved_time(old[k]), solved_time(new[k])) for k in both], shift=1.0)
    print(f"time ratio new/old, solved in both (shift 1 s): {r:.3f} ({pct(r)}, n={n})")
    r, n = gratio([(old[k].get("nodes"), new[k].get("nodes")) for k in both], shift=1.0)
    print(f"nodes ratio, solved in both (shift 1): {r:.3f} ({pct(r)}, n={n})")
    r, n = gratio([(old[k].get("nodes"), new[k].get("nodes")) for k in tl], shift=1.0)
    print(f"nodes ratio, timeouts in both (throughput, shift 1): {r:.3f} ({pct(r)}, n={n})")
    w = lambda r: r.get("extra", {}).get("work")  # noqa: E731
    r, n = gratio([(w(old[k]), w(new[k])) for k in tl])
    print(f"work ratio, timeouts in both: {r:.3f} ({pct(r)}, n={n})")
    spw = lambda r: r.get("solve_seconds", r["seconds"]) / w(r) if w(r) else None  # noqa: E731
    r, n = gratio([(spw(old[k]), spw(new[k])) for k in tl])
    print(f"seconds per work unit, timeouts in both: {r:.3f} ({pct(r)}, n={n})")
    same = [k for k in both if w(old[k]) == w(new[k]) and old[k].get("nodes") == new[k].get("nodes")]
    r, n = gratio([(old[k]["solve_seconds"], new[k]["solve_seconds"]) for k in same])
    print(f"identical-path solves (same work+nodes): {len(same)}/{len(both)}, time ratio {r:.3f} ({pct(r)})")
    fio = [k for k in keys if old[k].get("first_incumbent_seconds") is not None and new[k].get("first_incumbent_seconds") is not None]
    r, n = gratio([(old[k]["first_incumbent_seconds"], new[k]["first_incumbent_seconds"]) for k in fio], shift=1.0)
    print(f"first-incumbent time ratio (shift 1 s): {r:.3f} ({pct(r)}, n={n}); "
          f"found only old {sorted(k for k in keys if old[k].get('objective') is not None and new[k].get('objective') is None)}, "
          f"only new {sorted(k for k in keys if old[k].get('objective') is None and new[k].get('objective') is not None)}")
    src = Counter((old[k].get("first_incumbent_source"), new[k].get("first_incumbent_source")) for k in fio
                  if old[k].get("first_incumbent_source") != new[k].get("first_incumbent_source"))
    if src:
        print(f"first-incumbent source changes: {dict(src.most_common(6))}")
    gb = [(k, gap(old[k]), gap(new[k])) for k in tl]
    print(f"timeouts in both: gap better {sum(b < a - 1e-6 for _, a, b in gb)}, worse {sum(b > a + 1e-6 for _, a, b in gb)}, "
          f"mean {statistics.fmean(a for _, a, _ in gb):.4f} -> {statistics.fmean(b for *_, b in gb):.4f}")
    rb = [(old[k]["extra"].get("root_bound"), new[k]["extra"].get("root_bound")) for k in keys]
    print(f"root bound changed on {sum(a != b for a, b in rb if a is not None and b is not None)} models")
    # timers: totals and per-work-unit on shared timeouts
    TA, TB = Counter(), Counter()
    for k in keys:
        TA.update(timers(old[k]))
        TB.update(timers(new[k]))
    print("summed timers (all paired models), top 18 by old:  old s -> new s")
    for t, v in TA.most_common(18):
        print(f"  {t:44s} {v:9.1f} -> {TB[t]:9.1f}  {pct(TB[t] / v) if v else ''}")
    print("timer seconds per work unit on shared timeouts (geomean ratio new/old), selected:")
    for t in ("lp_seconds", "mip.node_lp", "mip.branching", "mip.root_cuts", "lp.t_dftran", "lp.t_dftran_steepest_edge",
              "lp.dftran_node_lp_steepest_edge", "lp.dftran_strong_branching_steepest_edge", "lp.t_dprice", "lp.t_dfactor",
              "lp.t_dbtran", "lp.t_dupdate"):
        r, n = gratio([(timers(old[k]).get(t, 0) / w(old[k]), timers(new[k]).get(t, 0) / w(new[k]))
                       for k in tl if w(old[k]) and w(new[k]) and timers(old[k]).get(t, 0) > 1e-3 and timers(new[k]).get(t, 0) > 1e-3])
        print(f"  {t:44s} {r:.3f} ({pct(r)}, n={n})")


def main(a, b):
    refs = references()
    old, new = load(a), load(b)
    print(f"old {a}: {len(old)} runs   new {b}: {len(new)} runs")
    for name, pre in (("miplib_all", "miplib"), ("kramer", "kramer"), ("all", "")):
        block(name, {k: v for k, v in old.items() if v["set"].startswith(pre)},
              {k: v for k, v in new.items() if v["set"].startswith(pre)}, refs)
    print("\n=== per-instance notes ===")
    for k in sorted(old.keys() & new.keys()):
        o, n = old[k], new[k]
        notes = []
        if o["status"] != n["status"]:
            notes.append(f"status {o['status']} -> {n['status']} ({o['seconds']:.1f}s -> {n['seconds']:.1f}s)")
        if abs(gap(o) - gap(n)) > 0.01:
            notes.append(f"gap {gap(o):.4f} -> {gap(n):.4f}")
        if (n.get("check") or {}).get("feasible") is False:
            notes.append("NEW INFEASIBLE incumbent")
        ref = refs.get(k)
        if n["status"] == "optimal" and ref is not None and (pg := primal_gap(n, ref)) and pg > 1e-4:
            notes.append(f"optimal but off reference by {pg:.2e}")
        if notes:
            print(f"{k:34s} " + "; ".join(notes))


if __name__ == "__main__":
    main(*sys.argv[1:3])
