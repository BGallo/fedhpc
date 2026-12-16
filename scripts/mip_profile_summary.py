"""Export a serial FedMIP timer run as model summaries and a search timeline.

Run with the JSONL file from scripts/mip_bench.py. Timer columns overlap,
especially individual separators inside root_cuts and LP timers inside MIP phases.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results/mip_bench"


def references():
    refs = {}
    path = ROOT / "benchmarks/mip/miplib2017/miplib2017-v37.solu"
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == "=opt=":
            refs[fields[1]] = float(fields[2])
    for label in ("k20_v1", "fairkr_v1", "k50_mip_v1", "k100_v1"):
        for r in map(json.loads, (BENCH / f"{label}.jsonl").read_text().splitlines()):
            if r["set"].startswith("kramer") and r["solver"] == "gurobi" and r["status"] == "optimal":
                refs.setdefault(r["instance"], r["objective"])
    return refs


def timeline(r):
    """Merge events in native solver time. A restart can retain a parent
    incumbent as a cutoff without a local feasible vector in its tree."""
    events = sorted(r.get("incumbents", []) + r.get("tree_samples", []), key=lambda e: e["seconds"])
    incumbent = None
    for event in events:
        if "source" in event:
            incumbent = event["objective"]
            yield dict(event, kind="incumbent")
        else:
            sample = dict(event, kind="tree")
            if sample["objective"] is None and incumbent is not None:
                sample.update(objective=incumbent, source="parent")
                if sample["bound"] is not None:
                    sample["gap"] = abs(incumbent - sample["bound"]) / max(abs(incumbent), 1e-10)
            yield sample


def summary(r, ref):
    row = {k: r.get(k) for k in (
        "set", "instance", "status", "cpu", "seconds", "solve_seconds", "objective", "bound", "gap", "nodes",
        "first_incumbent_seconds", "first_incumbent_source", "first_incumbent_nodes", "first_incumbent_objective",
        "rows", "cols", "integer_cols", "nnz",
    )}
    if row["objective"] is not None and row["bound"] is not None:
        row["absolute_gap"] = abs(row["objective"] - row["bound"])
        row["scaled_gap"] = row["absolute_gap"] / max(1, abs(row["objective"]))
    st = r.get("extra", {})
    history = r.get("incumbents", [])
    samples = [e for e in timeline(r) if e["kind"] == "tree"]
    row.update(incumbents=len(history), last_incumbent_seconds=history[-1]["seconds"] if history else None,
               tree_entry_seconds=samples[0]["seconds"] if samples else None,
               tree_entry_gap=samples[0]["gap"] if samples else None,
               peak_sampled_open=max((s["open"] for s in samples), default=None), reference=ref)
    times = st.get("time", {})
    row["largest_phase"] = max(times, key=times.get, default=None)
    # The feasibility check's "bound" is a variable-bound violation.
    # Keep the global search bound in its own column even for feasible runs.
    for field, value in (r.get("check") or {}).items():
        row["bound_violation" if field == "bound" else field] = value
    for k in ("objective", "bound", "root_bound_no_cuts", "root_bound"):
        v = r.get(k, st.get(k))
        if ref is not None and v is not None and math.isfinite(v):
            row[k + "_rel_error"] = abs(v - ref) / max(1, abs(ref))
    row.update({k: v for k, v in st.items() if isinstance(v, (int, float, str)) and k not in row})
    for group, prefix in (("time", "seconds_"), ("pivots", "pivots_"), ("fedlp", "lp_")):
        row.update({prefix + k: v for k, v in st.get(group, {}).items()})
    return row


def report(rows):
    print(len(rows), Counter(r["status"] for r in rows))
    if not rows:
        return
    print("No incumbent", sum(r["objective"] is None for r in rows))
    first = [r["first_incumbent_seconds"] for r in rows if r["first_incumbent_seconds"] is not None]
    print("First incumbent median", statistics.median(first) if first else None)
    print("First sources", Counter(r["first_incumbent_source"] for r in rows))
    for prefix in ("seconds_", "lp_t_"):
        times = Counter()
        for r in rows:
            times.update({k: v for k, v in r.items() if k.startswith(prefix)})
        print("Inclusive seconds", [(k, round(v, 1)) for k, v in times.most_common(10)])


def main(path):
    refs = references()
    runs = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [summary(r, refs.get(r["instance"])) for r in runs]
    if not rows:
        return
    keys = list(rows[0]) + sorted(set().union(*(r.keys() for r in rows)) - rows[0].keys())
    with path.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with path.with_name(path.stem + "_timeline.csv").open("w", newline="") as f:
        fields = "set instance seconds kind nodes open objective bound gap source".split()
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        for r in runs:
            for event in timeline(r):
                writer.writerow(dict(event, instance=r["instance"], set=r["set"]))
    for group in ("miplib_all", "kramer"):
        subset = [r for r in rows if r["set"].startswith(group)]
        print(group)
        report(subset)
        report([r for r in subset if r["status"] == "time_limit"])
    for r in rows:
        if r.get("feasible") is False or (r["status"] == "optimal" and r.get("objective_rel_error", 0) > 1e-4):
            print("Check", r["instance"], r["objective"], r["reference"])
        if (r["objective"] is None) != (r["first_incumbent_seconds"] is None):
            print("Check incumbent history", r["instance"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
