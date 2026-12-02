"""Label benchmark instances by problem class, for per-class benchmark reports.

    uv run python scripts/mip_classify.py [--jobs 2]        # writes results/mip_bench/classes.json

Two labels per instance:

- ``app``: the application family, from the instance name and MIPLIB's group
  (benchmarks/mip/miplib2017/benchmark_tags.json, scraped from
  miplib.zib.de/tag_benchmark.html): scheduling, routing, packing,
  network_design, lot_sizing, or "" when the name says nothing.
- ``struct``: the dominant row structure, measured on the MPS (rows
  classified as SCIP/MIPLIB do, plus flow conservation):
  set_partitioning (pure binary, >= 60% set partitioning/packing/covering
  rows), network_flow (>= 30% flow-conservation equalities: +-1 entries of
  both signs), knapsack (pure integer, >= 30% knapsack rows), mixed_binary
  (binaries and continuous columns, >= 20% variable-bound rows),
  general_integer (general integer columns), binary_other, mixed_other.

``cls`` is app when known, else struct: the label the reports group by.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "mip_bench" / "classes.json"
TAGS = ROOT / "benchmarks" / "mip" / "miplib2017" / "benchmark_tags.json"

APP_RULES = [   # (family, regex on "name group"), first match wins
    ("scheduling", r"^(TI|AF)_N|sched|timtab|triptim|timetabling|^comp\d|lectsched|physician|nurse|gfd-|"
                   r"rmine|^j\d+_|rcpsp|^30n20b8|traininstance|satellites|^ns1830653"),
    ("routing", r"drayage|^eil|cvrp|vrp|^dws|^cvs|^neos-3004026|^CVRP"),
    ("packing", r"bppc|binpack|^BPP|^CSP|cutting|^bnatt"),
    ("network_design", r"fixed-cost-network|network_design|supplynetwork|piperout|^dano|^h80x|"
                       r"^k16x|^p200x|^sp150x|^exp-1|^n3div|^n5-3|^n2seq|^nseq"),
    ("lot_sizing", r"lotsize|cmflsp|^gen-ip|^mik-|^pr_product|^sp_product|^rococo|^map\d"),
]


def classify(path: str) -> tuple[str, dict]:
    sys.path.insert(0, str(ROOT / "src"))
    from fedhpc.mip import read_mps
    P = read_mps(path)
    A = P.csc.tocsr()
    m, n = A.shape
    integer = np.asarray(P.integer, bool)
    lb, ub = np.asarray(P.lb, float), np.asarray(P.ub, float)
    binary = integer & (lb >= 0) & (ub <= 1)
    gen_int = integer & ~binary
    lo, hi = np.asarray(P.row_lo, float), np.asarray(P.row_hi, float)
    counts = dict(setpp=0, flow=0, knap=0, vbound=0, other=0)
    rowlen = np.diff(A.indptr)
    for i in range(m):
        s, e = A.indptr[i], A.indptr[i + 1]
        cols, vals = A.indices[s:e], A.data[s:e]
        if e - s == 0:
            continue
        allbin = binary[cols].all()
        unit = np.all(np.abs(np.abs(vals) - 1) < 1e-12)
        if allbin and np.all(vals == 1) and (hi[i] == 1 or lo[i] == 1):
            counts["setpp"] += 1
        elif unit and (vals > 0).any() and (vals < 0).any() and lo[i] == hi[i] and e - s >= 2:
            counts["flow"] += 1
        elif e - s == 2 and (binary[cols].sum() == 1) and (~integer[cols]).sum() == 1:
            counts["vbound"] += 1
        elif integer[cols].all() and (np.all(vals > 0) or np.all(vals < 0)):
            counts["knap"] += 1
        else:
            counts["other"] += 1
    frac = {k: v / max(m, 1) for k, v in counts.items()}
    nb, ng, nc = int(binary.sum()), int(gen_int.sum()), int((~integer).sum())
    if frac["flow"] >= 0.3:
        struct = "network_flow"
    elif nc == 0 and ng == 0 and frac["setpp"] >= 0.6:
        struct = "set_partitioning"
    elif nc == 0 and frac["knap"] + frac["setpp"] >= 0.3 and frac["knap"] > 0.1:
        struct = "knapsack"
    elif ng > 0.1 * n:
        struct = "general_integer"
    elif nc > 0 and nb > 0 and frac["vbound"] >= 0.2:
        struct = "mixed_binary"
    elif nc == 0:
        struct = "binary_other"
    else:
        struct = "mixed_other"
    feat = dict(m=m, n=n, nnz=int(A.nnz), binaries=nb, gen_int=ng, continuous=nc,
                max_row_len=int(rowlen.max()) if m else 0, **{f"rows_{k}": round(v, 3) for k, v in frac.items()})
    return Path(path).name.split(".")[0], dict(struct=struct, features=feat)


def app_family(name: str, group: str) -> str:
    key = f"{name} {group}"
    for fam, rx in APP_RULES:
        if re.search(rx, name) or (group and re.search(rx, group)):
            return fam
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("paths", nargs="*", help="MPS files (default: MIPLIB benchmark + results/mip_bench/mps)")
    a = ap.parse_args()
    paths = a.paths or sorted(map(str, (ROOT / "benchmarks/mip/miplib2017/benchmark-v2").glob("*.mps.gz"))) + \
        sorted(map(str, (ROOT / "results/mip_bench/mps").glob("*.mps.gz")))
    tags = json.loads(TAGS.read_text()) if TAGS.exists() else {}
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [p for p in paths if Path(p).name.split(".")[0] not in old]
    with ProcessPoolExecutor(a.jobs) as ex:
        for name, rec in ex.map(classify, todo):
            t = tags.get(name, {})
            rec["group"] = t.get("group", "")
            rec["tags"] = t.get("tags", [])
            rec["app"] = app_family(name, rec["group"] if rec["group"] != "–" else "")
            rec["cls"] = rec["app"] or rec["struct"]
            old[name] = rec
            print(f"{name:40s} {rec['cls']:18s} {rec['struct']}", flush=True)
    OUT.write_text(json.dumps(old, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
