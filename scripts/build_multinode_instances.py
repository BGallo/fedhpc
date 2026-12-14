"""Multi-node variants of generated instances (fedhpc.instance_gen classes A/B).

Each job keeps its arrival, runtime, io and per-node resources and gets a
node count drawn from NODES (seeded by the instance name). Running jobs get
their unit count from the same draw. To keep the instance's load level
(E/H/F) every on-prem capacity is multiplied by the mean node count of the
instance's new jobs (rounded), so the node-slot demand per capacity unit is
about the same as in the one-node original. Cloud types stay unbounded; a
multi-node job pays for every node (Instance.build).

    uv run python scripts/build_multinode_instances.py [--scale K] [NAME ...]

--scale K first keeps every K-th job and running job (ids renumbered from 0)
and divides every on-prem capacity by K (rounded, at least 1): a small
instance of the same arrival / runtime / io mix and load, for exact solves.

Output: data/generated_multinode/<NAME>_mn.json (<NAME>_s<K>_mn.json with --scale).
"""
from __future__ import annotations

import json
import random
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "generated"
OUT = ROOT / "data" / "generated_multinode"

NODES = {1: 0.55, 2: 0.20, 4: 0.15, 8: 0.10}
DEFAULT = ["A_pos_n100_lE_iM", "A_pos_n100_lH_iM", "B_pos_n100_lE_iM", "B_pos_n100_lH_iM",
           "A_fedhpc_n100_lE_iM", "B_fedhpc_n100_lE_iM", "A_pos_n300_lH_iM", "B_pos_n300_lH_iM"]


def build(name: str, scale: int = 1) -> Path:
    d = json.loads((SRC / f"{name}.json").read_text())
    tag = name if scale == 1 else f"{name}_s{scale}"
    if scale > 1:
        d["jobs"] = [dict(j, id=k) for k, j in enumerate(d["jobs"][::scale])]
        d["running_jobs"] = d.get("running_jobs", [])[::scale]
        for m in d["instance_types"]:
            if m.get("capacity") is not None:
                m["capacity"] = max(1, round(m["capacity"] / scale))
    rng = random.Random(zlib.crc32(tag.encode()))
    sizes, probs = list(NODES), list(NODES.values())
    for j in d["jobs"]:
        j["nodes"] = rng.choices(sizes, probs)[0]
    mean_nodes = sum(j["nodes"] for j in d["jobs"]) / len(d["jobs"])
    caps = {}
    for m in d["instance_types"]:
        if m.get("capacity") is not None:
            m["capacity"] = max(1, round(m["capacity"] * mean_nodes))
            caps[m["id"]] = m["capacity"]
    # running jobs all hold their units at t = 0: trim the draw (largest first) to the capacity
    for rj in d.get("running_jobs", []):
        rj["units"] = rng.choices(sizes, probs)[0]
    for tid, cap in caps.items():
        rjs = sorted((rj for rj in d.get("running_jobs", []) if rj["type_id"] == tid),
                     key=lambda r: -r["units"])
        excess = sum(r["units"] for r in rjs) - cap
        while excess > 0:
            for r in rjs:
                if excess <= 0:
                    break
                if r["units"] > 1:
                    r["units"] -= 1
                    excess -= 1
            if all(r["units"] == 1 for r in rjs):
                break
    d["_info"]["multinode"] = {"source": name, "scale": scale, "nodes_dist": {str(k): v for k, v in NODES.items()},
                               "capacity_scale": mean_nodes, "seed": "crc32(file stem)"}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{tag}_mn.json"
    path.write_text(json.dumps(d))
    return path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--scale", type=int, default=1)
    a = ap.parse_args()
    for n in a.names or DEFAULT:
        p = build(n, a.scale)
        print(p.relative_to(ROOT))
