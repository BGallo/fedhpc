"""MPS benchmark instances for problem classes MIPLIB has few of.

    uv run python scripts/build_extra_benchmarks.py bpp      # BPPLIB arc-flow models
    uv run python scripts/build_extra_benchmarks.py cvrp     # CVRPLIB single-commodity flow models

Writes results/mip_bench/mps/{BPP,CVRP}_*.mps.gz and the set lists
results/mip_bench/sets/{bpp_af,cvrp_flow}.txt (mip_bench --set list:...).

bpp: the arc-flow model of Valerio de Carvalho (1999) for bin packing /
cutting stock, over BPPLIB's CSP-format instances (benchmarks/packing/bpplib;
item types w_i with demands d_i, bin capacity C). Nodes are the partial bin
loads reachable by packing items in non-increasing size order (the standard
symmetry reduction: an item arc of type i leaves node u only if u is a sum of
items of size >= w_i), item arcs (u, u + w_i) are general integers in
[0, d_i], loss arcs (u, C) close every reachable u < C. Rows: flow
conservation at every internal node, the outflow at 0 equal to z (the bins
used, the objective), the demand rows sum_{arcs of i} >= d_i. The LP bound
is the Gilmore-Gomory one (the IRUP holds on almost all of them: proving
optimality is finding a primal at the rounded-up LP bound).

cvrp: the two-index single-commodity flow model of Gavish and Graves (1978)
for the CVRP (binary arc x_ij, load f_ij in [d_j x_ij, (Q - d_i) x_ij]) over
CVRPLIB .vrp files (benchmarks/routing/cvrplib/*/): every customer one arc
in and one out, the depot K out (K from the instance name, k<K>), the load
dropping by d_i at customer i. Distances are rounded to integers as CVRPLIB's
A/B/E/P/X sets prescribe.
"""
from __future__ import annotations

import gzip
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MPS = ROOT / "results" / "mip_bench" / "mps"
SETS = ROOT / "results" / "mip_bench" / "sets"
BPPLIB = ROOT / "benchmarks" / "packing" / "bpplib"
CVRPLIB = ROOT / "benchmarks" / "routing" / "cvrplib"


def write_mps(path: Path, name, c, A_rows, row_lo, row_hi, lb, ub, integer):
    """A_rows: list of (cols, vals). Free MPS written directly (no solver needed)."""
    n = len(c)
    cols = [[] for _ in range(n)]
    for i, (cc, vv) in enumerate(A_rows):
        for j, v in zip(cc, vv):
            cols[j].append((i, v))
    out = [f"NAME {name}", "ROWS", " N obj"]
    rng = []
    for i in range(len(A_rows)):
        lo, hi = row_lo[i], row_hi[i]
        if lo == hi:
            out.append(f" E r{i}")
        elif math.isinf(hi):
            out.append(f" G r{i}")
        elif math.isinf(lo):
            out.append(f" L r{i}")
        else:
            out.append(f" G r{i}")
            rng.append((i, hi - lo))
    out.append("COLUMNS")
    marker = False
    for j in range(n):
        if integer[j] != marker:
            out.append(f" M{j} 'MARKER' '{'INTORG' if integer[j] else 'INTEND'}'")
            marker = integer[j]
        if c[j] != 0:
            out.append(f" x{j} obj {c[j]:.17g}")
        for i, v in cols[j]:
            out.append(f" x{j} r{i} {v:.17g}")
    if marker:
        out.append(" Mend 'MARKER' 'INTEND'")
    out.append("RHS")
    for i in range(len(A_rows)):
        lo, hi = row_lo[i], row_hi[i]
        r = hi if math.isinf(lo) else lo
        if r != 0:
            out.append(f" rhs r{i} {r:.17g}")
    if rng:
        out.append("RANGES")
        out += [f" rng r{i} {v:.17g}" for i, v in rng]
    out.append("BOUNDS")
    for j in range(n):
        if lb[j] != 0:
            out.append(f" LO bnd x{j} {lb[j]:.17g}" if not math.isinf(lb[j]) else f" MI bnd x{j}")
        if not math.isinf(ub[j]):
            out.append(f" UP bnd x{j} {ub[j]:.17g}")
        elif integer[j]:
            out.append(f" PL bnd x{j}")
    out.append("ENDATA")
    with gzip.open(path, "wt") as f:
        f.write("\n".join(out) + "\n")


# ------------------------------------------------------------------- bpp
def read_csp(path: Path):
    t = path.read_text().split()
    m, C = int(t[0]), int(t[1])
    w = [int(t[2 + 2 * k]) for k in range(m)]
    d = [int(t[3 + 2 * k]) for k in range(m)]
    o = sorted(range(m), key=lambda k: -w[k])
    return [w[k] for k in o], [d[k] for k in o], C


def bpp_arcflow(w, d, C):
    reach = np.zeros(C + 1, bool)
    reach[0] = True
    arcs = []   # (u, v, type)
    for i, (wi, di) in enumerate(zip(w, d)):
        # nodes reachable with types 0..i-1, then up to d_i copies of type i
        new = reach.copy()
        for _ in range(di):
            sh = np.zeros_like(new)
            sh[wi:] = new[:-wi] if wi > 0 else new
            sh &= ~new
            if not sh.any():
                break
            new |= sh
        for u in np.nonzero(reach | new)[0]:
            if u + wi <= C and (reach[u] or new[u]):
                arcs.append((int(u), int(u + wi), i))
        reach = new
    # only item arcs whose tail is reachable within the type ordering were kept;
    # drop arcs leaving nodes nothing reaches (heads of no arc, besides 0)
    heads = {0} | {v for (_, v, _) in arcs}
    arcs = [a for a in arcs if a[0] in heads]
    nodes = sorted(heads | {C})
    loss = [(u, C) for u in nodes if u < C]
    idx = {u: k for k, u in enumerate(nodes)}
    na, nl = len(arcs), len(loss)
    n = na + nl + 1          # + z
    zc = n - 1
    c = [0.0] * n
    c[zc] = 1.0
    lb = [0.0] * n
    ub = [float(d[t]) for (_, _, t) in arcs] + [math.inf] * nl + [math.inf]
    integer = [True] * n
    rows, lo, hi = [], [], []
    inc = {u: ([], []) for u in nodes}
    for j, (u, v, _) in enumerate(arcs):
        inc[u][0].append(j), inc[u][1].append(-1.0)
        inc[v][0].append(j), inc[v][1].append(1.0)
    for k, (u, v) in enumerate(loss):
        j = na + k
        inc[u][0].append(j), inc[u][1].append(-1.0)
        inc[v][0].append(j), inc[v][1].append(1.0)
    for u in nodes:   # inflow - outflow = -z at 0, z at C, 0 elsewhere
        cc, vv = inc[u]
        if u == 0:
            cc, vv = cc + [zc], vv + [1.0]
        elif u == C:
            cc, vv = cc + [zc], vv + [-1.0]
        if cc:
            rows.append((cc, vv)), lo.append(0.0), hi.append(0.0)
    for t in range(len(w)):
        cc = [j for j, a in enumerate(arcs) if a[2] == t]
        rows.append((cc, [1.0] * len(cc))), lo.append(float(d[t])), hi.append(math.inf)
    return c, rows, lo, hi, lb, ub, integer


BPP_PICK = [   # (directory, glob, how many, spread over the sorted list)
    ("Falkenauer_CSP/Falkenauer_CSP/Falkenauer_U", "*.txt", 10),
    ("Falkenauer_CSP/Falkenauer_CSP/Falkenauer_T", "*.txt", 10),
    ("Scholl_CSP/Scholl_CSP/Scholl_1", "*.txt", 10),
    ("Scholl_CSP/Scholl_CSP/Scholl_2", "*.txt", 10),
    ("Scholl_CSP/Scholl_CSP/Scholl_3", "*.txt", 3),
    ("Hard28_CSP/Hard28_CSP", "*.txt", 10),
    ("Schwerin_CSP/Schwerin_CSP/Schwerin_1", "*.txt", 4),
    ("Schwerin_CSP/Schwerin_CSP/Schwerin_2", "*.txt", 4),
    ("Waescher_CSP/Waescher_CSP", "*.txt", 6),
]


def build_bpp(max_nnz=400_000):
    names = []
    for d, g, k in BPP_PICK:
        fs = sorted((BPPLIB / d).glob(g))
        pick = [fs[int(i * len(fs) / k)] for i in range(k)] if len(fs) > k else fs
        for f in pick:
            name = "BPP_" + re.sub(r"[^A-Za-z0-9_]", "_", f.stem.replace("_CSP", ""))
            out = MPS / f"{name}.mps.gz"
            if not out.exists():
                w, dd, C = read_csp(f)
                c, rows, lo, hi, lb, ub, integer = bpp_arcflow(w, dd, C)
                nnz = sum(len(r[0]) for r in rows)
                if nnz > max_nnz:
                    print("skip", name, nnz, "nonzeros", flush=True)
                    continue
                write_mps(out, name, c, rows, lo, hi, lb, ub, integer)
                print("wrote", name, len(c), "cols", len(rows), "rows", nnz, "nnz", flush=True)
            names.append(name)
    return names


# ------------------------------------------------------------------ cvrp
def read_vrp(path: Path):
    txt = path.read_text()
    Q = int(re.search(r"CAPACITY\s*:\s*(\d+)", txt).group(1))
    sec = lambda s: re.search(s + r"\s*\n(.*?)(?:\n[A-Z_]+_SECTION|\nDEPOT_SECTION|\nEOF)", txt, re.S).group(1)
    xy = np.array([[float(v) for v in l.split()[1:3]] for l in sec("NODE_COORD_SECTION").strip().splitlines()])
    dem = np.array([int(l.split()[1]) for l in sec("DEMAND_SECTION").strip().splitlines()])
    K = int(re.search(r"-k(\d+)", path.stem).group(1))
    return xy, dem, Q, K


def cvrp_flow(xy, dem, Q, K):
    N = len(xy)
    D = np.rint(np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)))
    arcs = [(i, j) for i in range(N) for j in range(N) if i != j and dem[i] + dem[j] <= Q]
    na = len(arcs)
    n = 2 * na   # x then f
    c = [float(D[i, j]) for (i, j) in arcs] + [0.0] * na
    lb = [0.0] * n
    ub = [1.0] * na + [float(Q)] * na
    integer = [True] * na + [False] * na
    rows, lo, hi = [], [], []
    out_ = [[] for _ in range(N)]
    in_ = [[] for _ in range(N)]
    for a, (i, j) in enumerate(arcs):
        out_[i].append(a), in_[j].append(a)
    for i in range(N):
        r = 1.0 if i else float(K)
        rows.append((out_[i], [1.0] * len(out_[i]))), lo.append(r), hi.append(r)
        rows.append((in_[i], [1.0] * len(in_[i]))), lo.append(r), hi.append(r)
    for i in range(1, N):   # inflow load - outflow load = d_i
        cc = [na + a for a in in_[i]] + [na + a for a in out_[i]]
        vv = [1.0] * len(in_[i]) + [-1.0] * len(out_[i])
        rows.append((cc, vv)), lo.append(float(dem[i])), hi.append(float(dem[i]))
    for a, (i, j) in enumerate(arcs):   # d_j x <= f <= (Q - d_i) x
        rows.append(([na + a, a], [1.0, -float(dem[j])])), lo.append(0.0), hi.append(math.inf)
        rows.append(([na + a, a], [1.0, -float(Q - dem[i])])), lo.append(-math.inf), hi.append(0.0)
    return c, rows, lo, hi, lb, ub, integer


def synth_cvrp(seed: int, n: int, slack: int = 0) -> Path:
    """An Augerat-A-style instance (uniform integer points in [0, 100]^2,
    demands 1-24, Q = 100, K = ceil(sum d / Q) + slack), written to benchmarks/routing/synthetic/. Synthetic: no BKS."""
    rng = np.random.default_rng(seed)
    xy = rng.integers(0, 101, size=(n + 1, 2))
    dem = np.r_[0, rng.integers(1, 25, size=n)]
    K = int(math.ceil(dem.sum() / 100)) + slack
    d = CVRPLIB.parent / "synthetic"
    d.mkdir(exist_ok=True)
    f = d / f"S{seed}-n{n + 1}-k{K}.vrp"
    lines = [f"NAME : {f.stem}", f"COMMENT : synthetic, fedhpc build_extra_benchmarks seed {seed}", "TYPE : CVRP",
             f"DIMENSION : {n + 1}", "EDGE_WEIGHT_TYPE : EUC_2D", "CAPACITY : 100", "NODE_COORD_SECTION"]
    lines += [f" {i + 1} {xy[i, 0]} {xy[i, 1]}" for i in range(n + 1)]
    lines += ["DEMAND_SECTION"] + [f"{i + 1} {dem[i]}" for i in range(n + 1)] + ["DEPOT_SECTION", " 1", " -1", "EOF"]
    f.write_text("\n".join(lines) + "\n")
    return f


def build_cvrp(max_n=80):
    names = []
    for k, n in enumerate([20, 20, 25, 25, 30, 30, 35, 35, 40, 40, 45, 50]):
        synth_cvrp(1000 + k, n, slack=k % 2)
    for f in sorted(CVRPLIB.glob("*/*.vrp")) + sorted((CVRPLIB.parent / "synthetic").glob("*.vrp")):
        m = re.search(r"-n(\d+)-", f.stem)
        if not m or int(m.group(1)) > max_n:
            continue
        name = "CVRP_" + re.sub(r"[^A-Za-z0-9_]", "_", f.stem)
        out = MPS / f"{name}.mps.gz"
        if not out.exists():
            c, rows, lo, hi, lb, ub, integer = cvrp_flow(*read_vrp(f))
            write_mps(out, name, c, rows, lo, hi, lb, ub, integer)
            print("wrote", name, len(c), "cols", len(rows), "rows", flush=True)
        names.append(name)
    return names


def main():
    MPS.mkdir(parents=True, exist_ok=True)
    SETS.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:] or ["bpp", "cvrp"]
    if "bpp" in what:
        (SETS / "bpp_af.txt").write_text("\n".join(build_bpp()) + "\n")
    if "cvrp" in what:
        (SETS / "cvrp_flow.txt").write_text("\n".join(build_cvrp()) + "\n")


if __name__ == "__main__":
    main()
