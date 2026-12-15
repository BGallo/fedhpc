"""Run paired branching ablations from the repository root. Output JSONL on stdout."""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np

from fedhpc.mip import MipProblem, read_mps, solve

ROOT = Path("benchmarks/mip/miplib2017")
CASES = """app1-1 assign1-5-8 binkar10_1 bppc4-08 fastxgemm-n2r6s0t2
fhnw-binpack4-4 fhnw-binpack4-48 gen-ip002 glass4 graphdraw-domain mad
markshare_4_0 mas74 mas76 mik-250-20-75-4 neos-3083819-nubu neos-3046615-murg
neos17 neos859080 nu25-pr12 pg reblock115 timtab1 tr12-30 ns1208400""".split()
FLAGS = dict(P="pc_prior_combined", I="inference_symmetry", Q="branch_queue_tiebreak", A="sb_adaptive")
VARIANTS = "B P I Q PI PQ IQ PIQ A".split()


def pin(queue):
    os.sched_setaffinity(0, {queue.get()})


def run(task, wall=120, emit=None):
    name, seed, budget, variants, repeat = task
    p = read_mps(ROOT / "benchmark-v2" / (name + ".mps.gz"))
    if seed:
        rng = np.random.default_rng(seed)
        c, r = rng.permutation(p.n), rng.permutation(p.m)
        p = MipProblem(p.A[r][:, c], p.row_lo[r], p.row_hi[r], p.lb[c], p.ub[c],
                       p.c[c], p.integer[c], p.offset, name, p.maximize)
    order = variants.copy()
    random.Random(f"{name}-{seed}-{repeat}").shuffle(order)
    rows = []
    for variant in order:
        start = time.perf_counter()
        result = solve(p, threads=1, verbose=False, work_stop=True, work_limit=budget,
                       time_limit=wall, work_wall_factor=20,
                       **{flag: code in variant for code, flag in FLAGS.items()})
        elapsed = time.perf_counter() - start
        stats = result.stats
        rows.append(dict(instance=name, seed=seed, repeat=repeat, variant=variant, budget=budget,
                         cpu=next(iter(os.sched_getaffinity(0))), seconds=elapsed,
                         status=result.status, nodes=result.nodes, objective=result.objective,
                         bound=result.bound, wall=wall, work=stats.get("work", 0), root=stats.get("root_bound"),
                         decisions=stats.get("br_decisions", 0), orbit=stats.get("sym_root_orbit_cols", 0),
                         feasible=None if result.x is None else bool(p.is_feasible(result.x)),
                         lp=stats.get("lp_iterations"), maximize=p.maximize))
        row = rows[-1]
        for key in ("bound", "root", "objective"):
            if row[key] is not None and not math.isfinite(row[key]):
                row[key] = None
        if emit is not None:
            emit(row)
    return rows


def physical_cpus():
    """Keep one allowed thread per physical core on Linux."""
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        cores.setdefault(topology.read_text().strip() if topology.exists() else cpu, cpu)
    return list(cores.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=CASES)
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--budget", type=int)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--cpus", type=int, nargs="+", default=physical_cpus())
    args = parser.parse_args()
    # Spawned workers inherit these before importing numpy.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    tasks = [(name, seed, args.budget or (8_000_000_000 if name == "ns1208400" else 2_400_000_000),
              args.variants, args.repeat) for name in args.cases for seed in args.seeds]
    random.Random(115).shuffle(tasks)
    tasks.sort(key=lambda t: -t[2])
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    cpus = args.cpus[:len(tasks)]
    for cpu in cpus:
        queue.put(cpu)
    with ctx.Pool(len(cpus), initializer=pin, initargs=(queue,)) as pool:
        for block in pool.imap_unordered(run, tasks):
            for row in block:
                print(json.dumps(row, allow_nan=False), flush=True)
