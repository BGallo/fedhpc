"""Resume a full MIPLIB-240 paired run, with live per-solve checkpoints."""
import argparse
import json
import os
import random
import multiprocessing as mp
from pathlib import Path
from queue import Empty

from mip_branch_bench import ROOT, VARIANTS, physical_cpus, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/mip_bench/branch_full_pooled.jsonl"))
    parser.add_argument("--budget", type=int, default=48_000_000_000)
    parser.add_argument("--wall", type=int, default=360)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    all_names = sorted(p.name.removesuffix(".mps.gz") for p in (ROOT / "benchmark-v2").glob("*.mps.gz"))
    names = args.cases or all_names
    assert len(all_names) == 240 and set(names) <= set(all_names)
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            d = json.loads(line)
            if d.get("prior") != "pooled":
                parser.error("Historical branching checkpoint. Use a new output file for the pooled prior.")
            assert (d["seed"], d["budget"], d["wall"]) == (args.seed, args.budget, args.wall)
            key = d["instance"], d["variant"]
            assert key not in done
            done.add(key)
    random.Random(115).shuffle(names)
    ctx = mp.get_context("fork")
    jobs = ctx.Queue()
    # Start previously slow models first to reduce the tail on the last cores.
    prior = {d["instance"]: d for line in Path("results/mip_bench/deg240.jsonl").read_text().splitlines()
             if (d := json.loads(line))["solver"] == "fedmip"}
    def estimate(name):
        d = prior[name]
        return min(args.wall, d["seconds"] * (1 if d["status"] != "time_limit" else
                   args.budget / max(d["extra"]["work"], 1)))
    for name in sorted(names, key=estimate, reverse=True):
        variants = [v for v in args.variants if (name, v) not in done]
        if variants:
            jobs.put((name, args.seed, args.budget, variants, 0))
    lock = ctx.Lock()
    with args.out.open("a") as file:
        def emit(row):
            with lock:
                print(json.dumps(row, allow_nan=False), file=file, flush=True)

        def worker(cpu):
            os.sched_setaffinity(0, {cpu})
            while True:
                try:
                    task = jobs.get(timeout=1)
                except Empty:
                    return
                run(task, wall=args.wall, emit=emit)

        cpus = physical_cpus()
        workers = [ctx.Process(target=worker, args=(cpu,)) for cpu in cpus]
        for process in workers:
            process.start()
        for process in workers:
            process.join()
        if any(process.exitcode != 0 for process in workers):
            raise RuntimeError("Worker failed. Rerun to resume missing rows.")


if __name__ == "__main__":
    main()
