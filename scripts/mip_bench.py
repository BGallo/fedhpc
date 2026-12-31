"""Benchmark fedhpc.mip against HiGHS and Gurobi on identical MPS files.

Instances
---------
- Kramer et al. (2020) P|r_j|sum w_j C_j: the time-indexed (TI) and
  normal-pattern arc-flow (AF) models of scripts/bench_prjwc.py, written to
  MPS by ``build`` (needs the archive extracted: --kramer-dir).
- MIPLIB 2017 benchmark instances: the scheduling, packing and general
  families, or all 240 (`--set miplib_all`)
  (benchmarks/mip/miplib2017/benchmark-v2/).

Protocol: every solver gets one thread (fedlp's own threads too), the same
time limit and relative gap 1e-4, and each run is a subprocess pinned to one
core (a hard kill at 1.5x the limit + 60 s backstops a solver that ignores
its limit). Results append to a JSONL file; finished (instance, solver)
pairs are skipped, so an interrupted run resumes. What ran is recorded in
<label>.meta.json (hashes of the extensions and of fedhpc.mip, --revision,
compiler, machine, limits); a label resumes only under the same build,
machine and limits (--ignore-provenance overrides, and is recorded).

    uv run python scripts/mip_bench.py build --kramer-dir /tmp/fedhpc_kramer
    uv run python scripts/mip_bench.py run --set kramer20 --time-limit 60 --label k20
    uv run python scripts/mip_bench.py report --label k20

Report: per instance, each solver's status, objective, bound, gap and time;
then per solver the count solved to the gap, the shifted geometric mean of
time (shift 1 s, unsolved at the limit) and the mean primal-dual gap.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "mip_bench"
MPS = OUT / "mps"
MIPLIB = ROOT / "benchmarks" / "mip" / "miplib2017" / "benchmark-v2"
CPUS = [0, 2, 4, 6, 12, 14]           # one hyperthread per physical P-core (as bench_kramer_fair)

KRAMER_GRID = {
    "kramer20": [(20, m, z, 1) for m in (2, 5, 10) for z in (0, 4, 9)],
    "kramer50": [(50, m, z, 1) for m in (2, 5, 10) for z in (0, 4, 9)],
    "kramer100": [(100, m, z, 1) for m in (2, 5, 10) for z in (0, 4, 9)],
}
MIPLIB_SETS = {
    "miplib_sched": ["csched007", "csched008", "mcsched", "lectsched-5-obj", "nursesched-sprint02",
                     "physiciansched3-3", "gfd-schedulen180f7d50m30k18"],
    "miplib_pack": ["bppc4-08", "fhnw-binpack4-4", "fhnw-binpack4-48"],
    # general MIPLIB 2017 benchmark instances of small to medium size, from
    # families where presolve (aggregation, probing) is known to matter:
    # lot sizing, fixed charge, network design, knapsack/assignment structure
    "miplib_general": ["neos5", "gen-ip054", "timtab1", "mas76", "mas74", "gen-ip002", "glass4",
                       "assign1-5-8", "mad", "tr12-30", "exp-1-500-5-5", "binkar10_1", "beasleyC3",
                       "p200x1188c", "pg", "mc11", "pg5_34", "lotsize", "neos17", "mik-250-20-75-4",
                       "sp150x300d", "neos-911970", "50v-10", "neos859080"],
}
SOLVERS = ("fedmip", "highs", "gurobi")


def instances(name: str) -> list[Path]:
    if name in KRAMER_GRID:
        return [MPS / f"{model}_N{n}_M{m}_R{z}_{i}.mps.gz"
                for (n, m, z, i) in KRAMER_GRID[name] for model in ("AF", "TI")]
    if name in MIPLIB_SETS:
        return [MIPLIB / f"{s}.mps.gz" for s in MIPLIB_SETS[name]]
    if name == "miplib_all":   # the whole MIPLIB 2017 benchmark set (240 instances)
        return sorted(MIPLIB.glob("*.mps.gz"))
    if name.startswith("list:"):   # instances named in a file, one per line (MIPLIB, collection, generated)
        return [_find(s.strip()) for s in Path(name[5:]).read_text().split() if s.strip()]
    if name == "collection":   # selected MIPLIB collection instances (routing, packing, scheduling)
        return [_find(s) for s in (MIPLIB.parent / "collection-selected.test").read_text().split()]
    if (OUT / "sets" / f"{name}.txt").exists():   # generated sets (scripts/build_extra_benchmarks.py)
        return [_find(s) for s in (OUT / "sets" / f"{name}.txt").read_text().split()]
    raise SystemExit(f"unknown set {name}")


def _find(name: str) -> Path:
    for d in (MIPLIB, MIPLIB.parent / "collection-selected", MPS):
        if (d / f"{name}.mps.gz").exists():
            return d / f"{name}.mps.gz"
    raise SystemExit(f"no MPS for {name}")


# --------------------------------------------------------------------- build
def build(args) -> None:
    import bench_kramer_fair as bk
    from fedhpc import formulations
    formulations.configure_env()
    MPS.mkdir(parents=True, exist_ok=True)
    for grid in KRAMER_GRID.values():
        for (n, m, z, i) in grid:
            p, w, r, mm = bk.read_instance(bk.inst_path(Path(args.kramer_dir), n, m, z, i))
            T = bk.horizon(p, r, mm)
            for model in ("AF", "TI"):
                out = MPS / f"{model}_N{n}_M{m}_R{z}_{i}.mps.gz"
                if out.exists():
                    continue
                mdl, _ = bk.build(model, p, w, r, mm, T)
                mdl.ModelName = out.name.split(".")[0]
                mdl.write(str(out))
                print("wrote", out.name, flush=True)


# ----------------------------------------------------------------------- run
def _profile(r, problem, seconds, check):
    """Keep native timers and accepted solutions. Null gaps have no finite pair."""
    def finite(v):
        return v if v is not None and math.isfinite(v) else None

    def gap(o, b):
        if finite(o) is None or finite(b) is None:
            return None
        return abs(o - b) / max(abs(o), 1e-10)

    st = r.stats.copy()
    incumbents, samples = [], []
    for t, n, obj, bound, opened, source in st.pop("profile_events"):
        if source:
            # A restarted solve also returns its last improvement to the parent.
            if source == "restart" and incumbents and incumbents[-1]["objective"] == obj:
                continue
            incumbents.append(dict(seconds=t, nodes=n, objective=obj, source=source))
        else:
            samples.append(dict(seconds=t, nodes=n, open=opened, objective=finite(obj),
                                bound=finite(bound), gap=gap(obj, bound)))
    first = incumbents[0] if incumbents else {}
    st["work_phase"] = {k[5:]: st.pop(k) for k in list(st) if k.startswith("work.")}
    st["peak_rss_mb"] = _peak_rss_mb()
    return dict(status=r.status, objective=finite(r.objective), bound=finite(r.bound),
                gap=gap(r.objective, r.bound), nodes=r.nodes, seconds=seconds, solve_seconds=r.seconds,
                first_incumbent_seconds=first.get("seconds"), first_incumbent_nodes=first.get("nodes"),
                first_incumbent_objective=first.get("objective"), first_incumbent_source=first.get("source"),
                incumbents=incumbents, tree_samples=samples, check=check, extra=st,
                rows=problem.m, cols=problem.n, integer_cols=int(problem.integer.sum()), nnz=problem.A.nnz)


def _solve(solver: str, path: str, tl: float, gap: float) -> dict:
    t0 = time.perf_counter()
    if solver.startswith("fedmip"):
        # "fedmip" or "fedmip[k=v;k=v]" (MipOptions; presolve.<k>=v goes to presolve())
        import ast
        from fedhpc.mip import read_mps, solve
        kw, pre = {}, {}
        if "[" in solver:
            for kv in solver[solver.index("[") + 1:-1].split(";"):
                k, v = kv.split("=")
                val = ast.literal_eval(v)
                if k.startswith("presolve."):
                    pre[k[9:]] = val
                else:
                    kw[k] = val
        P = read_mps(path)
        lp = {"threads": 1, **kw.pop("lp_options", {})}   # a variant's fedlp options on top
        r = solve(P, time_limit=tl, gap_rel=gap, verbose=False, lp_options=lp, presolve_options=pre, **kw)
        st = r.stats
        seconds = time.perf_counter() - t0
        # the incumbent checked on the model as read (rows, bounds, integrality)
        check = None
        if r.x is not None:
            row, bnd, intg = P.violations(r.x)
            check = dict(feasible=bool(P.is_feasible(r.x)), row=float(row), bound=float(bnd), integrality=float(intg))
        if "profile_events" in st:
            return _profile(r, P, seconds, check)
        return dict(status=r.status, objective=r.objective, bound=r.bound, nodes=r.nodes,
                    seconds=seconds, check=check,
                    extra={k: st.get(k) for k in ("root_bound_no_cuts", "root_bound", "cuts_added", "presolve",
                                                  "rc_fixed", "restart",
                                                  "lp_iterations", "lp_seconds", "strong_iterations",
                                                  "heuristic_solutions", "root_lp_algorithm", "time",
                                                  "network_rows", "implied_integers",
                                                  "lp_restores_updated", "lp_restores_refactored",
                                                  "lp_failures", "lp_uncertified", "unresolved_leaves",
                                                  "odd_cycle_generated", "odd_cycle_selected",
                                                  "tree_rens_calls", "tree_rens_subs", "tree_rens_found")}
                    | {"work": st.get("work"), "work_phase": {k[5:]: v for k, v in st.items() if k.startswith("work.")},
                       "peak_rss_mb": _peak_rss_mb()})
    if solver.startswith("highs"):
        # "highs" or "highs[option=value;...]" (HiGHS options, e.g. presolve='off')
        import ast
        import highspy
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("time_limit", float(tl))
        h.setOptionValue("mip_rel_gap", gap)
        if "[" in solver:
            for kv in solver[solver.index("[") + 1:-1].split(";"):
                k, v = kv.split("=")
                h.setOptionValue(k, ast.literal_eval(v))
        h.readModel(path)
        h.run()
        info = h.getInfo()
        ms = h.getModelStatus()
        name = h.modelStatusToString(ms).lower()
        status = {"optimal": "optimal", "infeasible": "infeasible", "time limit reached": "time_limit"}.get(name, name)
        has = info.primal_solution_status == 2
        return dict(status=status, objective=info.objective_function_value if has else None,
                    bound=info.mip_dual_bound, nodes=int(info.mip_node_count),
                    seconds=time.perf_counter() - t0)
    if solver == "gurobi":
        import gurobipy as gp
        from fedhpc import formulations
        formulations.configure_env()
        g = gp.read(path, env=formulations._shared_env)
        g.Params.OutputFlag = 0
        g.Params.Threads = 1
        g.Params.TimeLimit = tl
        g.Params.MIPGap = gap
        g.optimize()
        status = {2: "optimal", 3: "infeasible", 9: "time_limit"}.get(g.Status, f"status{g.Status}")
        return dict(status=status, objective=g.ObjVal if g.SolCount else None, bound=g.ObjBound,
                    nodes=int(g.NodeCount), seconds=time.perf_counter() - t0)
    raise ValueError(solver)


def _worker(task, q):
    solver, path, tl, gap, cpu = task
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        os.sched_setaffinity(0, {cpu})
        if os.sched_getaffinity(0) != {cpu}:
            raise RuntimeError(f"Could not pin benchmark worker to CPU {cpu}")
        result = _solve(solver, path, tl, gap)
        q.put(dict(result, cpu=cpu))
    except Exception as e:  # noqa: BLE001 - recorded, the bench goes on
        import traceback
        q.put(dict(status="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:]))


def _peak_rss_mb():
    """This process's peak resident set (each run is its own process)."""
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_one(solver, path, tl, gap, cpu) -> dict:
    """One run in a fresh process. The result is read before joining (a
    child cannot exit while its queue's feeder still holds data); a child
    alive past the hard limit is killed."""
    import queue as _queue
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=((solver, str(path), tl, gap, cpu), q))
    t0 = time.perf_counter()
    p.start()
    hard = 1.5 * tl + 60
    try:
        res = q.get(timeout=hard)
    except _queue.Empty:
        res = None
    p.join(10)
    if p.is_alive():
        p.kill()
        p.join()
    if res is None:
        return dict(status="killed" if time.perf_counter() - t0 >= hard else "crashed",
                    exitcode=p.exitcode, seconds=time.perf_counter() - t0)
    return res


def permuted(path: Path, k: int, rows: bool = True) -> Path:
    """A copy of the model with its rows and columns shuffled (seed k), for
    performance variability: MIPLIB's permutation runs. The same instance
    under another order shows how much of a result is the path's luck.
    Cached in results/mip_bench/mps/perm/ (ignored by git).
    rows=False keeps the row order: the time-indexed detection reads runs
    of consecutive capacity rows, so a row shuffle hides that structure
    (TI_N100_M2_R4: no list scheduling, root LP 0.6 -> 11 s) and measures
    the detection's order dependence rather than noise."""
    out = OUT / "mps" / "perm" / f"{path.name.split('.')[0]}.{'p' if rows else 'c'}{k}.mps"
    if out.exists():
        return out
    import highspy
    import numpy as np
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.readModel(str(path))
    lp = h.getLp()
    n, m = lp.num_col_, lp.num_row_
    rng = np.random.default_rng(k)
    pc, pr = rng.permutation(n), (rng.permutation(m) if rows else np.arange(m))
    rinv = np.empty(m, dtype=np.int64)
    rinv[pr] = np.arange(m)
    st = np.asarray(lp.a_matrix_.start_)
    idx = np.asarray(lp.a_matrix_.index_)
    val = np.asarray(lp.a_matrix_.value_)
    q = highspy.HighsLp()
    q.num_col_, q.num_row_ = n, m
    q.sense_, q.offset_ = lp.sense_, lp.offset_
    q.col_cost_ = np.asarray(lp.col_cost_)[pc]
    q.col_lower_ = np.asarray(lp.col_lower_)[pc]
    q.col_upper_ = np.asarray(lp.col_upper_)[pc]
    q.row_lower_ = np.asarray(lp.row_lower_)[pr]
    q.row_upper_ = np.asarray(lp.row_upper_)[pr]
    integ = lp.integrality_   # a property: one copy, not one per column
    if len(integ):
        q.integrality_ = [integ[j] for j in pc]
    starts, I, V = [0], [], []
    for j in pc:
        a, b = st[j], st[j + 1]
        I.extend(rinv[idx[a:b]].tolist())
        V.extend(val[a:b].tolist())
        starts.append(len(I))
    q.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    q.a_matrix_.start_, q.a_matrix_.index_, q.a_matrix_.value_ = starts, I, V
    q.a_matrix_.num_col_, q.a_matrix_.num_row_ = n, m
    out.parent.mkdir(parents=True, exist_ok=True)
    g = highspy.Highs()
    g.setOptionValue("output_flag", False)
    g.passModel(q)
    tmp = out.with_suffix(".tmp.mps")
    g.writeModel(str(tmp))
    tmp.rename(out)
    return out


def provenance(args) -> dict:
    """What a run's results depend on. ``identity`` must match to resume."""
    import hashlib
    import platform
    import subprocess
    from fedhpc.mip import _native

    def sha(*paths):
        h = hashlib.sha256()
        for p in paths:
            h.update(Path(p).read_bytes())
        return h.hexdigest()

    def compiler(path):   # the .comment section's GCC / clang version strings
        import re
        found = re.findall(rb"GCC: \([^)\0]*\) [^\0]+|clang version [^\0]+", Path(path).read_bytes())
        return sorted({f.decode(errors="replace") for f in found})

    cpu = platform.processor()
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    versions = {}
    for solver, module in (("highs", "highspy"), ("gurobi", "gurobipy")):
        if any(s.startswith(solver) for s in args.solvers):
            from importlib.metadata import version
            versions[solver] = version(module)
    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    exts = {m.__name__.rsplit(".", 1)[-1]: m.__file__ for m in (_native._fedlp, _native._fedmip) if m is not None}
    return dict(
        identity=dict(extensions={k: sha(v) for k, v in exts.items()},
                      python=sha(*sorted(Path(_native.__file__).parent.glob("*.py"))),
                      revision=args.revision, machine=[platform.node(), cpu], time_limit=args.time_limit,
                      gap=args.gap, versions=versions),
        extension_files=exts, compiler={k: compiler(v) for k, v in exts.items()}, checkout=git,
        workers=args.workers, cpus=CPUS[: args.workers], solver_threads=1, lp_threads=1,
        started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def check_provenance(out: Path, now: dict, ignore: bool = False) -> None:
    """Record ``now`` beside the results; SystemExit where ``out`` already
    holds results of another build, machine or limit (or of an unknown one)."""
    meta = out.with_suffix(".meta.json")
    sessions = json.loads(meta.read_text())["sessions"] if meta.exists() else []
    if out.exists() and out.stat().st_size and not ignore:
        if not sessions:
            raise SystemExit(f"{out.name} has results of unrecorded provenance: use a new --label")
        was = sessions[-1]["identity"]
        diff = [k for k in sorted(was.keys() | now["identity"].keys()) if was.get(k) != now["identity"].get(k)]
        if diff:
            raise SystemExit(f"{out.name} was run with another {', '.join(diff)}: use a new --label")
    if ignore:
        now = dict(now, ignored_provenance=True)
    meta.write_text(json.dumps(dict(sessions=[*sessions, now]), indent=1) + "\n")


def run(args) -> None:
    out = OUT / f"{args.label}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    check_provenance(out, provenance(args), args.ignore_provenance)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["instance"], r["solver"]))
    tasks = []
    for s in args.set:
        for path in instances(s):
            if not path.exists():
                print("missing", path, file=sys.stderr)
                continue
            for k in range(args.permute + 1):
                cols_only = args.permute_mode == "cols" or (args.permute_mode == "auto" and path.name[:3] in ("AF_", "TI_"))
                name = path.name.split(".")[0] + ((f"#c{k}" if cols_only else f"#p{k}") if k else "")
                for solver in args.solvers:
                    key = (name, solver)
                    if key not in done:
                        tasks.append((key, s, solver, path if k == 0 else permuted(path, k, rows=not cols_only)))
    from concurrent.futures import ThreadPoolExecutor
    allowed = os.sched_getaffinity(0)
    cpus = [cpu for cpu in CPUS if cpu in allowed][: args.workers]
    if args.workers < 1 or not cpus:
        raise SystemExit("No performance-core workers available with the requested worker count and CPU affinity")
    print(f"{len(tasks)} runs, {len(cpus)} at a time on CPUs {cpus}, {args.time_limit:g} s each", flush=True)
    free = list(cpus)
    import threading
    lock = threading.Lock()

    def go(t):
        key, s, solver, path = t
        with lock:
            cpu = free.pop()
        try:
            r = run_one(solver, path, args.time_limit, args.gap, cpu)
        finally:
            with lock:
                free.append(cpu)
        r.update(instance=key[0], solver=solver, set=s, time_limit=args.time_limit, gap_target=args.gap)
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(r, default=str) + "\n")
        detail = (f" nodes {r['nodes']} gap {r['gap']} first {r['first_incumbent_seconds']} "
                  f"via {r['first_incumbent_source']}" if "incumbents" in r else "")
        print(f"{key[0]:34s} {solver:7s} {r.get('status')!s:11s} obj {r.get('objective')} "
              f"bound {r.get('bound')} {r.get('seconds', 0):.1f}s{detail}", flush=True)

    with ThreadPoolExecutor(max_workers=len(cpus)) as ex:
        list(ex.map(go, tasks))


# -------------------------------------------------------------------- report
def _gap(r) -> float:
    o, b = r.get("objective"), r.get("bound")
    if o is None or b is None:
        return 1.0
    if not (math.isfinite(o) and math.isfinite(b)):
        return 1.0
    return min(1.0, abs(o - b) / max(abs(o), 1e-9))


def report(args) -> None:
    rows = [json.loads(line) for line in (OUT / f"{args.label}.jsonl").read_text().splitlines()]
    by = {}
    for r in rows:
        by.setdefault(r["instance"], {})[r["solver"]] = r
    seen = {s for v in by.values() for s in v}
    solvers = sorted(seen, key=lambda s: (s not in SOLVERS, SOLVERS.index(s) if s in SOLVERS else 0, s))
    print(f"{'instance':34s} " + " ".join(f"{s:>30s}" for s in solvers))
    for inst in sorted(by):
        cells = []
        for s in solvers:
            r = by[inst].get(s)
            if r is None:
                cells.append(f"{'-':>30s}")
                continue
            o = r.get("objective")
            cells.append(f"{r['status'][:7]:>8s} {o if o is None else round(o, 2)!s:>11s} "
                         f"{_gap(r):7.1e} {r.get('seconds', 0):5.0f}s")
        print(f"{inst:34s} " + " ".join(cells))
    print()
    for s in solvers:
        rs = [v[s] for v in by.values() if s in v]
        tl = rs[0].get("time_limit", 60) if rs else 60
        solved = [r for r in rs if r["status"] == "optimal"]
        sgm = math.exp(sum(math.log(min(r.get("seconds", tl), tl) + 1.0) if r["status"] == "optimal"
                           else math.log(tl + 1.0) for r in rs) / max(1, len(rs))) - 1.0
        mg = sum(_gap(r) for r in rs) / max(1, len(rs))
        print(f"{s:8s} solved {len(solved):3d}/{len(rs):3d}  shifted geomean time {sgm:8.2f}s  mean gap {mg:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--kramer-dir", default="/tmp/fedhpc_kramer")
    r = sub.add_parser("run")
    r.add_argument("--set", nargs="+", default=["kramer20"])
    r.add_argument("--solvers", nargs="+", default=list(SOLVERS))
    r.add_argument("--time-limit", type=float, default=60.0)
    r.add_argument("--gap", type=float, default=1e-4)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--permute", type=int, default=0, help="K extra runs per instance on row/column-permuted copies (seeds 1..K)")
    r.add_argument("--permute-mode", choices=("auto", "both", "cols"), default="auto",
                   help="what --permute shuffles: rows and columns, columns only, or auto (columns only on the Kramer AF_/TI_ models)")
    r.add_argument("--label", required=True)
    r.add_argument("--revision", default=None, help="the source revision of the build under test (recorded)")
    r.add_argument("--ignore-provenance", action="store_true", help="resume a label run with another build or limit")
    rp = sub.add_parser("report")
    rp.add_argument("--label", required=True)
    args = ap.parse_args()
    {"build": build, "run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
