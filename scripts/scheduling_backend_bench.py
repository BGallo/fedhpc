"""Matched benchmarks for the scheduling LP/MIP backends and published models.

Use an extracted Kramer archive and set FEDLP_DIR to a Release build of both
native modules. Every worker runs on one core and times model build and solve,
with the instance and a common scheduling seed prepared outside the timer.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import time

import numpy as np
from scipy import sparse

from bench_kramer_fair import horizon, inst_path, read_instance
from bench_prjwc import fed_instance, normal_pattern_graph
from bpc_bench import TRACE, real_slice
from scheduling_paper_references import PricingLibrary, kramer_branch_price, pessoa_branch_cut_handoff
from fedhpc import bpc, lp_backend, lpfirst
from fedhpc.data import Instance
from fedhpc.mip import MipProblem, solve
from fedhpc.mip._native import _fedlp, _fedmip


class Rows:
    def __init__(self):
        self.rows, self.cols, self.values = [], [], []
        self.lo, self.hi = [], []

    def add(self, entries, lo, hi):
        for j, a in entries:
            self.rows.append(len(self.lo))
            self.cols.append(j)
            self.values.append(a)
        self.lo.append(lo)
        self.hi.append(hi)

    def problem(self, cost, lower, upper, integer):
        matrix = sparse.csr_matrix((self.values, (self.rows, self.cols)),
                                   shape=(len(self.lo), len(cost)))
        return MipProblem(matrix, self.lo, self.hi, lower, upper, cost, integer)


def kramer_arc_flow(p, w, r, m, end):
    """Kramer equations (6)–(10), including the constant processing term."""
    nodes, jobs, idle = normal_pattern_graph(p, r, end)
    position = {t: i for i, t in enumerate(nodes)}
    count = len(jobs) + len(idle)
    row, col, val = [], [], []
    for j, (q, t, job) in enumerate(jobs):
        row.extend((job, len(p) + position[q], len(p) + position[t]))
        col.extend((j, j, j))
        val.extend((1.0, 1.0, -1.0))
    for j, (q, t) in enumerate(idle, len(jobs)):
        row.extend((len(p) + position[q], len(p) + position[t]))
        col.extend((j, j))
        val.extend((1.0, -1.0))
    flow = np.zeros(len(nodes))
    flow[position[min(r)]] = m
    flow[position[end]] = -m
    return MipProblem(
        sparse.csr_matrix((val, (row, col)), shape=(len(p) + len(nodes), count)),
        np.r_[np.ones(len(p)), flow], np.r_[np.full(len(p), np.inf), flow],
        np.zeros(count), np.r_[np.ones(len(jobs)), np.full(len(idle), m)],
        np.r_[[w[j] * q for q, _, j in jobs], np.zeros(len(idle))],
        np.arange(count) < len(jobs),
        offset=float(sum(weight * duration for weight, duration in zip(w, p))),
    )


def predecessor_time(p, w, r, machines, end):
    """Predecessor–time path formulation with waits, for the common objective."""
    n = len(p)
    nodes, arcs, _ = normal_pattern_graph(p, r, end)
    count = len(nodes)
    times = {t: i for i, t in enumerate(nodes)}
    sink = n + (n + 1) * count
    q, t, job = np.asarray(arcs, dtype=np.int32).T
    first = np.asarray([times[x] for x in q], dtype=np.int32)
    last = np.asarray([times[x] for x in t], dtype=np.int32)
    predecessor, arc = np.nonzero(np.arange(n + 1)[:, None] != job)
    size = len(arc)
    start = n + predecessor * count + first[arc]
    finish = n + job[arc] * count + last[arc]
    idle_start = np.arange(n, sink)
    idle_end = np.where((idle_start - n) % count == count - 1, sink, idle_start + 1)
    idle_col = np.arange(size, size + len(idle_start))
    col = np.arange(size)
    matrix = sparse.csr_matrix((
        np.r_[np.ones(2 * size), -np.ones(size), np.ones(len(idle_col)), -np.ones(len(idle_col))],
        (np.r_[job[arc], start, finish, idle_start, idle_end], np.r_[col, col, col, idle_col, idle_col]),
    ), shape=(sink + 1, size + len(idle_col)))
    rhs = np.zeros(sink + 1)
    rhs[:n] = 1
    rhs[n + n * count + times[min(r)]] = machines
    rhs[sink] = -machines
    return MipProblem(matrix, rhs, rhs.copy(), np.zeros(matrix.shape[1]),
                      np.r_[np.ones(size), np.full(len(idle_col), machines)],
                      np.r_[np.asarray(w)[job[arc]] * t[arc], np.zeros(len(idle_col))],
                      np.arange(matrix.shape[1]) < size)


def starburst_whole_node(p, r, machines, end, wait_budget, big_m=1e6):
    """Whole-node restriction of Starburst's published milp_solver_v3.

    GPU position and horizontal precedences are fixed to zero when a job
    occupies all GPUs of its node. Keep the two directed vertical precedences
    and enforce their disjunction only for jobs sharing a private node.
    """
    n = len(p)
    pairs = list(combinations(range(n), 2))
    selected = 2 * n
    on_prem = selected + n * machines
    precedes = on_prem + n
    nvars = precedes + 2 * len(pairs)
    cost = np.zeros(nvars)
    cost[selected:on_prem] = -np.repeat(p, machines)
    lower, upper = np.zeros(nvars), np.ones(nvars)
    lower[:n], upper[:n] = r, np.asarray(end) - p
    upper[n:selected] = wait_budget
    rows = Rows()
    for job in range(n):
        rows.add([(job, 1), (n + job, -1)], -np.inf, r[job])
        rows.add([(selected + job * machines + k, 1) for k in range(machines)]
                 + [(on_prem + job, -1)], 0, 0)
    rows.add([(n + job, 1) for job in range(n)], -np.inf, wait_budget)
    for pair, (i, j) in enumerate(pairs):
        ij, ji = precedes + 2 * pair, precedes + 2 * pair + 1
        rows.add([(i, 1), (j, -1), (ij, big_m)], -np.inf, big_m - p[i])
        rows.add([(j, 1), (i, -1), (ji, big_m)], -np.inf, big_m - p[j])
        for k in range(machines):
            rows.add([(ij, 1), (ji, 1), (selected + i * machines + k, -1),
                      (selected + j * machines + k, -1)], -1, np.inf)
    problem = rows.problem(cost, lower, upper, np.arange(nvars) >= selected)
    return replace(problem, offset=float(sum(p)))


def solve_gurobi_problem(problem, limit):
    import gurobipy as gp
    from gurobipy import GRB

    from fedhpc import formulations

    formulations.configure_env()
    with gp.Model(env=formulations._shared_env) as model:
        model.Params.OutputFlag = 0
        model.Params.Threads = 1
        model.Params.TimeLimit = limit
        model.Params.MIPGap = model.Params.MIPGapAbs = 0.0
        model.Params.IntFeasTol = 1e-9
        kinds = np.where(problem.integer, GRB.INTEGER, GRB.CONTINUOUS)
        x = model.addMVar(problem.n, lb=problem.lb, ub=problem.ub, obj=problem.c, vtype=kinds)
        model.ObjCon = problem.offset
        equal = problem.row_lo == problem.row_hi
        for mask, sense, rhs in ((equal, "=", problem.row_hi),
                                 (~equal & np.isfinite(problem.row_lo), ">", problem.row_lo),
                                 (~equal & np.isfinite(problem.row_hi), "<", problem.row_hi)):
            if mask.any():
                model.addMConstr(problem.A[mask], x, sense, rhs[mask])
        model.optimize()
        if model.Status == GRB.OPTIMAL:
            status = "optimal"
        elif model.Status == GRB.INFEASIBLE:
            status = "infeasible"
        else:
            status = "limit"
        return status, np.asarray(x.X) if model.SolCount else None


def starburst_schedule_cost(p, r, machines, end, wait_budget, point):
    """Rebuild the integer schedule from the artifact's assignments and order."""
    n = len(p)
    selected = np.rint(point[2 * n:2 * n + n * machines]).reshape(n, machines)
    if np.any(selected.sum(axis=1) > 1):
        return None
    wait = 0
    for k in range(machines):
        time = 0
        for j in sorted(np.flatnonzero(selected[:, k]), key=lambda j: point[j]):
            start = max(time, r[j])
            wait += start - r[j]
            time = start + p[j]
        if time > end:
            return None
    if wait > wait_budget:
        return None
    return sum(p[j] for j in range(n) if not selected[j].any())


def cloud_case(seed):
    rng = random.Random(seed)
    n = 12 if seed < 6 else 20
    p = [rng.randint(3, 15) for _ in range(n)]
    r = [rng.randint(0, 8) for _ in range(n)]
    machines = 2 if seed % 2 else 3
    end = horizon(p, r, machines)
    single = fed_instance(p, [1] * n, r, machines, end)
    cloud = replace(single.instance_types[0], id=1, kind="cloud", capacity=None, cost_vm=1.0)
    instance = Instance(jobs=single.jobs, instance_types=[single.instance_types[0], cloud],
                        horizon=end, cost_resolution=1.0)
    instance.build()
    assert all(instance.c[j, 1] == p[j] for j in range(n))
    wait = sum(p) // 3 if seed % 2 else sum(p) // 8
    return instance, p, r, machines, end, wait


def seed_bound(instance, seeds, cap, offset):
    objectives = []
    for assignment in seeds:
        completion = {j: t + instance.p_occ[j, k] for j, (k, t) in assignment.items()}
        f1 = instance.f1_of(completion)
        if cap is None:
            objectives.append(f1 + offset)
        elif f1 <= cap:
            objectives.append(instance.f2_of(assignment))
    return min(objectives, default=math.inf)


def bounded_problem(problem, upper):
    if not math.isfinite(upper):
        return problem
    matrix = sparse.vstack((problem.A, sparse.csr_matrix(problem.c.reshape(1, -1))), format="csr")
    return replace(problem, A=matrix, row_lo=np.r_[problem.row_lo, -np.inf],
                   row_hi=np.r_[problem.row_hi, upper - problem.offset], _csc=None)


def run_case(task):
    suite, case, root, limit, gurobi, reference_library, deferred_handoff = task
    if suite in ("kramer", "handoff"):
        n, m, release = case
        path = inst_path(Path(root), n, m, release, 1)
        p, w, r, m = read_instance(path)
        end = horizon(p, r, m)
        instance = fed_instance(p, w, r, m, end)
        offset, cap = sum(a * b for a, b in zip(w, r)), None
        weights = (1.0, 0.0)
        name = path.stem
    elif suite == "cloud":
        instance, p, r, m, end, wait = cloud_case(case)
        offset, cap = 0.0, sum(p) + wait
        weights = (0.0, 1.0)
        name = f"cloud_{case}"
    else:
        n, objective = case
        instance = real_slice(n, seed=0) if n < 964 else Instance.from_file(TRACE)
        name = f"trace_{n}_{objective}"
        offset, cap = 0.0, None
        weights = (1.0, 0.0) if objective == "turnaround" else (0.0, 1.0)
    seeds = bpc.heuristic_schedules(instance, ea=False)
    if gurobi and suite in ("cloud", "kramer"):
        from fedhpc import formulations

        formulations.configure_env()
    if suite == "trace" and objective == "cost":
        cap = math.ceil(1.01 * seed_bound(instance, seeds, None, 0.0))
    incumbent = seed_bound(instance, seeds, cap, offset)
    runs = [("lpfirst", lp, mip) for lp in ("highs", "fedlp") for mip in ("highs", "fedmip")]
    runs += [("bpc", lp, mip) for lp in ("highs", "fedlp") for mip in ("highs", "fedmip")]
    runs += [("bpc", "fedlp", "off")]
    if suite == "kramer":
        runs += [("kramer_af", "", mip) for mip in ("highs", "fedmip")]
        if gurobi:
            runs += [("kramer_af", "", "gurobi"), ("lpfirst", "fedlp", "gurobi")]
    if suite == "cloud":
        backends = ("highs", "fedmip", "gurobi") if gurobi else ("highs", "fedmip")
        runs += [(model, "", mip) for model in ("starburst_artifact", "starburst_tight")
                 for mip in backends]
        if gurobi:
            runs += [("lpfirst", "fedlp", "gurobi")]
    if suite == "kramer":
        runs.append(("kramer_paper_bp", "highs", "off"))
    if suite == "handoff":
        runs = [("lpfirst", "fedlp", mip) for mip in ("highs", "fedmip")]
        runs += [("pessoa_paper_handoff", "highs", mip) for mip in ("highs", "fedmip")]
    random.Random(name).shuffle(runs)
    rows = []
    for engine, lp, mip in runs:
        stat = {}
        capacity = sum(t.capacity or 0 for t in instance.instance_types)
        row = dict(suite=suite, instance=name, n=len(instance.jobs), machines=capacity, engine=engine,
                   lp=lp, mip=mip, limit_s=limit, turnaround_cap=cap)
        started = time.monotonic()
        try:
            if engine == "lpfirst":
                opts = lpfirst.LPFirstOptions(backend=mip, lp_backend=lp, lp_threads=1,
                    mip_threads=1, lns_sweeps=0, quick_rmp_time=1.0, quick_proof_time=2.0)
                result = lpfirst.solve_lpfirst(instance, *weights, bound1_value=cap,
                    time_limit=limit, options=opts, seed_schedules=seeds, stats=stat)
                if result.assignment:
                    instance.check_schedule(result.assignment)
                    if cap is not None:
                        completion = {j: t + instance.p_occ[j, k] for j, (k, t) in result.assignment.items()}
                        assert instance.f1_of(completion) <= cap + 1e-6
                row.update(status=result.status, objective=result.objective + offset,
                           bound=result.bound + offset, proof=result.how)
            elif engine == "bpc":
                options = bpc.PricingOptions(master=lp, threads=1,
                                             heuristic_backend="highs" if mip == "off" else mip)
                result = bpc.solve_weighted_sum_bpc(instance, *weights, bound1_value=cap,
                    time_limit=limit, pricing=options, seed_schedules=seeds,
                    heuristic_time_limit=0.0 if mip == "off" else 0.5, stats=stat)
                objective = result.f1 if cap is None else result.f2
                if cap is not None and result.assignment:
                    assert result.f1 <= cap + 1e-6
                row.update(status=result.status, objective=None if objective is None else objective + offset)
            elif engine == "kramer_paper_bp":
                native = PricingLibrary(Path(reference_library))
                status, obj = kramer_branch_price(p, w, r, m, end, seeds, native, started + limit, stat)
                row.update(status=status, objective=obj)
            elif engine == "pessoa_paper_handoff":
                problem = predecessor_time(p, w, r, m, end)
                native = PricingLibrary(Path(reference_library))
                status, obj = pessoa_branch_cut_handoff(
                    problem, p, r, m, end, seeds, incumbent, native, started + limit, mip, stat,
                    early_fixing=not deferred_handoff)
                row.update(status=status, objective=obj)
            else:
                problem = (kramer_arc_flow(p, w, r, m, end) if suite == "kramer"
                           else starburst_whole_node(p, r, m, end, wait,
                                                      big_m=end if engine == "starburst_tight" else 1e6))
                problem = bounded_problem(problem, incumbent)
                left = max(0.0, limit - (time.monotonic() - started))
                if mip == "fedmip":
                    result = solve(problem, time_limit=left, verbose=False, gap_rel=0.0, gap_abs=0.0)
                    status, values = result.status, result.x
                    stat["nodes"] = result.nodes
                    row["bound"] = result.bound
                elif mip == "highs":
                    status, values = lp_backend.solve_highs_problem(problem, time_limit=left)
                else:
                    status, values = solve_gurobi_problem(problem, left)
                if values is not None:
                    assert problem.is_feasible(values)
                else:
                    assert status != "optimal"
                obj = None if values is None else problem.objective(values)
                if values is not None and engine.startswith("starburst"):
                    obj = starburst_schedule_cost(p, r, m, end, wait, values)
                    if obj is None:
                        status = "invalid_incumbent"
                row.update(status=status, objective=obj)
        except bpc.BPCTimeLimit as exc:
            row.update(status="limit", objective=exc.objective + offset, bound=exc.bound + offset)
        except Exception as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {exc}")
        row["wall_s"] = time.monotonic() - started
        row["stats"] = stat
        for key in ("objective", "bound"):
            if row.get(key) is not None and not math.isfinite(row[key]):
                row[key] = None
        for key, value in stat.items():
            if isinstance(value, float) and not math.isfinite(value):
                stat[key] = None
        rows.append(row)
    return rows


def pin(cores):
    os.sched_setaffinity(0, {cores.get()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=float, default=6.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--trace", action="store_true", help="run only the FED-HPC trace slices")
    parser.add_argument("--handoff", action="store_true", help="run the predecessor-time handoff study")
    parser.add_argument("--deferred-handoff", action="store_true",
                        help="defer arc fixing until the Pessoa handoff and use parity cuts only")
    parser.add_argument("--cloud", action="store_true", help="run only the Starburst artifact comparison")
    parser.add_argument("--gurobi", action="store_true", help="include Gurobi in the compact model comparisons")
    parser.add_argument("--kramer", action="store_true", help="run only the Kramer comparison")
    parser.add_argument("--reference-library", type=Path, help="compiled reference pricing kernels")
    args = parser.parse_args()
    kramer = [(20, m, r) for m in (2, 5) for r in (0, 2, 4, 6, 8, 9)]
    kramer += [(50, m, r) for m in (2, 5) for r in (0, 4, 9)]
    cases = [("kramer", x) for x in kramer] + [("cloud", x) for x in range(10)]
    if args.smoke:
        cases = [("kramer", kramer[0]), ("cloud", 0)]
    if args.trace:
        cases = [("trace", (n, goal)) for n in (100, 964) for goal in ("turnaround", "cost")]
    if args.handoff:
        cases = [("handoff", x) for x in kramer if x[0] == 20]
    if args.cloud:
        cases = [("cloud", x) for x in range(10)]
    if args.kramer:
        cases = [("kramer", x) for x in kramer]
    if any(suite in ("kramer", "handoff") for suite, _ in cases):
        if args.reference_library is None or not args.reference_library.is_file():
            parser.error("compile scripts/scheduling_reference_pricing.cpp and pass --reference-library")
    tasks = [(suite, case, str(args.archive_root), args.limit, args.gurobi, args.reference_library,
              args.deferred_handoff)
             for suite, case in cases]
    ctx = mp.get_context("spawn")
    cores = ctx.Queue()
    allowed = sorted(os.sched_getaffinity(0))
    physical = {}
    for cpu in allowed:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        siblings = topology.read_text().strip() if topology.exists() else str(cpu)
        physical.setdefault(siblings, cpu)
    workers = min(args.workers, len(physical), len(tasks))
    for core in list(physical.values())[:workers]:
        cores.put(core)
    print(f"FedLP {_fedlp.__file__}\nFedMIP {_fedmip.__file__}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out, ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx, initializer=pin, initargs=(cores,)) as pool:
        for rows in pool.map(run_case, tasks):
            for row in rows:
                out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()
            print(rows[0]["instance"], {r["engine"] + "/" + r["lp"] + "/" + r["mip"]: r["status"]
                                        for r in rows}, flush=True)


if __name__ == "__main__":
    main()
