"""Independent reference algorithms for the matched scheduling benchmark."""
from __future__ import annotations

import ctypes
from dataclasses import replace
import heapq
import time

import numpy as np
from numpy.ctypeslib import ndpointer
from scipy import sparse

from bench_prjwc import normal_pattern_graph
from fedhpc import lp_backend
from fedhpc.mip import MipProblem, solve


class PricingLibrary:
    def __init__(self, filename):
        native = ctypes.CDLL(str(filename.resolve()))
        idx = ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
        val = ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        flag = ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS")
        integer = ctypes.c_int
        native.kramer_price.argtypes = [integer, integer, idx, idx, idx, idx, val, idx, idx,
                                        ctypes.c_bool, idx, ctypes.POINTER(integer)]
        native.predecessor_price.argtypes = [integer, integer, integer, idx, idx, val, flag,
                                             val, val, idx, ctypes.POINTER(integer)]
        native.kramer_price.restype = native.predecessor_price.restype = ctypes.c_double
        self.kramer = native.kramer_price
        self.predecessor = native.predecessor_price


def machine_orders(seeds, p, releases, machines):
    """Color the common seed on the identical machines and left shift it."""
    for schedule in seeds:
        queue = [(0, m) for m in range(machines)]
        heapq.heapify(queue)
        sequences = [[] for _ in queue]
        for j, (_, start) in sorted(schedule.items(), key=lambda item: item[1][1]):
            free, m = heapq.heappop(queue)
            if free > start:
                raise ValueError("common seed exceeds identical-machine capacity")
            sequences[m].append(j)
            heapq.heappush(queue, (start + p[j], m))
        paths = []
        for sequence in sequences:
            path, current = [], 0
            for j in sequence:
                start = max(current, releases[j])
                current = start + p[j]
                path.append((j, start))
            paths.append(tuple(path))
        yield paths


def kramer_branch_price(p, w, releases, machines, horizon, seeds, native, deadline, stats):
    """Kramer H_elem/LC2l, set covering, and best-bound completion branching."""
    n, root = len(p), min(releases)
    if n > 64:
        raise ValueError("the elementary pricing heuristic supports up to 64 jobs")
    _, arcs, loss = normal_pattern_graph(p, releases, horizon)
    start, end, job = np.asarray(arcs, dtype=np.int32).T.copy()
    first = np.searchsorted(start, np.arange(horizon + 2)).astype(np.int32)
    idle = np.full(horizon + 1, -1, dtype=np.int32)
    for q, t in loss:
        idle[q] = t
    cost = np.asarray(w, dtype=float)[job] * end
    seed_orders = list(machine_orders(seeds, p, releases, machines))
    columns = {path for paths in seed_orders for path in paths}
    incumbent = min(sum(w[j] * (t + p[j]) for path in paths for j, t in path)
                    for paths in seed_orders)
    lo = np.asarray(releases, dtype=np.int32)
    hi = horizon - np.asarray(p, dtype=np.int32)
    queue, serial = [(0.0, 0, lo, hi, columns)], 0
    stats.update(nodes=0, heuristic_pricing=0, exact_pricing=0)
    path_buffer = np.empty(horizon + 1, dtype=np.int32)

    while queue:
        lower, _, lo, hi, incoming = heapq.heappop(queue)
        if lower > incumbent - 1 + 1e-7:
            continue
        if time.monotonic() >= deadline:
            return "limit", incumbent
        stats["nodes"] += 1
        master = lp_backend.HighsBackend(1)
        master.add_rows(np.r_[np.ones(n), -np.inf], np.r_[np.full(n, np.inf), machines])
        master.add_cols(np.full(n, incumbent + 1.0), np.ones(n), np.zeros(n, bool),
                        np.arange(n + 1), np.arange(n), np.ones(n))
        pool = []

        def add(path):
            indices, counts = np.unique([j for j, _ in path], return_counts=True)
            price = sum(w[j] * (t + p[j]) for j, t in path)
            master.add_cols([price], [np.inf], [False], [0, len(indices) + 1],
                            np.r_[indices, n], np.r_[counts, 1.0])
            pool.append(path)

        for path in sorted(incoming):
            if path and all(lo[j] <= t <= hi[j] for j, t in path):
                add(path)
        heuristic = True
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "limit", incumbent
            master.h.setOptionValue("time_limit", remaining)
            if master.solve_lp() != "optimal":
                return "limit", incumbent
            dual = master.row_duals()
            length = ctypes.c_int()
            reduced = native.kramer(root, horizon, first, end, job, idle, cost - dual[job],
                                    lo, hi, heuristic, path_buffer, ctypes.byref(length)) - dual[n]
            stats["heuristic_pricing" if heuristic else "exact_pricing"] += 1
            if reduced >= -1e-7:
                if heuristic:
                    heuristic = False
                    continue
                break
            path = tuple((int(job[a]), int(start[a])) for a in path_buffer[:length.value][::-1])
            if not path or path in pool:
                return "limit", incumbent
            add(path)

        bound = master.objective() + machines * min(0.0, reduced)
        if bound > incumbent - 1 + 1e-7:
            continue
        solution = master.col_values()
        support = [set() for _ in p]
        for path, value in zip(pool, solution[n:]):
            if value > 1e-8:
                for j, t in path:
                    support[j].add(t)
        if max(map(len, support)) <= 1:
            if sum(solution[:n]) > 1e-7 or not all(support):
                return "limit", incumbent
            starts = [next(iter(times)) for times in support]
            load = np.zeros(horizon + 1)
            for j, t in enumerate(starts):
                load[t] += 1
                load[t + p[j]] -= 1
            if np.cumsum(load).max() > machines:
                return "limit", incumbent
            incumbent = min(incumbent, sum(w[j] * (starts[j] + p[j]) for j in range(n)))
            continue
        j = max((j for j in range(n) if len(support[j]) >= 2),
                key=lambda j: max(support[j]) - min(support[j]))
        mid = (max(support[j]) + min(support[j])) // 2
        late, early = lo.copy(), hi.copy()
        late[j], early[j] = mid + 1, mid
        paths = set(pool)
        serial += 1
        heapq.heappush(queue, (bound, serial, late, hi, paths))
        serial += 1
        heapq.heappush(queue, (bound, serial, lo, early, paths))
    return "optimal", incumbent


class ArcTimeGraph:
    """Time-ordered predecessor graph and its equivalent arc-time matrix."""

    def __init__(self, problem, p, releases, horizon):
        self.n = n = len(p)
        nodes, _, _ = normal_pattern_graph(p, releases, horizon)
        count = len(nodes)
        self.times = times = {t: i for i, t in enumerate(nodes)}
        self.sink = sink = (n + 1) * count
        self.source = times[min(releases)] * (n + 1) + n
        remap = np.r_[(np.arange(sink) % count) * (n + 1) + np.arange(sink) // count, sink]
        a = problem.A.tocoo()
        start, end, job = (np.full(problem.n, -1, dtype=np.int32) for _ in range(3))
        coverage = a.row < n
        job[a.col[coverage]] = a.row[coverage]
        outgoing = (a.row >= n) & (a.data > 0)
        incoming = (a.row >= n) & (a.data < 0)
        start[a.col[outgoing]] = remap[a.row[outgoing] - n]
        end[a.col[incoming]] = remap[a.row[incoming] - n]
        order = np.argsort(start, kind="stable")
        self.start, self.end, self.job = start[order], end[order], job[order]
        self.first = np.searchsorted(self.start, np.arange(sink + 2)).astype(np.int32)
        self.work = np.r_[np.asarray(p), 0][self.job]
        self.begin = np.asarray(nodes + [horizon])[self.start // (n + 1)]
        self.finish = np.asarray(nodes + [horizon])[self.end // (n + 1)]
        self.prev = self.start % (n + 1)
        self.next = np.where(self.end == sink, n, self.end % (n + 1))
        assert np.all(self.end > self.start)
        # A non-dummy predecessor can occur at most once in any integer
        # solution because its job is covered exactly once. Its waiting arcs
        # can therefore be included as binary variables in the rounded cuts.
        binary = problem.integer[order] | (self.prev < n)
        ub = np.where(binary, 1.0, problem.ub[order])
        self.problem = MipProblem(problem.A[:, order], problem.row_lo, problem.row_hi,
                                  problem.lb[order], ub, problem.c[order], binary)
        self.lookup = {(int(v), int(j)): i for i, (v, j) in enumerate(zip(self.start, self.job))}

    def arc_path(self, sequence):
        v = self.source
        path = []
        for job, start in sequence:
            while v // (self.n + 1) < self.times[start]:
                a = self.lookup[v, -1]
                path.append(a)
                v = int(self.end[a])
            a = self.lookup[v, job]
            path.append(a)
            v = int(self.end[a])
        while v != self.sink:
            a = self.lookup[v, -1]
            path.append(a)
            v = int(self.end[a])
        return tuple(path)

    def capacity_cuts(self, x, duration, rounded=True):
        """Separate rounded and parity cuts from the extended capacity balance."""
        # Pairs with the most fractional traffic are natural candidate sets.
        flows = np.zeros((self.n, self.n))
        internal = (self.prev < self.n) & (self.job >= 0)
        np.add.at(flows, (self.prev[internal], self.job[internal]), x[internal])
        pairs = np.triu(flows + flows.T, 1)
        pairs = [np.unravel_index(k, pairs.shape) for k in np.argsort(pairs.ravel())[-16:]
                 if pairs.ravel()[k] > 1e-8]
        candidates = [(j,) for j in range(self.n)] + pairs
        for jobs in candidates:
            group = np.zeros(self.n + 1, dtype=bool)
            group[list(jobs)] = True
            coefficients = (self.begin * group[self.prev] - self.finish * group[self.next]
                            + self.work * group[self.job])
            workload = sum(duration[j] for j in jobs)
            for direction in ((-1, 1) if rounded else ()):
                signed = direction * coefficients
                for divisor in (2, 3, 5):
                    rhs = direction * workload // divisor
                    coefficients_divided = signed // divisor
                    if float(np.dot(coefficients_divided, x)) > rhs + 1e-6:
                        ids = np.flatnonzero(coefficients_divided)
                        yield ids, coefficients_divided[ids], rhs, (tuple(jobs), direction, divisor)
            odd = np.flatnonzero(coefficients % 2)
            if not len(odd):
                continue
            assert self.problem.integer[odd].all()
            choose = x[odd] > 0.5
            if int(choose.sum()) % 2 == workload % 2:
                i = np.argmin(np.abs(x[odd] - 0.5))
                choose[i] = not choose[i]
            signs = np.where(choose, 1.0, -1.0)
            rhs = int(choose.sum()) - 1
            if signs @ x[odd] > rhs + 1e-6:
                yield odd, signs, rhs, (tuple(jobs), tuple(odd[choose]))


def pessoa_branch_cut_handoff(problem, p, releases, machines, horizon, seeds, incumbent,
                             native, deadline, mip, stats, *, early_fixing=True):
    """Pessoa root column generation, path fixing, rounded ECCs, and MIP handoff."""
    graph = ArcTimeGraph(problem, p, releases, horizon)
    stats.update(original_cols=problem.n, pricing_calls=0, misprices=0, capacity_cuts=0,
                 root_fixed=0)
    pool = {graph.arc_path(path) for paths in machine_orders(seeds, p, releases, machines)
            for path in paths}
    pool.add(graph.arc_path(()))
    forward = np.empty(graph.sink + 1)
    backward = np.empty_like(forward)
    output = np.empty(graph.sink + 1, dtype=np.int32)
    blocked = np.zeros(problem.n, np.uint8)
    best_bound = -np.inf
    cuts, signatures = [], set()
    for round_number in range(6):
        master = lp_backend.HighsBackend(1)
        rhs = np.r_[np.ones(graph.n), machines, [c[2] for c in cuts]]
        master.add_rows(np.r_[rhs[:graph.n + 1], np.full(len(cuts), -np.inf)], rhs)
        master.add_cols(np.full(graph.n, incumbent + 1), np.ones(graph.n),
                        np.zeros(graph.n, bool), np.arange(graph.n + 1),
                        np.arange(graph.n), np.ones(graph.n))
        cut_matrix = sparse.csr_matrix((0, problem.n))
        if cuts:
            cut_matrix = sparse.vstack([
                sparse.csr_matrix((coef, (np.zeros(len(ids), int), ids)), shape=(1, problem.n))
                for ids, coef, _ in cuts
            ], format="csr")
        paths = []

        def add(path):
            jobs = graph.job[list(path)]
            indices, counts = np.unique(jobs[jobs >= 0], return_counts=True)
            cut_coefs = np.asarray(cut_matrix[:, list(path)].sum(axis=1)).ravel()
            master.add_cols([graph.problem.c[list(path)].sum()], [np.inf], [False],
                            [0, len(indices) + 1 + len(cuts)],
                            np.r_[indices, np.arange(graph.n, len(rhs))],
                            np.r_[counts, 1.0, cut_coefs])
            paths.append(path)

        for path in sorted(pool):
            if not blocked[list(path)].any():
                add(path)
        closed = set()
        center, center_bound = None, -np.inf
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "limit", incumbent
            master.h.setOptionValue("time_limit", remaining)
            if master.solve_lp() != "optimal":
                return "limit", incumbent
            dual = master.row_duals()
            rm = master.objective()

            def price(pi):
                reduced = (graph.problem.c - np.r_[pi[:graph.n], 0.0][graph.job]
                           - cut_matrix.T @ pi[graph.n + 1:])
                length = ctypes.c_int()
                shortest = native.predecessor(
                    graph.sink + 1, graph.source, graph.sink, graph.first, graph.end,
                    np.ascontiguousarray(reduced), blocked, forward, backward, output,
                    ctypes.byref(length))
                stats["pricing_calls"] += 1
                constant = float(np.r_[rhs[:graph.n], 0.0, rhs[graph.n + 1:]] @ pi)
                bound = constant + machines * shortest
                path = tuple(output[:length.value][::-1].tolist())
                return shortest - pi[graph.n], bound, path, reduced, shortest, constant

            if center is None or rm - center_bound < 5e-4:
                trial = dual
            else:
                alpha = (0.1 * (incumbent - center_bound) / (rm - center_bound)
                         if rm > incumbent else 0.1)
                trial = center + alpha * (dual - center)
            reduced_cost, bound, path, cost, shortest, constant = price(trial)
            if bound > center_bound:
                center, center_bound = trial, bound
            if bound > incumbent - 1 + 1e-7:
                stats["root_bound"] = min(bound, incumbent)
                return "optimal", incumbent
            if bound > best_bound + 1e-7:
                best_bound = bound
                stats["root_bound"] = best_bound
                if early_fixing:
                    through = forward[graph.start] + cost + backward[graph.end]
                    eliminated = ((blocked == 0)
                                  & (constant + (machines - 1) * shortest + through > incumbent - 1 + 1e-7))
                    if eliminated.any():
                        blocked[eliminated] = 1
                        stats["root_fixed"] += int(eliminated.sum())
                        for i, active_path in enumerate(paths):
                            if i not in closed and blocked[list(active_path)].any():
                                master.h.changeColBounds(graph.n + i, 0.0, 0.0)
                                closed.add(i)
                        continue
            jobs = graph.job[list(path)]
            raw = (graph.problem.c[list(path)].sum() - dual[jobs[jobs >= 0]].sum()
                   - dual[graph.n] - dual[graph.n + 1:] @
                   np.asarray(cut_matrix[:, list(path)].sum(axis=1)).ravel())
            if raw >= -1e-7 and trial is not dual:
                stats["misprices"] += 1
                if bound >= rm - 5e-4 or bound < center_bound + 1e-12 and center is not trial:
                    reduced_cost, bound, path, cost, shortest, constant = price(dual)
                    trial = dual
                else:
                    continue
            if trial is dual and reduced_cost >= -1e-7:
                break
            if path in pool:
                return "limit", incumbent
            pool.add(path)
            add(path)

        # Exact forward/backward arc bounds from the converged master.
        through = forward[graph.start] + cost + backward[graph.end]
        keep = ((blocked == 0)
                & (constant + (machines - 1) * shortest + through <= incumbent - 1 + 1e-7))
        if round_number == 5:
            break
        x = np.zeros(problem.n)
        for path, value in zip(paths, master.col_values()[graph.n:]):
            np.add.at(x, list(path), value)
        new = []
        for ids, coef, cap, signature in graph.capacity_cuts(x, p, rounded=early_fixing):
            if signature not in signatures:
                signatures.add(signature)
                new.append((ids, coef, cap))
        if not new:
            break
        cuts.extend(new)
        stats["capacity_cuts"] += len(new)

    arc = graph.problem
    caps = np.asarray([c[2] for c in cuts])
    reduced_problem = MipProblem(
        sparse.vstack((arc.A[:, keep], cut_matrix[:, keep]), format="csr"),
        np.r_[arc.row_lo, np.full(len(cuts), -np.inf)], np.r_[arc.row_hi, caps],
        arc.lb[keep], arc.ub[keep], arc.c[keep], arc.integer[keep])
    stats["remaining_cols"] = int(keep.sum())
    left = max(0.0, deadline - time.monotonic())
    if left <= 0:
        return "limit", incumbent
    if mip == "highs":
        status, values = lp_backend.solve_highs_problem(reduced_problem, time_limit=left)
    else:
        result = solve(reduced_problem, time_limit=left, verbose=False, gap_rel=0.0, gap_abs=0.0)
        status, values = result.status, result.x
    if status == "infeasible":
        return "optimal", incumbent
    if values is None:
        return "limit", incumbent
    assert reduced_problem.is_feasible(values)
    return status, min(incumbent, reduced_problem.objective(values))
