"""Sparse LP and MIP backends for the scheduling engines.

The interface is the little column generation needs: rows with bounds,
columns added in batches as CSC slices, an LP solve with row duals, and a
MIP solve with a time limit, an objective cutoff, an absolute gap and a
(partial) start. Statuses are normalised to ``"optimal"``, ``"infeasible"``
(also: nothing below the cutoff), ``"limit"`` and ``"other"``.

Sign convention: row duals are those of ``min c x``: a binding ``<=`` row has
a dual ``<= 0``, as Gurobi's ``Pi`` (HiGHS's ``row_dual`` agrees; checked in
``tests/test_lp_backend.py``).
"""
from __future__ import annotations

import math

import numpy as np

INF = math.inf


def make(name: str, threads: int = 0):
    if name == "gurobi":
        return GurobiBackend(threads)
    if name == "highs":
        return HighsBackend(threads)
    if name == "fedlp":
        return FedlpBackend(threads)
    if name == "fedmip":
        return FedmipBackend(threads)
    raise ValueError(f"unknown solver backend {name!r} (gurobi, highs, fedlp, fedmip)")


def available(name: str) -> bool:
    try:
        if name == "gurobi":
            import gurobipy  # noqa: F401
        elif name == "highs":
            import highspy  # noqa: F401
        elif name == "fedlp":
            from .mip._native import _fedlp
            return _fedlp is not None
        elif name == "fedmip":
            from .mip._native import _fedmip
            return _fedmip is not None and hasattr(_fedmip, "solve")
        else:
            return False
    except ImportError:
        return False
    return True


class GurobiBackend:
    """Gurobi, built lazily: rows and columns added before the first solve
    are buffered, then built as one ``addMVar`` and one ``addLConstr`` per
    row (CSC transposed to CSR in NumPy). One ``addVar`` per placement cost
    more than the MIPs themselves on pos_congestion's LNS (28 s of 132 s);
    rows are a few thousand where placements are 10^5. Later additions,
    the column generation's, go in column by column."""

    name = "gurobi"

    def __init__(self, threads: int = 0):
        import gurobipy as gp
        from . import formulations
        self.gp = gp
        from gurobipy import GRB
        self.GRB = GRB
        formulations.configure_env()
        self.m = gp.Model("lpfirst", env=formulations._shared_env)
        self.m.setParam("OutputFlag", 0)
        if threads:
            self.m.setParam("Threads", threads)
        self.rows: list = []
        self.cols: list = []
        self.n_rows = self.n_cols = 0
        self.built = False
        self._rlo: list = []
        self._rhi: list = []
        self._pend: list = []   # buffered (cost, ub, integer, starts, index, value)

    def add_rows(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        start = self.n_rows
        self.n_rows += len(lo)
        if not self.built:
            self._rlo.append(lo), self._rhi.append(hi)
            return np.arange(start, self.n_rows)
        gp, m = self.gp, self.m
        for a, b in zip(lo.tolist(), hi.tolist()):
            self.rows.append(m.addConstr(self._expr_bound(gp.LinExpr(), a, b)))
        m.update()
        return np.arange(start, self.n_rows)

    @staticmethod
    def _expr_bound(e, a: float, b: float):
        if a == b:
            return e == a
        if a == -INF:
            return e <= b
        return e >= a

    def add_cols(self, cost, ub, integer, starts, index, value) -> None:
        n = len(cost)
        if not n:
            return
        self.n_cols += n
        if not self.built:
            self._pend.append((np.asarray(cost, float), np.asarray(ub, float),
                               np.asarray(integer, dtype=bool), np.asarray(starts, dtype=np.int64),
                               np.asarray(index, dtype=np.int64), np.asarray(value, float)))
            return
        gp, GRB, m, rows = self.gp, self.GRB, self.m, self.rows
        cost, ub, integer = cost.tolist(), ub.tolist(), np.asarray(integer).tolist()
        starts, index, value = starts.tolist(), index.tolist(), value.tolist()
        for c in range(len(cost)):
            lo, hi = starts[c], starts[c + 1]
            col = gp.Column(value[lo:hi], [rows[r] for r in index[lo:hi]])
            self.cols.append(m.addVar(obj=cost[c], ub=ub[c],
                                      vtype=GRB.INTEGER if integer[c] else GRB.CONTINUOUS,
                                      column=col))

    def _build(self) -> None:
        if self.built:
            return
        gp, m, GRB = self.gp, self.m, self.GRB
        lo = np.concatenate(self._rlo) if self._rlo else np.zeros(0)
        hi = np.concatenate(self._rhi) if self._rhi else np.zeros(0)
        nr = len(lo)
        if self._pend:
            cost = np.concatenate([c[0] for c in self._pend])
            ub = np.concatenate([c[1] for c in self._pend])
            integer = np.concatenate([c[2] for c in self._pend])
            index = np.concatenate([c[4] for c in self._pend])
            value = np.concatenate([c[5] for c in self._pend])
            nnz = np.concatenate([np.diff(c[3]) for c in self._pend])
        else:
            cost = ub = value = np.zeros(0)
            integer = np.zeros(0, dtype=bool)
            index = nnz = np.zeros(0, dtype=np.int64)
        nc = len(cost)
        if nc:
            x = m.addMVar(nc, lb=0.0, ub=ub, obj=cost,
                          vtype=np.where(integer, GRB.INTEGER, GRB.CONTINUOUS))
            m.update()
            self.cols = x.tolist()
        try:
            import scipy.sparse as sps
        except ImportError:
            sps = None
        if sps is not None and nc and nr:
            # one sparse matrix build, all in C
            eq = lo == hi
            le = ~eq & (lo == -INF)
            sense = np.where(eq, GRB.EQUAL, np.where(le, GRB.LESS_EQUAL, GRB.GREATER_EQUAL))
            rhs = np.where(le, hi, lo)
            A = sps.csc_matrix((value, index, np.r_[0, np.cumsum(nnz)]), shape=(nr, nc)).tocsr()
            self.rows = m.addMConstr(A, x, sense, rhs).tolist()
        else:
            # CSC -> CSR, one LinExpr per row
            col_of = np.repeat(np.arange(nc), nnz)
            order = np.argsort(index, kind="stable")
            rcols, rvals = col_of[order].tolist(), value[order].tolist()
            rptr = np.r_[0, np.cumsum(np.bincount(index, minlength=nr))].tolist()
            cols = self.cols
            for r, (a, b) in enumerate(zip(lo.tolist(), hi.tolist())):
                p, q = rptr[r], rptr[r + 1]
                e = gp.LinExpr(rvals[p:q], [cols[j] for j in rcols[p:q]])
                self.rows.append(m.addLConstr(self._expr_bound(e, a, b)))
        m.update()
        self.built = True
        self._rlo = self._rhi = self._pend = None

    def change_costs(self, idx: np.ndarray, cost: np.ndarray) -> None:
        if not self.built:
            # the buffered columns, in order
            flat = np.concatenate([c[0] for c in self._pend])
            flat[np.asarray(idx)] = cost
            k = 0
            for c in self._pend:
                n = len(c[0])
                c[0][:] = flat[k:k + n]
                k += n
            return
        self.m.setAttr("Obj", [self.cols[i] for i in np.asarray(idx).tolist()],
                       np.asarray(cost, float).tolist())

    def solve_lp(self) -> str:
        self._build()
        self.m.optimize()
        return "optimal" if self.m.Status == self.GRB.OPTIMAL else "other"

    def solve_mip(self, *, time_limit, cutoff, gap_abs, int_tol=1e-9, focus=0,
                  start: dict[int, float] | None = None) -> str:
        self._build()
        m, GRB = self.m, self.GRB
        m.setParam("TimeLimit", max(0.0, time_limit))
        if math.isfinite(cutoff):
            m.setParam("Cutoff", cutoff)
        m.setParam("MIPGap", 0.0)
        m.setParam("MIPGapAbs", gap_abs)
        m.setParam("IntFeasTol", int_tol)
        if focus:
            m.setParam("MIPFocus", focus)
        if start:
            m.setAttr("Start", [self.cols[c] for c in start], list(start.values()))
        m.optimize()
        if m.Status in (GRB.CUTOFF, GRB.INFEASIBLE) or (m.Status == GRB.OPTIMAL and m.SolCount == 0):
            return "infeasible"
        if m.Status == GRB.OPTIMAL:
            return "optimal"
        return "limit"

    def has_solution(self) -> bool:
        return self.built and self.m.SolCount > 0

    def objective(self) -> float:
        return self.m.ObjVal

    def col_values(self) -> np.ndarray:
        return np.array(self.m.getAttr("X", self.cols)) if self.cols else np.zeros(0)

    def row_duals(self) -> np.ndarray:
        return np.array(self.m.getAttr("Pi", self.rows)) if self.rows else np.zeros(0)

    def write(self, path: str) -> None:
        self._build()
        self.m.write(path)


class HighsBackend:
    name = "highs"

    def __init__(self, threads: int = 0):
        import highspy
        self.hs = highspy
        h = self.h = highspy.Highs()
        self.threads = int(threads)
        h.setOptionValue("output_flag", False)
        if self.threads:
            h.setOptionValue("threads", self.threads)
        self.n_rows = 0
        self.n_cols = 0
        self.integer = False

    def add_rows(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        n = len(lo)
        lo = np.where(np.isfinite(lo), lo, -self.hs.kHighsInf).astype(float)
        hi = np.where(np.isfinite(hi), hi, self.hs.kHighsInf).astype(float)
        self.h.addRows(n, lo, hi, 0, np.zeros(n, dtype=np.int32), np.zeros(0, dtype=np.int32),
                       np.zeros(0))
        start = self.n_rows
        self.n_rows += n
        return np.arange(start, self.n_rows)

    def add_cols(self, cost, ub, integer, starts, index, value) -> None:
        n = len(cost)
        if not n:
            return
        self.h.addCols(n, np.asarray(cost, float), np.zeros(n), np.asarray(ub, float),
                       int(starts[-1]), np.asarray(starts[:-1], dtype=np.int32),
                       np.asarray(index, dtype=np.int32), np.asarray(value, float))
        integer = np.asarray(integer, dtype=bool)
        if integer.any():
            idx = (self.n_cols + np.nonzero(integer)[0]).astype(np.int32)
            kinds = np.array([self.hs.HighsVarType.kInteger] * len(idx))
            self.h.changeColsIntegrality(len(idx), idx, kinds)
            self.integer = True
        self.n_cols += n

    def change_costs(self, idx: np.ndarray, cost: np.ndarray) -> None:
        self.h.changeColsCost(len(idx), np.asarray(idx, dtype=np.int32), np.asarray(cost, float))

    def _status(self) -> str:
        S = self.hs.HighsModelStatus
        st = self.h.getModelStatus()
        if st == S.kOptimal:
            return "optimal"
        if st in (S.kInfeasible, S.kObjectiveBound, S.kObjectiveTarget):
            return "infeasible"
        if st in (S.kTimeLimit, S.kIterationLimit, S.kSolutionLimit, S.kInterrupt):
            return "limit"
        return "other"

    def run(self) -> None:
        status = self.h.run()
        reset = getattr(self.h, "resetThreadScheduler", None)
        if (self.threads and reset is not None and status == self.hs.HighsStatus.kError
                and self.h.getModelStatus() == self.hs.HighsModelStatus.kNotset):
            # A previous solver on this thread can have initialized HiGHS
            # with a different worker count, even if it has been disposed.
            reset(True)
            self.h.run()

    def solve_lp(self) -> str:
        self.h.setOptionValue("solver", "simplex")
        self.run()
        st = self._status()
        if st != "optimal" and self.h.getModelStatus() in (
                self.hs.HighsModelStatus.kNotset, self.hs.HighsModelStatus.kSolveError,
                self.hs.HighsModelStatus.kUnknown):
            # A warm-started run on a badly scaled master (big-M artificials
            # next to costs scaled to 1e4 per unit) sometimes ends in kError;
            # from scratch it solves (B_fedhpc_n100_lE_iH, f2 at f1_T).
            self.h.clearSolver()
            self.run()
            st = self._status()
        self.last_status = self.h.modelStatusToString(self.h.getModelStatus())
        return "optimal" if st == "optimal" else "other"

    def solve_mip(self, *, time_limit, cutoff, gap_abs, int_tol=1e-9, focus=0,
                  start: dict[int, float] | None = None) -> str:
        h = self.h
        h.setOptionValue("time_limit", float(max(0.0, time_limit)))
        h.setOptionValue("mip_rel_gap", 0.0)
        h.setOptionValue("mip_abs_gap", float(gap_abs))
        # HiGHS's integrality tolerance floor is looser than Gurobi's; the
        # caller re-checks every schedule it extracts.
        h.setOptionValue("mip_feasibility_tolerance", float(max(int_tol, 1e-7)))
        if math.isfinite(cutoff):
            h.setOptionValue("objective_bound", float(cutoff))
        if start:
            idx = np.array(sorted(start), dtype=np.int32)
            val = np.array([start[i] for i in idx.tolist()], dtype=float)
            try:
                h.setSolution(len(idx), idx, val)      # sparse start (HiGHS >= 1.8)
            except TypeError:
                pass
        self.run()
        st = self._status()
        if st == "optimal" and not self.has_solution():
            return "infeasible"
        return st

    def has_solution(self) -> bool:
        info = self.h.getInfo()
        return bool(info.primal_solution_status == 2) or (
            self.integer and info.mip_node_count >= 0 and info.primal_solution_status != 0)

    def objective(self) -> float:
        return self.h.getInfo().objective_function_value

    def col_values(self) -> np.ndarray:
        return np.asarray(self.h.getSolution().col_value, dtype=float)

    def row_duals(self) -> np.ndarray:
        return np.asarray(self.h.getSolution().row_dual, dtype=float)

    def write(self, path: str) -> None:
        self.h.writeModel(path)


# Options applied to every fedlp solver (e.g. {"factor": 3}); see _fedlp.Options.
FEDLP_OPTIONS: dict = {}


class FedlpBackend:
    """fedlp (:mod:`fedhpc._fedlp`), LPs only: the column generation master.
    Rows are buffered until the first column batch builds the solver (fedlp
    fixes its rows at construction); MIPs stay on another backend."""

    name = "fedlp"

    def __init__(self, threads: int = 0):
        from .mip._native import _fedlp

        if _fedlp is None:
            raise ImportError("the _fedlp extension is not built")
        self._fedlp = _fedlp
        self.lp = None
        self._sense: list[str] = []
        self._rhs: list[float] = []
        self.n_cols = 0
        self._status = None

    def add_rows(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        if self.lp is not None:
            raise NotImplementedError("fedlp takes no rows after its first columns")
        start = len(self._rhs)
        for a, b in zip(np.asarray(lo, float).tolist(), np.asarray(hi, float).tolist()):
            if a == b:
                self._sense.append("="), self._rhs.append(a)
            elif a == -INF:
                self._sense.append("<"), self._rhs.append(b)
            elif b == INF:
                self._sense.append(">"), self._rhs.append(a)
            else:
                raise NotImplementedError("fedlp has no ranged rows")
        return np.arange(start, len(self._rhs))

    def _ensure(self) -> None:
        if self.lp is None:
            self.lp = self._fedlp.Solver(self._sense, self._rhs)
            for k, v in FEDLP_OPTIONS.items():
                setattr(self.lp.options, k, v)

    def add_cols(self, cost, ub, integer, starts, index, value) -> None:
        n = len(cost)
        if not n:
            return
        if np.any(np.asarray(integer, dtype=bool)):
            raise NotImplementedError("fedlp solves LPs only")
        self._ensure()
        self.lp.add_columns(np.asarray(cost, float), np.zeros(n), np.asarray(ub, float),
                            np.asarray(starts, dtype=np.int32), np.asarray(index, dtype=np.int32),
                            np.asarray(value, float))
        self.n_cols += n

    def change_costs(self, idx: np.ndarray, cost: np.ndarray) -> None:
        self._ensure()
        self.lp.set_costs(np.asarray(idx).tolist(), np.asarray(cost, float).tolist())

    def crash_hint(self, cols) -> None:
        """Columns to start the basis from (a feasible solution's)."""
        self._ensure()
        self.lp.set_crash_hint([int(c) for c in cols])

    def solve_lp(self) -> str:
        self._ensure()
        st = self.lp.solve()
        self._status = st
        return "optimal" if st == int(self._fedlp.Status.OPTIMAL) else "other"

    def solve_mip(self, **kw) -> str:
        raise NotImplementedError("fedlp solves LPs only")

    def has_solution(self) -> bool:
        return self._status == int(self._fedlp.Status.OPTIMAL)

    def objective(self) -> float:
        return self.lp.objective

    def col_values(self) -> np.ndarray:
        return self.lp.x() if self.lp is not None else np.zeros(0)

    def row_duals(self) -> np.ndarray:
        return self.lp.duals() if self.lp is not None else np.zeros(0)

    def write(self, path: str) -> None:
        raise NotImplementedError


class FedmipBackend(FedlpBackend):
    """Collect the integer master in its LP's sparse format.

    The native Python interface accepts neither a MIP start nor a focus
    setting. The objective cutoff is an explicit row of the exported model.
    """

    name = "fedmip"

    def __init__(self, threads: int = 0):
        super().__init__(threads)
        self.threads = threads or 1
        self._integrality = []
        self._result = None

    def add_cols(self, cost, ub, integer, starts, index, value) -> None:
        super().add_cols(cost, ub, np.zeros(len(cost), dtype=bool), starts, index, value)
        self._integrality.append(np.asarray(integer, dtype=bool))

    def solve_lp(self):
        raise NotImplementedError("choose FedLP or HiGHS for the LP master")

    def solve_mip(self, *, time_limit, cutoff, gap_abs, int_tol=1e-9, focus=0, start=None):
        self._ensure()
        integer = np.concatenate(self._integrality) if self._integrality else np.zeros(0, bool)
        problem = mip_from_lp(self.lp, integer, cutoff=cutoff)
        from .mip import solve

        self._result = solve(problem, time_limit=max(0.0, time_limit), verbose=False,
                             gap_rel=0.0, gap_abs=gap_abs, threads=self.threads)
        if self._result.x is not None and not problem.is_feasible(self._result.x):
            self._result = None
            return "limit"
        if self._result.status == "infeasible":
            return "infeasible"
        return "optimal" if self._result.status == "optimal" and self.has_solution() else "limit"

    def has_solution(self) -> bool:
        return self._result is not None and self._result.x is not None

    def objective(self) -> float:
        return self._result.objective

    def col_values(self) -> np.ndarray:
        return self._result.x


class HighsPathLP:
    """HiGHS implementation of the sparse LP interface used by path pricing."""

    def __init__(self, sense, rhs):
        self.backend = HighsBackend(1)
        rhs = np.asarray(rhs, dtype=float)
        self.backend.add_rows(np.where(np.asarray(sense) == "<", -INF, rhs), rhs)
        self.h = self.backend.h

    def add_column(self, cost, lb, ub, index, value):
        return self.add_columns([cost], [lb], [ub], [0, len(index)], index, value)

    def add_columns(self, cost, lb, ub, start, index, value):
        first = self.backend.n_cols
        self.backend.add_cols(cost, ub, np.zeros(len(cost), dtype=bool), start, index, value)
        for i in np.flatnonzero(lb):
            self.set_bounds(first + int(i), lb[i], ub[i])
        return first

    def set_bounds(self, col, lo, hi):
        self.h.changeColBounds(col, lo, hi)

    def remove_columns(self, cols):
        # Keep IDs stable for the other paths still held by the master.
        for col in cols:
            self.set_bounds(col, 0.0, 0.0)

    def export_model(self):
        self.h.ensureColwise()
        lp = self.h.getLp()
        a = lp.a_matrix_
        return dict(row_lo=lp.row_lower_, row_hi=lp.row_upper_, obj=lp.col_cost_,
                    lb=lp.col_lower_, ub=lp.col_upper_, start=a.start_, idx=a.index_,
                    val=a.value_, alive=np.ones(lp.num_col_, dtype=bool))

    def solve(self):
        self.backend.solve_lp()
        status = self.backend._status()
        if status == "other":
            # Some big-M path masters fail after HiGHS presolve/postsolve.
            # Retry the same LP from a cold basis with presolve disabled.
            self.h.clearSolver()
            self.h.setOptionValue("presolve", "off")
            self.backend.run()
            status = self.backend._status()
            self.backend.last_status = self.h.modelStatusToString(self.h.getModelStatus())
        return status

    @property
    def objective(self):
        return self.backend.objective()

    def x(self):
        return self.backend.col_values()

    def duals(self):
        return self.backend.row_duals()

    def reduced_costs(self):
        return np.asarray(self.h.getSolution().col_dual)

    def basic_columns(self):
        return np.asarray(self.h.getBasis().col_status) == self.backend.hs.HighsBasisStatus.kBasic

    def iterations(self):
        return self.h.getInfo().simplex_iteration_count


def mip_from_lp(lp, integer=None, *, cutoff=INF, fixed_zero=()):
    """Convert a sparse LP master to a MIP without changing the LP."""
    from scipy import sparse

    from .mip import MipProblem

    data = lp.export_model()
    cost = np.asarray(data["obj"], dtype=float)
    lo, hi = np.asarray(data["row_lo"]), np.asarray(data["row_hi"])
    matrix = sparse.csc_matrix((data["val"], data["idx"], data["start"]),
                               shape=(len(lo), len(cost)))
    lb, ub = np.array(data["lb"], copy=True), np.array(data["ub"], copy=True)
    dead = ~np.asarray(data["alive"], dtype=bool)
    lb[dead] = ub[dead] = 0.0
    fixed_zero = list(fixed_zero)
    ub[fixed_zero] = 0.0
    if integer is None:
        integer = np.ones(len(cost), dtype=bool)
        integer[fixed_zero] = False
    if math.isfinite(cutoff):
        matrix = sparse.vstack((matrix, sparse.csr_matrix(cost.reshape(1, -1))), format="csr")
        lo, hi = np.r_[lo, -INF], np.r_[hi, cutoff]
    return MipProblem(matrix, lo, hi, lb, ub, cost, integer)


def highs_problem_backend(problem, threads=1):
    """Load a sparse model already assembled in native model format."""
    backend = HighsBackend(threads)
    backend.add_rows(problem.row_lo, problem.row_hi)
    matrix = problem.csc
    backend.add_cols(problem.c, problem.ub, problem.integer, matrix.indptr,
                     matrix.indices, matrix.data)
    idx = np.flatnonzero(problem.lb).astype(np.int32)
    if len(idx):
        backend.h.changeColsBounds(len(idx), idx, problem.lb[idx], problem.ub[idx])
    return backend


def solve_highs_problem(problem, *, time_limit, threads=1, gap_abs=0.0):
    """Solve a sparse MIP already assembled in native model format."""
    backend = highs_problem_backend(problem, threads)
    status = backend.solve_mip(time_limit=time_limit, cutoff=INF, gap_abs=gap_abs)
    values = backend.col_values() if backend.has_solution() else None
    if values is not None and not problem.is_feasible(values):
        return "limit", None
    return status, values
