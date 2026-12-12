"""Branch-and-cut over fedlp: the options and the result of a solve, which
runs in C++ (``_fedmip.solve``, ``src/fedhpc/_ext/mip/solver.hpp``).

    presolve -> root propagation -> root LP -> cut rounds -> root heuristics
    -> branch and bound (best bound, with plunging) -> postsolve

Root. The LP is solved; then up to ``cut_rounds`` rounds separate Gomory
mixed-integer, cover, c-MIR, zero-half and clique cuts, the pool keeps the
efficacious and non-parallel ones, they are appended to the LP (fedlp keeps
the basis; the dual simplex re-solves) and the loop stops when the bound
stalls. All root cuts are global: they hold for the whole tree.

Tree. A node is its path of branching bounds; activating one rebuilds its
domain from the root bounds, propagates it, installs it in the LP and, when
it is not the child of the node just solved, restores its parent's basis.
Nodes are taken by best bound, except that after branching the solver
plunges into a child while that child's bound stays within ``plunge_gap`` of
the best one. Branching is reliability branching (pseudocosts, strong
branching on unreliable candidates), or on a job's start time
(``time_branching``).

Primal side. Feasibility Jump, fix-and-propagate, root dives, the
feasibility pump, list scheduling on scheduling structure, RENS and RINS
(sub-MIPs), node dives and a user callback. A candidate is accepted only if
it is feasible for the presolved problem.

The Python modules of this package (presolve, propagate, lp, cuts,
cliques, heuristics, scheduling, reformulate) are the references the C++
ports are tested against (tests/test_mip_cpp_components.py); the solve
itself has no Python path since round 11 (CPP_PLAN.md).

Statuses: optimal (gap closed), infeasible, unbounded (presolve or root LP),
time_limit, node_limit.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, fields, make_dataclass

import numpy as np

from ._native import _fedmip, model
from .problem import MipProblem


# MipOptions: the numeric and boolean options come from the C++ table
# (src/fedhpc/_ext/mip/options.def, documented there; _fedmip.option_table()
# exports its names, kinds and defaults), so the solver, the tree search and
# this class never disagree on a field or a default. The fields below are
# the ones that are not plain numbers.
_PY_FIELDS = [
    # presolve()'s switches (doubletons=False, ...)
    ("presolve_options", dict, field(default_factory=dict)),
    # fedlp's options for every LP of the solve (fedlp.Options names)
    ("lp_options", dict, field(default_factory=dict)),
    # Root LP algorithm: "dual", "primal" (partial pricing; from a heuristic
    # schedule's basis when one is known, else the slack basis), or "auto":
    # the primal on wide LPs (columns >= root_primal_ratio x rows), falling
    # back to the dual when its phase 1 passes root_phase1_cap x rows pivots
    ("root_lp", str, field(default="auto")),
    # a user heuristic, called every callback_frequency tree nodes with the
    # node LP point and domain (the presolved problem's columns); it returns
    # a point to try, or None
    ("heuristic_callback", object, field(default=None)),
]
_KINDS = {"float": float, "int": int, "bool": bool}


def _option_fields() -> list:
    out = []
    if _fedmip is not None and hasattr(_fedmip, "option_table"):
        for name, kind, default in _fedmip.option_table():
            # network_lp: True/False, or a dict of NetworkOptions
            tp = (bool | dict) if name == "network_lp" else _KINDS[kind]
            out.append((name, tp, field(default=_KINDS[kind](default))))
    return out + _PY_FIELDS


MipOptions = make_dataclass("MipOptions", _option_fields(), module=__name__)
MipOptions.__doc__ = ("The solve's options: the numeric and boolean ones are options.def's "
                      "(src/fedhpc/_ext/mip/options.def), plus presolve_options, lp_options, "
                      "root_lp and heuristic_callback.")


@dataclass
class MipResult:
    status: str
    objective: float | None           # in the model's sense
    bound: float                      # in the model's sense
    x: np.ndarray | None              # original columns
    gap: float
    nodes: int
    seconds: float
    stats: dict


class MipSolver:
    """One solve: converts the problem and the options for ``_fedmip.solve``
    and prints its log."""

    # MipOptions fields that are not plain numbers for _fedmip.solve
    _NOT_NUMERIC = {name for name, _, _ in _PY_FIELDS} | {"network_lp"}

    def __init__(self, problem: MipProblem, options: MipOptions | None = None):
        if _fedmip is None or not hasattr(_fedmip, "solve"):
            raise ImportError("fedhpc.mip needs the _fedmip extension (pip install -e . builds it)")
        self.original = problem
        self.opt = options or MipOptions()
        self.t0 = time.perf_counter()
        self.stats: dict = {}

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def solve(self) -> MipResult:
        opt = self.opt
        so = {f.name: float(getattr(opt, f.name)) for f in fields(opt) if f.name not in self._NOT_NUMERIC}
        so["node_limit"] = float(min(opt.node_limit, 2**62))
        net = opt.network_lp
        so["network_lp"] = float(bool(net))
        verbose = opt.verbose and not opt.sub_mip
        cb = opt.heuristic_callback
        r = _fedmip.solve(model(self.original), so, {k: float(v) for k, v in opt.presolve_options.items()},
                          {k: float(v) for k, v in opt.lp_options.items()}, dict(net) if isinstance(net, dict) else {},
                          opt.root_lp, (lambda line: print(line, flush=True)) if verbose else None,
                          (lambda x, lb, ub: cb(x, lb, ub)) if cb is not None else None)
        self.stats = r["stats"]
        res = MipResult(r["status"], r["objective"], r["bound"], r["x"], r["gap"], int(r["nodes"]), self.elapsed(),
                        self.stats)
        if verbose:
            print(f"[{res.seconds:7.1f}s] {res.status}: objective {res.objective} bound {res.bound} "
                  f"gap {res.gap:.2e} nodes {res.nodes}", flush=True)
        return res


def solve(problem: MipProblem, **options) -> MipResult:
    return MipSolver(problem, MipOptions(**options)).solve()
