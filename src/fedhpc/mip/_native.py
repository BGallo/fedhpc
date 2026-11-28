"""The C++ extensions fedhpc.mip runs on: ``_fedlp`` (the simplex) and
``_fedmip`` (propagation, Feasibility Jump, the tree search). With
``FEDLP_DIR`` set they come from that directory - a standalone build
(``scripts/profile.py build``: timers, perf, native) - so both modules
always come from the same build; else from the package. None when not
built."""
from __future__ import annotations

import importlib
import os
import sys


def load(name: str):
    d = os.environ.get("FEDLP_DIR")
    try:
        if d:
            if d not in sys.path:
                sys.path.insert(0, d)
            return importlib.import_module(name)
        return importlib.import_module(f"fedhpc.{name}")
    except ImportError:  # pragma: no cover - the extensions are part of the build
        return None


_fedlp = load("_fedlp")
_fedmip = load("_fedmip")


def model(P):
    """P (a MipProblem) as a ``_fedmip.Model``: the C++ components' input."""
    import numpy as np
    A = P.A
    return _fedmip.Model(P.m, P.n, A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data.astype(float),
                         P.row_lo, P.row_hi, P.lb, P.ub, P.c, P.integer.astype(np.int8), float(P.offset),
                         bool(P.maximize))
