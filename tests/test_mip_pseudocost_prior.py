"""Exercise the native score directly, independently of the LP search path."""
import shutil
import subprocess
from pathlib import Path

import pytest


def test_unobserved_directions_use_pooled_unit_gains(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("Requires a C++17 compiler")
    headers = Path(__file__).resolve().parents[1] / "src/fedhpc/_ext/mip"
    program = tmp_path / "prior"
    source = r"""
#include "branching.hpp"
#include <cassert>

int main() {
    fedmip::Pseudocosts pc(3, 4);
    assert(pc.value(0, 1) == 1.0);
    pc.update(0, false, 0.0, 0.5);
    pc.update(0, false, 0.0, 0.5);
    pc.update(0, true, 3.0, 0.5);

    // Two zero samples and one unit gain of six give a pooled mean of two.
    assert(pc.value(0, 0) == 0.0 && pc.value(1, 0) == 6.0);
    assert(pc.value(0, 1) == 2.0 && pc.value(1, 1) == 2.0);
    for (bool hybrid : {false, true}) {
        pc.set_hybrid(hybrid);
        assert(pc.score(1, 0.5) > pc.score(2, 0.001));
    }
    pc.update_lower(1, false, 1.5, 0.5);
    assert(pc.value(0, 1) == 3.0 && pc.value(0, 2) == 2.0);
}
"""
    subprocess.run([compiler, "-std=c++17", "-I", str(headers), "-x", "c++", "-", "-o", str(program)],
                   input=source, text=True, check=True)
    subprocess.run([str(program)], check=True)
