"""scripts/mip_bench.py: a label resumes only under the build, machine and
limits it was started with."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mip_bench as mb  # noqa: E402


def _args(**kw):
    return argparse.Namespace(**{**dict(solvers=["fedmip"], revision="abc", time_limit=60.0, gap=1e-4, workers=2), **kw})


def test_identity_names_the_loaded_extensions():
    p = mb.provenance(_args())
    assert set(p["identity"]["extensions"]) == {"_fedlp", "_fedmip"}
    assert p["identity"] == mb.provenance(_args(workers=1))["identity"]   # the worker count is recorded, not compared
    assert p["cpus"] == mb.CPUS[:2]
    json.dumps(p)


def test_resume_needs_the_same_identity(tmp_path):
    out = tmp_path / "x.jsonl"
    mb.check_provenance(out, mb.provenance(_args()))
    out.write_text("{}\n")
    mb.check_provenance(out, mb.provenance(_args()))   # the same: resumes
    for other, what in ((_args(time_limit=30.0), "time_limit"), (_args(revision="def"), "revision")):
        with pytest.raises(SystemExit, match=what):
            mb.check_provenance(out, mb.provenance(other))
    sessions = json.loads(out.with_suffix(".meta.json").read_text())["sessions"]
    assert len(sessions) == 2   # the refused ones left no trace
    mb.check_provenance(out, mb.provenance(_args(time_limit=30.0)), ignore=True)
    assert json.loads(out.with_suffix(".meta.json").read_text())["sessions"][-1]["ignored_provenance"]


def test_results_without_a_record_do_not_resume(tmp_path):
    out = tmp_path / "old.jsonl"
    out.write_text("{}\n")
    with pytest.raises(SystemExit, match="unrecorded"):
        mb.check_provenance(out, mb.provenance(_args()))
