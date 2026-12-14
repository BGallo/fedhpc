#!/bin/bash
# Resume the exact phase detached from any terminal/session: drop partial logs and progress lines of
# unfinished instances, then run the remaining instances one at a time on all cores.
cd /home/bernardo/Documentos/programas/fedhpc
python3 - <<'PY'
import json, pathlib
D = pathlib.Path("results/generated_bench/multinode")
done = {json.loads(l)["name"] for l in (D / "exact.jsonl").open()}
for f in (D / "gurobi_logs").glob("*.log"):
    if not f.name.startswith("interrupted_") and f.name.split("__")[0] not in done:
        f.unlink(); print("removed partial log", f.name)
lines = [l for l in (D / "exact_progress.jsonl").open() if json.loads(l)["name"] in done]
(D / "exact_progress.jsonl").write_text("".join(lines))
PY
echo "launch $(date)" >> results/generated_bench/multinode/exact.log
setsid nohup uv run python scripts/bench_multinode.py --exact --workers 1 --threads 32 --time-limit 3600 \
    >> results/generated_bench/multinode/exact.log 2>&1 < /dev/null &
echo "started pid $!"
