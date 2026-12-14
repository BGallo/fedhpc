#!/bin/bash
# One-node regression: every instance of bench_io_noreduc.jsonl (108), ILS + ga_mid at λ .25/.5/.75,
# with this tree's build ("new") and the baseline worktree at HEAD without the multi-node decoder
# changes ("base"), alternating per instance (order flipped on odd instances). Resumable: an instance
# already in both files is skipped. Run alone on the machine (timings).
set -u
cd /home/bernardo/Documentos/programas/fedhpc
D=results/generated_bench/regress_onenode
NEW=.venv/bin/python
BASE=/home/bernardo/Documentos/programas/fedhpc_baseline_wt/.venv/bin/python
THREADS=${THREADS:-8}
names=$(python3 -c "import json; print(' '.join(sorted(json.loads(l)['name'] for l in open('results/generated_bench/bench_io_noreduc.jsonl'))))")
i=0
for n in $names; do
  i=$((i+1))
  done_new=$(grep -sc "\"name\": \"$n\"" $D/new.jsonl); done_new=${done_new:-0}
  done_base=$(grep -sc "\"name\": \"$n\"" $D/base.jsonl); done_base=${done_base:-0}
  if [ $((i % 2)) -eq 0 ]; then order="new base"; else order="base new"; fi
  for label in $order; do
    if [ $label = new ]; then py=$NEW; d=$done_new; else py=$BASE; d=$done_base; fi
    [ "$d" -ge 6 ] && continue
    # drop a partial instance before rerunning it
    [ -f $D/$label.jsonl ] && { grep -v "\"name\": \"$n\"" $D/$label.jsonl > $D/$label.tmp; mv $D/$label.tmp $D/$label.jsonl; }
    $py scripts/regress_onenode.py --label $label --out $D/$label.jsonl --threads $THREADS $n || echo "FAILED $label $n"
  done
  echo "$(date +%T) $i/108 $n"
done
echo "finished $(date)"
