# GA-mid with exact vs heuristic reference points (v5, 2026-12-14)

108 generated instances x lambda {0.25, 0.5, 0.75} x seeds {42, 1, 7} = 972 GA-mid runs per reference set (runs.jsonl).
Heuristic refs: best per point of GA-mid (3 seeds), dispatch ILS (3 seeds), greedy, on-prem least-slack,
on-prem urgent-first ILS and on-prem SPT/late/left-shift (see SETUP.md). No Gurobi.

| | exact refs | heuristic refs |
|---|---|---|
| plans breaking the model (unplaced, eligibility, window, capacity) | 0 | 0 |
| f1 above the exact cap f1^0 | 0 | 23 (10 instances, all lambda = 0.25, at most +3.49 %) |
| gap to BKS, mean / median / max | 4.36 / 0.86 / 59.20 % | 5.17 / 1.33 / 63.06 % |

g of the heuristic-ref runs vs the exact-ref runs (mean of 3 seeds, scored with the exact refs, 324 cells):
mean +0.81 %, median 0.00 %, range -6.65 % to +33.47 %, 257/324 cells within 1 %;
W1-like (fedhpc) mean +0.28 % (max +8.40 %), W2-like (pos) mean +1.33 % (max +33.47 %).

Reference-point error vs exact: f1_T mean +0.01 % (max +0.28 %, 88/108 exact or better);
f1^0 mean +0.73 % (median +0.09 %, max +4.98 %); f2_T mean +20.8 % (median +12.1 %, max +109.5 %).
f2_T is the weak point: the worst cells (A_pos n300/n500, light-cloud) have heuristic f2_T ~2x exact,
which down-weights cost and moves the GA toward costlier plans (A_pos_n300_lH_iL: +33 % / +30 % at lambda 0.25 / 0.5).
Reference estimation: median 26 s, max 160 s per instance (all 12 estimator runs, 4 threads, 3 instances in parallel).
