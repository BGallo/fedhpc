# Re-solve of the time-limited bench cells (MOSPACE review N2, 2026-12-15)

scripts/resolve_timelimited.py: 9 instances of bench_io_noreduc.jsonl with a non-optimal lexicographic extreme or weighted cell,
re-solved with a 3600 s limit (reduced SpaceTime, Presolve=0 in lex phase 2), every schedule checked with check_schedule.

- All 27 weighted cells (9 instances × 3 λ) are now optimal; the 2 that hit the 600 s limit (B_pos_n100_lE_iM, A_pos_n100_lE_iL, λ=0.25) closed in 287 s / 369 s.
- lex_f2 (cost-first, f1^0): 7 of 9 now proven optimal. B_pos_n100_lH_iH and A_pos_n100_lH_iH still hit 3600 s ("feasible").
- f1^0 moved by at most 72 slots (A_pos_n100_lH_iL, 0.05 %); the bench's g values change by at most 0.06 %.
  (B_pos_n100_lH_iH: the new incumbent is 1 slot worse than the old one, so its refs moved +1.)
- Conclusion for the paper: the "324 cells solved to optimality" claim was wrong (2 weighted + 8 lex cells were time-limited at 600 s).
  With 3600 s, every weighted cell is optimal and 2 lex extremes remain unproven, and their effect on g is ≤ 0.02 %.
