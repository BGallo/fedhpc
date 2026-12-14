"""Offline scheduling baselines for FED-HPC — comparison points for the exact
MIP / weighted-sum solutions.

All baselines are *offline* (full known-runtime information) and *list-schedule*
onto the same space-time capacity model the MIP uses: every on-prem type has a
finite instance capacity that is pre-occupied at ``t=0`` by ``inst.running_jobs``
and frees up as those jobs finish; cloud types are unlimited and priced.

On the single-site generated instances (``perf=1``, ``deploy=0`` and on-prem
``io_time=0``) ``p_occ`` differs between on-prem types not at all, so there a
job's completion time depends only on *when* it starts, and its cost only on
*which* type it runs on: the trade-off is "how much cloud money to spend to
buy the capacity that lets jobs start sooner". On site-aware instances
(``Instance.links``, docs/geo_distributed_transfer.md) ``p_occ`` also depends
on the site — staging data to a remote centre takes time — so every on-prem
choice below compares *completions*, not starts, except
``earliest_start_federation``, which models a transfer-oblivious federation
on purpose.

Baselines
---------
``onprem_only_spt``           — never burst: least-slack-first list-schedule
                                (SPT as tiebreak — see ``_least_slack_order``)
                                on the on-prem pools only.  Zero cost, maximal
                                turnaround; jobs with no feasible slot at all
                                are left unscheduled (reported), but a job the
                                exact MIP can place is no longer starved by
                                processing order.  The "do nothing" /
                                status-quo anchor.
``greedy_earliest_completion`` — per job (least-slack order by default; SPT
                                as tiebreak) pick the feasible type that
                                finishes it earliest, breaking ties toward the
                                cheaper type.  Near-minimal turnaround, high
                                cost — an eager-bursting anchor.
``threshold_bursting``        — queue on-prem while the achievable on-prem wait
                                is ``<= theta`` slots, otherwise burst to the
                                cheapest feasible cloud type.  Sweeping ``theta``
                                traces a cost/turnaround frontier between the
                                two anchors above.
``earliest_start_federation`` — Slurm-federation-inspired, on-prem only: in
                                arrival order each job goes to the on-prem
                                type that can *start* it earliest (sibling
                                jobs, first cluster to start wins; ties toward
                                the shorter occupation). Blind to staging time
                                and price, so on site-aware instances it shows
                                what ignoring data location costs.

Every function returns a :class:`fedhpc.model.Solution` with
``status="heuristic"`` so it feeds straight into
``fedhpc.viz.compute_stats`` / ``fedhpc.metrics.pareto_metrics``.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

from .data import Instance
from .model import Solution

__all__ = [
    "onprem_only_spt",
    "greedy_earliest_completion",
    "threshold_bursting",
    "threshold_bursting_sweep",
    "earliest_start_federation",
    "make_solution",
]


# ─────────────────────────────────────────────────────────────────────────────
# Capacity bookkeeping
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _Capacity:
    """Mutable per-type occupancy state for incremental list scheduling."""

    inst: Instance
    occ: dict[int, list[int]]          # type_id -> per-slot units in use (finite types)
    cap: dict[int, int | None]         # type_id -> capacity (None = unlimited)
    full: dict[int, list[int]]         # type_id -> sorted list of saturated slots
    nodes: dict[int, int] = field(default_factory=dict)  # job id -> units it holds (Job.nodes)

    def _units(self, jid: int) -> int:
        if not self.nodes:
            self.nodes.update((j.id, j.nodes) for j in self.inst.jobs)
        return self.nodes[jid]

    @classmethod
    def fresh(cls, inst: Instance) -> "_Capacity":
        H = inst.horizon
        occ: dict[int, list[int]] = {}
        cap: dict[int, int | None] = {}
        full: dict[int, list[int]] = {}
        for m in inst.instance_types:
            cap[m.id] = m.capacity
            if m.capacity is None:
                continue
            row = [inst.occupied.get((m.id, t), 0) for t in range(H + 1)]
            occ[m.id] = row
            full[m.id] = [t for t, v in enumerate(row) if v >= m.capacity]
        return cls(inst=inst, occ=occ, cap=cap, full=full)

    def earliest_start(self, jid: int, mid: int, not_before: int = 0) -> int | None:
        """Earliest feasible start slot for job ``jid`` on type ``mid`` at or
        after ``not_before``, or ``None`` if it cannot fit before the horizon."""
        rng = self.inst.T[jid, mid]
        p = self.inst.p_occ[jid, mid]
        t = max(rng.start, not_before)
        if self.cap[mid] is None:                     # unlimited cloud type
            return t if t < rng.stop else None
        q = self._units(jid)
        if q > 1:
            # A multi-node job needs q free units in every slot: scan the occupancy.
            row, c = self.occ[mid], self.cap[mid]
            while t < rng.stop:
                bad = next((s for s in range(t, t + p) if row[s] + q > c), None)
                if bad is None:
                    return t
                t = bad + 1
            return None
        fs = self.full[mid]
        while t < rng.stop:
            i = bisect.bisect_left(fs, t)
            if i < len(fs) and fs[i] < t + p:
                t = fs[i] + 1                         # jump past the blocking slot
            else:
                return t
        return None

    def latest_start(self, jid: int, mid: int) -> int | None:
        """Latest feasible start slot for job ``jid`` on type ``mid``, or
        ``None`` if it cannot fit before the horizon."""
        rng = self.inst.T[jid, mid]
        t = rng.stop - 1
        if self.cap[mid] is None:
            return t if t >= rng.start else None
        p = self.inst.p_occ[jid, mid]
        q = self._units(jid)
        row, c, fs = self.occ[mid], self.cap[mid], self.full[mid]
        while t >= rng.start:
            if q > 1:
                bad = next((s for s in range(t + p - 1, t - 1, -1) if row[s] + q > c), None)
            else:
                i = bisect.bisect_left(fs, t + p) - 1
                bad = fs[i] if i >= 0 and fs[i] >= t else None
            if bad is None:
                return t
            t = bad - p                               # end just before the blocking slot
        return None

    def remove(self, jid: int, mid: int, t: int) -> None:
        """Undo :meth:`place`."""
        if self.cap[mid] is None:
            return
        row, c, fs = self.occ[mid], self.cap[mid], self.full[mid]
        q = self._units(jid)
        for s in range(t, t + self.inst.p_occ[jid, mid]):
            before = row[s]
            row[s] -= q
            if before >= c > row[s]:
                fs.pop(bisect.bisect_left(fs, s))

    def place(self, jid: int, mid: int, t: int) -> None:
        """Commit job ``jid`` to type ``mid`` starting at ``t``."""
        if self.cap[mid] is None:
            return
        p = self.inst.p_occ[jid, mid]
        row = self.occ[mid]
        c = self.cap[mid]
        fs = self.full[mid]
        q = self._units(jid)
        for s in range(t, t + p):
            before = row[s]
            row[s] += q
            if before < c <= row[s]:
                bisect.insort(fs, s)


# ─────────────────────────────────────────────────────────────────────────────
# Solution assembly
# ─────────────────────────────────────────────────────────────────────────────

def make_solution(inst: Instance, assignment: dict[int, tuple[int, int]]) -> Solution:
    """Build a :class:`Solution` from a ``{job_id: (type_id, start)}`` mapping.

    ``f1`` sums turnaround over *scheduled* jobs only (same convention as
    ``model._extract``); unscheduled jobs are recoverable as
    ``inst.jobs`` minus ``assignment`` keys. Raises
    :class:`~fedhpc.data.ScheduleError` if the scheduled jobs break the model.
    """
    inst.check_schedule(assignment, complete=False)
    completion = {
        jid: t + inst.p_occ[jid, mid] for jid, (mid, t) in assignment.items()
    }
    f1 = inst.f1_of(completion)
    f2 = inst.f2_of(assignment)
    n_missing = len(inst.jobs) - len(assignment)
    status = "heuristic" if n_missing == 0 else "partial"
    return Solution(
        status=status,
        objective=None,
        f1=f1,
        f2=f2,
        assignment=dict(assignment),
        completion=completion,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Type helpers
# ─────────────────────────────────────────────────────────────────────────────

def _onprem_ids(inst: Instance) -> set[int]:
    return {m.id for m in inst.instance_types if m.capacity is not None}


def _spt_order(inst: Instance) -> list[int]:
    """Job ids shortest-processing-time first (ties -> earlier arrival, then id)."""
    return [
        j.id
        for j in sorted(inst.jobs, key=lambda j: (j.exec_time, j.arrival, j.id))
    ]


def _least_slack_order(inst: Instance) -> list[int]:
    """Job ids by ascending scheduling slack — tightest deadline first, SPT as
    tiebreak among equally-urgent jobs.

    slack_j = horizon - ceil(arrival_j) - min_{m in F_j} p_occ[j, m]

    i.e. how many slots of flexibility job j has left before it becomes
    infeasible to finish within the horizon at all.

    Pure SPT (shortest job first) starves long jobs with a narrow feasible
    window: on every mit_supercloud_* instance whose horizon was sized
    exactly to its own tail (see build_mit_supercloud_instance.py), the
    single job that determines the horizon has slack close to zero by
    construction — SPT processes it dead last (it's the longest job in the
    instance), and by then every other list-scheduling baseline had already
    filled its narrow window with shorter jobs, leaving it permanently
    unscheduled even though the exact MIP always finds it a feasible slot.
    Verified: onprem_only_spt/greedy_earliest_completion left exactly that
    job unscheduled on mit_supercloud_20210317 (job 646), 20210604 (job
    644), and 20210812 (job 169) — three different instances, same
    mechanism. Ordering by slack first (a form of Least-Slack-Time /
    Earliest-Deadline-First scheduling) fixes all three: the tightest jobs
    claim their narrow windows before anything else can crowd them out.
    """
    def slack(j) -> float:
        feas = inst.F.get(j.id, ())
        if not feas:
            return math.inf  # unschedulable regardless of order; sort last
        min_p_occ = min(inst.p_occ[j.id, m] for m in feas)
        return inst.horizon - math.ceil(j.arrival) - min_p_occ

    return [
        j.id
        for j in sorted(inst.jobs, key=lambda j: (slack(j), j.exec_time, j.arrival, j.id))
    ]


def _arrival_order(inst: Instance) -> list[int]:
    return [j.id for j in sorted(inst.jobs, key=lambda j: (j.arrival, j.exec_time, j.id))]


def _cheapest_cloud_type(inst: Instance, jid: int, onprem: set[int]) -> int | None:
    cloud = [m for m in inst.F[jid] if m not in onprem]
    if not cloud:
        return None
    return min(cloud, key=lambda mid: (inst.c[jid, mid], mid))


# ─────────────────────────────────────────────────────────────────────────────
# Baselines
# ─────────────────────────────────────────────────────────────────────────────

def onprem_only_spt(inst: Instance) -> Solution:
    """List-schedule on the on-prem pools only — never burst to cloud.

    Each job is placed at the globally earliest feasible slot across *all*
    on-prem types it fits on (equal price, so this is a weakly-dominating
    choice). Processing order is least-slack-first (see _least_slack_order),
    not pure SPT: pure SPT reliably strands the single job with the
    tightest feasible window (typically the longest job, processed dead
    last) even when a feasible schedule exists — verified across three
    mit_supercloud_* instances. Least-slack-first schedules every job the
    exact MIP can, matching it on feasibility; SPT is still the tiebreak
    among equally-urgent jobs, preserving SPT's flow-time-minimizing intent
    everywhere slack isn't the binding constraint.
    """
    onprem = _onprem_ids(inst)
    state = _Capacity.fresh(inst)
    assignment: dict[int, tuple[int, int]] = {}

    for jid in _least_slack_order(inst):
        feas = [m for m in inst.F[jid] if m in onprem]
        best: tuple[int, int, int] | None = None            # (completion, start, type)
        for mid in feas:
            t = state.earliest_start(jid, mid)
            if t is None:
                continue
            comp = t + inst.p_occ[jid, mid]
            if best is None or comp < best[0]:
                best = (comp, t, mid)
        if best is None:
            continue
        _comp, t, mid = best
        state.place(jid, mid, t)
        assignment[jid] = (mid, t)

    return make_solution(inst, assignment)


def onprem_only_spt_late(inst: Instance, *, max_rounds: int = 200, shift_passes: int = 3) -> Solution:
    """List-schedule on the on-prem pools only, a tighter min-f1 free schedule
    than :func:`onprem_only_spt` on congested instances.

    SPT (shortest on-prem occupancy first, then arrival) at the earliest
    completion; the jobs that no longer fit are moved ahead of the SPT list
    and placed as late as their window allows, longest first, and the list is
    rebuilt until every job fits (or ``max_rounds``). Late placement keeps the
    front of the horizon for the short jobs, whose turnaround dominates f1.
    Then left-shift passes move each job, in start order, to its earliest
    completion on any on-prem type; no job moves later, so f1 only falls.

    Least-slack order (:func:`onprem_only_spt`) instead runs the long jobs
    first: on the congested generated instances (``B_pos_n100``, 3340 jobs)
    its f1 is 100-240 % above the exact min-f1 free schedule, this one's
    0.5-6.5 % (2026-12-14, MOSPACE review GA reference study). Partial when
    some job fits nowhere on premises.
    """
    onprem = _onprem_ids(inst)
    feas = {j.id: [m for m in inst.F[j.id] if m in onprem] for j in inst.jobs}
    pmin = {jid: min(inst.p_occ[jid, m] for m in ms) for jid, ms in feas.items() if ms}
    arr = {j.id: j.arrival for j in inst.jobs}
    spt = sorted(pmin, key=lambda jid: (pmin[jid], arr[jid], jid))

    def best_of(state, jid, late):
        best = None
        for mid in feas[jid]:
            t = state.latest_start(jid, mid) if late else state.earliest_start(jid, mid)
            if t is not None and (best is None or t + inst.p_occ[jid, mid] < best[0]):
                best = (t + inst.p_occ[jid, mid], t, mid)
        return best

    promoted: list[int] = []
    for _round in range(max_rounds):
        state = _Capacity.fresh(inst)
        assignment: dict[int, tuple[int, int]] = {}
        missed: list[int] = []
        pset = set(promoted)
        for jid in promoted + [j for j in spt if j not in pset]:
            best = best_of(state, jid, jid in pset)
            if best is None:
                missed.append(jid)
                continue
            state.place(jid, best[2], best[1])
            assignment[jid] = (best[2], best[1])
        new = [j for j in missed if j not in pset]
        if not missed or not new:
            break
        promoted += sorted(new, key=lambda jid: -pmin[jid])

    for _pass in range(shift_passes):
        moved = False
        for jid in sorted(assignment, key=lambda j: (assignment[j][1], j)):
            mid0, t0 = assignment[jid]
            state.remove(jid, mid0, t0)
            best = best_of(state, jid, False)
            if best is None or best[0] >= t0 + inst.p_occ[jid, mid0]:
                best = (t0 + inst.p_occ[jid, mid0], t0, mid0)
            state.place(jid, best[2], best[1])
            if (best[2], best[1]) != (mid0, t0):
                assignment[jid] = (best[2], best[1])
                moved = True
        if not moved:
            break
    return make_solution(inst, assignment)


def greedy_earliest_completion(inst: Instance, *, order: str = "spt") -> Solution:
    """Per job, pick the feasible type that completes it earliest.

    Ties on completion are broken toward the cheaper type (so on-prem wins
    whenever it is immediately available).  Cloud is unlimited, so a job that
    cannot start now on-prem bursts immediately — an eager-bursting policy that
    approaches the minimum-turnaround anchor at maximal cost.

    order="spt" now means least-slack-first with SPT as tiebreak, not pure
    SPT — see _least_slack_order's docstring: pure SPT strands the
    tightest-deadline job (usually the longest one) behind every shorter
    job, leaving it permanently unscheduled even when feasible. This is the
    same fix as onprem_only_spt's, needed here for the same reason (both
    functions defaulted to _spt_order and hit the identical failure mode).
    """
    onprem = _onprem_ids(inst)
    state = _Capacity.fresh(inst)
    job_ids = _least_slack_order(inst) if order == "spt" else _arrival_order(inst)
    assignment: dict[int, tuple[int, int]] = {}

    for jid in job_ids:
        best: tuple[int, float, int, int] | None = None    # (completion, cost, start, type)
        for mid in inst.F[jid]:
            t = state.earliest_start(jid, mid)
            if t is None:
                continue
            comp = t + inst.p_occ[jid, mid]
            cost = inst.c[jid, mid]
            key = (comp, cost, mid)
            if best is None or key < (best[0], best[1], best[3]):
                best = (comp, cost, t, mid)
        if best is None:
            continue
        _comp, _cost, t, mid = best
        state.place(jid, mid, t)
        assignment[jid] = (mid, t)

    return make_solution(inst, assignment)


def threshold_bursting(inst: Instance, theta: float, *, order: str = "arrival") -> Solution:
    """Burst to cloud only when the achievable on-prem wait exceeds ``theta``.

    For each job (arrival order by default) the earliest feasible on-prem start
    is computed.  If it exists and its wait ``start - arrival`` is ``<= theta``
    slots, the job is scheduled on-prem; otherwise it is placed on the cheapest
    feasible cloud type at its earliest slot.

    ``theta = 0``         ≈ eager bursting (only keep jobs that start now)
    ``theta >= horizon``  ≈ ``onprem_only_spt`` (never burst)
    """
    onprem = _onprem_ids(inst)
    state = _Capacity.fresh(inst)
    job_ids = _spt_order(inst) if order == "spt" else _arrival_order(inst)
    # queueing is measured in whole slots past the job's arrival slot, so that
    # theta=0 means "only keep jobs that can start in their arrival slot"
    # regardless of the sub-slot arrival fraction.
    arrival_slot = {j.id: max(0, math.ceil(j.arrival)) for j in inst.jobs}
    assignment: dict[int, tuple[int, int]] = {}

    for jid in job_ids:
        a_slot = arrival_slot[jid]
        # earliest-completing on-prem option (= earliest start when p_occ does
        # not depend on the type; staging time makes them differ across sites)
        op_best: tuple[int, int] | None = None                # (start, type)
        op_comp = math.inf
        for mid in (m for m in inst.F[jid] if m in onprem):
            t = state.earliest_start(jid, mid)
            if t is None:
                continue
            comp = t + inst.p_occ[jid, mid]
            if op_best is None or comp < op_comp:
                op_best, op_comp = (t, mid), comp

        use_onprem = op_best is not None and (op_best[0] - a_slot) <= theta
        if use_onprem:
            t, mid = op_best
            state.place(jid, mid, t)
            assignment[jid] = (mid, t)
            continue

        mid = _cheapest_cloud_type(inst, jid, onprem)
        if mid is None:                                       # no cloud fit -> on-prem fallback
            if op_best is not None:
                t, mid = op_best
                state.place(jid, mid, t)
                assignment[jid] = (mid, t)
            continue
        t = state.earliest_start(jid, mid)
        if t is None and op_best is not None:                 # cloud somehow full -> on-prem
            t, mid = op_best
        if t is None:
            continue
        state.place(jid, mid, t)
        assignment[jid] = (mid, t)

    return make_solution(inst, assignment)


def threshold_bursting_sweep(
    inst: Instance, thetas: list[float] | None = None, *, order: str = "arrival"
) -> list[tuple[float, Solution]]:
    """Run :func:`threshold_bursting` for a range of ``theta`` values.

    Returns ``[(theta, Solution), ...]`` in the given order.  The default sweep
    spans 0 slots (eager bursting) up to the horizon (never burst).
    """
    if thetas is None:
        H = inst.horizon
        thetas = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 48, float(H)]
    return [(th, threshold_bursting(inst, th, order=order)) for th in thetas]


def earliest_start_federation(inst: Instance) -> Solution:
    """Slurm-federation-inspired on-prem list schedule, blind to data location.

    Jobs in arrival order; each goes to the on-prem type where it can start
    earliest (Slurm federation submits a sibling job to every cluster and the
    first one able to start it wins), ties toward the shorter occupation and
    then the lower type id. Staging time is paid but never weighed, so on
    site-aware instances the policy ships a job to a free remote centre even
    when waiting at home would finish it sooner. Jobs with no on-prem slot
    before the horizon are left unscheduled (``status="partial"``).
    """
    onprem = _onprem_ids(inst)
    state = _Capacity.fresh(inst)
    assignment: dict[int, tuple[int, int]] = {}
    for jid in _arrival_order(inst):
        best: tuple[int, int, int] | None = None              # (start, p_occ, type)
        for mid in (m for m in inst.F[jid] if m in onprem):
            t = state.earliest_start(jid, mid)
            if t is None:
                continue
            key = (t, inst.p_occ[jid, mid], mid)
            if best is None or key < best:
                best = key
        if best is None:
            continue
        t, _p, mid = best
        state.place(jid, mid, t)
        assignment[jid] = (mid, t)
    return make_solution(inst, assignment)
