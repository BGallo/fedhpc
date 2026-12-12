"""Uniform-gap analysis of a same-session mip_bench run with several solvers.

usage: python -I fair_ana.py results/mip_bench/fair240_v1.jsonl [solu] [classes.json]

Solved (uniform) = claimed optimal AND |obj-bound|/max(1,|obj|) <= 1e-4 + slack, or claimed
infeasible.  Every claim is checked against the reference (solu =opt=/=inf=, else the proven
optima of the other solvers) and against the other solvers' bounds and incumbents.
"""
import json, math, sys, collections

f = sys.argv[1]
solu = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != '-' else None
clsf = sys.argv[3] if len(sys.argv) > 3 else None
TOL = 1e-4
R = collections.defaultdict(dict)
for l in open(f):
    r = json.loads(l)
    R[r['instance']][r['solver']] = r
S = sorted({s for d in R.values() for s in d})
ref = {}
if solu:
    for l in open(solu):
        p = l.split()
        if len(p) >= 2 and p[0] in ('=opt=', '=best=', '=inf='):
            ref[p[1]] = (p[0], float(p[2]) if len(p) > 2 else None)
cof = {}
if clsf:
    for c, v in json.load(open(clsf)).items():
        for i in v: cof[i] = c

fin = lambda v: v is not None and isinstance(v, (int, float)) and math.isfinite(v)
rel = lambda a, b: abs(a - b) / max(1.0, abs(b))


def sense(d):
    # +1 minimise, -1 maximise (bound below objective for a minimisation)
    for r in d.values():
        o, b = r.get('objective'), r.get('bound')
        if fin(o) and fin(b) and abs(o - b) > 1e-6 * max(1, abs(o)):
            return 1 if b < o else -1
    return 1


def ugap(r):
    o, b = r.get('objective'), r.get('bound')
    if not (fin(o) and fin(b)): return math.inf
    return abs(o - b) / max(1.0, abs(o))


wrong = []
solved = {s: set() for s in S}
refval = {}
for i, d in R.items():
    sg = sense(d)
    kind, val = ref.get(i, (None, None))
    if kind is None:
        opts = [r['objective'] for r in d.values() if r['status'] == 'optimal' and fin(r.get('objective'))]
        if opts:
            kind, val = '=cons=', sorted(opts)[len(opts) // 2]
        elif any(r['status'] == 'infeasible' for r in d.values()):
            kind = '=cons_inf='
    refval[i] = (kind, val)
    best_inc = min((sg * r['objective'] for r in d.values() if fin(r.get('objective'))), default=math.inf)
    best_bnd = max((sg * r['bound'] for r in d.values() if fin(r.get('bound')) and r['status'] != 'infeasible'),
                   default=-math.inf)
    for s, r in d.items():
        st, o, b = r['status'], r.get('objective'), r.get('bound')
        if st == 'infeasible':
            if kind in ('=opt=', '=best=', '=cons=') or math.isfinite(best_inc):
                wrong.append((i, s, 'claims infeasible, solution known'))
            else:
                solved[s].add(i)
            continue
        if fin(b) and val is not None and kind in ('=opt=', '=cons=') and sg * b > sg * val + TOL * max(1, abs(val)) + 1e-6:
            wrong.append((i, s, f'bound {b:.10g} cuts off reference {val:.10g} ({kind})'))
        if fin(o) and val is not None and kind == '=opt=' and sg * o < sg * val - TOL * max(1, abs(val)) - 1e-6:
            wrong.append((i, s, f'objective {o:.10g} better than optimum {val:.10g}'))
        if fin(o) and sg * o < best_bnd - TOL * max(1, abs(o)) - 1e-6:
            wrong.append((i, s, f'objective {o:.10g} beyond another solver bound {sg * best_bnd:.10g}'))
        if st == 'optimal':
            if fin(o) and val is not None and kind in ('=opt=', '=cons=') and rel(o, val) > 2 * TOL:
                wrong.append((i, s, f'claims optimal {o:.10g}, reference {val:.10g} ({kind})'))
            elif ugap(r) <= TOL * 1.01 or (fin(o) and not fin(b)):
                solved[s].add(i)
            else:
                wrong.append((i, s, f'claims optimal with uniform gap {ugap(r):.2e}'))
        elif ugap(r) <= TOL * 1.01 and st != 'error':
            solved[s].add(i)  # closed but reported otherwise (e.g. at the limit with gap closed)

print(f'{f}: {len(R)} instances, solvers {S}')
print('\n== wrong answers / inconsistent claims')
for w in sorted(wrong): print('  ', *w)
if not wrong: print('   none')

print('\n== solved (uniform gap 1e-4, verified):', {s: len(solved[s]) for s in S})
print('   status counts:', {s: dict(collections.Counter(R[i][s]['status'] for i in R if s in R[i])) for s in S})
if cof:
    print('\n   class        n ' + ' '.join(f'{s:>8s}' for s in S))
    for c in ['easy', 'medium', 'medium_borderline', 'hard', 'open', 'flaky_ours', None]:
        I = [i for i in R if cof.get(i) == c]
        if I: print(f'   {str(c):12s}{len(I):3d} ' + ' '.join(f'{len(solved[s] & set(I)):8d}' for s in S))


def sgm(vals, shift=1.0):
    return math.exp(sum(math.log(v + shift) for v in vals) / len(vals)) - shift if vals else float('nan')


TL = max(r['time_limit'] for d in R.values() for r in d.values())
t = lambda i, s: (R[i][s]['seconds'] if i in solved[s] else TL) if s in R[i] else TL
print(f'\n== time: sgm(shift 1 s, unsolved at {TL:.0f} s) over all instances: '
      + ', '.join(f'{s} {sgm([t(i, s) for i in R]):.2f}' for s in S))
for a in S:
    for b in S:
        if a >= b: continue
        both = [i for i in R if i in solved[a] and i in solved[b]]
        nt = [i for i in both if max(R[i][a]['seconds'], R[i][b]['seconds']) >= 0.1]
        if nt:
            gr = math.exp(sum(math.log(max(R[i][a]['seconds'], 1e-3) / max(R[i][b]['seconds'], 1e-3)) for i in nt) / len(nt))
            nn = [i for i in nt if (R[i][a].get('nodes') or 0) > 0 and (R[i][b].get('nodes') or 0) > 0]
            ng = math.exp(sum(math.log(R[i][a]['nodes'] / R[i][b]['nodes']) for i in nn) / len(nn)) if nn else float('nan')
            print(f'   {a} vs {b}: both solved {len(both)}, >=0.1 s {len(nt)}: time ratio {gr:.2f}, nodes ratio {ng:.2f} ({len(nn)})')
        print(f'      only {a}: {sorted(solved[a] - solved[b])}')
        print(f'      only {b}: {sorted(solved[b] - solved[a])}')

ours = 'fedmip' if 'fedmip' in S else S[0]
print(f'\n== where {ours} is off on instances another solver solves (gap to reference value, 1e-4)')
side = collections.Counter()
rows = []
for i in sorted(R):
    if i in solved[ours] or not any(i in solved[s] for s in S if s != ours) or ours not in R[i]: continue
    kind, val = refval[i]
    r = R[i][ours]
    if val is None:
        side['ref_infeasible'] += 1; rows.append((i, 'infeasible ref', r['status'])); continue
    o, b = r.get('objective'), r.get('bound')
    p = rel(o, val) if fin(o) else math.inf
    dgap = rel(b, val) if fin(b) else math.inf
    k = 'noinc' if not fin(o) else ('both' if p > TOL and dgap > TOL else 'primal' if p > TOL else 'dual' if dgap > TOL else 'closed?')
    side[k] += 1
    who = ','.join(s for s in S if s != ours and i in solved[s])
    rows.append((i, cof.get(i, ''), k, f'p {p:.1e} d {dgap:.1e}', f"nodes {r.get('nodes')}",
                 ' '.join(f"{s}:{R[i][s]['seconds']:.0f}s/{R[i][s].get('nodes')}n" for s in S if s != ours and i in solved[s])))
print('   ', dict(side))
for x in rows: print('   ', *x)
