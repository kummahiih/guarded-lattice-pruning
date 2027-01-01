"""Read-only replay of published MNIST guard inputs, no fitting or inference.

Inputs: kummahiih/python-lattice-filtration-equations, revision
96629a2814bd37a6c89badbc0f76d4f5658d8205, paper/neural-pruning/.
Run under Python with the GLP implementation on PYTHONPATH. No third-party
packages required. The exact strings in the JSON are already rounded outputs.
"""
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
if not __debug__:
    sys.exit("Run without -O so checks are enabled.")
from guarded_lattice_pruning.guards import segment_guard, two_pass_guard

def read(name, digest):
    data = Path(__file__).with_name(name).read_bytes()
    assert sha256(data).hexdigest() == digest
    return json.loads(data, parse_float=Fraction)

def masks(order):
    return [frozenset(order[:i]) for i in range(len(order)+1)]

def replay(label, orders, curves):
    a, b = [masks(orders[m]) for m in ['score','flag']]
    s, f = [curves[m] for m in ['score','flag']]
    n = len(a) - 1
    assert len(b) == len(s) == len(f) == n + 1
    assert a[-1] == b[-1] == frozenset(range(n))
    assert all(x == y for i,(x,y) in enumerate(zip(s,f)) if a[i] == b[i])
    assert all(x <= y for c in (s,f) for x,y in zip(c,c[1:]))
    distinct = [r for r in range(n+1) if a[r] != b[r]]
    wins = [r for r in distinct if f[r] < s[r]]
    assert all(f[r] != s[r] for r in distinct)
    # Independent exhaustive enumeration of all allowed mask sequences. Each
    # state is a deletion set. Remove duplicate sets at shared prefixes.
    choices = [{a[r], b[r]} if f[r] <= s[r] else {a[r]} for r in range(n+1)]
    paths = [p for p in product(*choices) if all(x < y for x,y in zip(p,p[1:]))]
    assert len(paths) == 1 and list(paths[0]) == a
    expected = tuple(orders['score'])
    assert tuple(orders['guard']) == expected
    for guard in (segment_guard, two_pass_guard):
        answer = guard(expected, orders['flag'], s, f)
        assert answer == expected
        assert tuple(masks(answer)) in paths
    min_gap = min(abs(f[r]-s[r]) for r in distinct)
    print(f'{label}: distinct={len(distinct)} wins={wins} min_abs_gap={float(min_gap):.10g} valid_paths={len(paths)} both_guards=score')
    for r in wins:
        assert choices[r-1] == {a[r-1]} and choices[r+1] == {a[r+1]}
        print(f'  rank={r} score={float(s[r]):.9f} flag={float(f[r]):.9f} improvement={float(100*(s[r]-f[r])/s[r]):.3f}%')
        print(f'  prev_score_minus_flag={sorted(a[r-1]-b[r])} flag_minus_next_score={sorted(b[r]-a[r+1])}')
    return len(distinct), len(wins)

g = read('results.json','86a7707604877a4a42fac333d955d9dfeb4f24d24ba879ef55455abf668af030')
z = read('scalar.json','e6fadb2e85937079467d286d3c8733df2aface1b7875d82c9c7090375650b06c')
assert all(row['score']==row['guard'] for row in g['budgets'])
assert all(row['score']==row['guard'] for row in z['rows'].values())
print('All stored score & guard metrics identical at all ranks.')
counts = []
for j,cal in enumerate(g['calibrations']):
    curves = {m:[row[m]['train_by_fold'][j][0] for row in g['budgets']] for m in ('score','flag')}
    # Exact zero required by GLP for no deletions. Verify that only shared
    # numerical noise is removed and neither ordering is favored.
    assert 0 < curves['score'][0] == curves['flag'][0] < Fraction(1,10**24)
    print(f'Fold {j+1}: common raw rank 0 = {float(curves["score"][0]):.8g} -> 0')
    curves['score'][0] = curves['flag'][0] = 0
    counts.append(replay(f'Fold {j+1}',cal['orders'],curves))
print('Grouped totals (distinct, wins) =', tuple(map(sum,zip(*counts))))
# Only interior ranks stored for scalar. Append the maximum final available
# interior loss as a common dummy endpoint. A larger common endpoint must
# give the same guard decisions because both full masks coincide.
curves = {}
for m in ('score','flag'):
    n = len(z[m])
    rows = [z['rows'][str(r)][m] for r in range(1,n)]
    assert [frozenset(row['deleted']) for row in rows] == masks(z[m])[1:-1]
    curves[m] = [0]+[row['train'] for row in rows]
end = max(v[-1] for v in curves.values())
for c in curves.values():
    c.append(end)
replay('Scalar (common stand-in full-mask endpoint)',z,curves)
for guard in (segment_guard,two_pass_guard):
    assert guard(z['score'],z['flag'],curves['score'][:-1]+[end*2],curves['flag'][:-1]+[end*2]) == tuple(z['score'])
print('Historical grouped 8/16 deleted, held-out means (never input to selection):')
for m,metrics in g['budgets'][8].items():
    print(m, float(metrics['loss']['mean']), float(metrics['accuracy']['mean']))

# Post-hoc diagnostic at the sole grouped win rank. No changes to guard runs.
# The alternative selector ignores all other ranks, so is not a nested path.
from statistics import mean
row = g['budgets'][11]
folds = range(len(g['calibrations']))
pick = [min(('score','flag'),key=lambda m:row[m]['train_by_fold'][j][0]) for j in folds]
print('Exploratory grouped rank 11/16, historical held-out means, loss and accuracy %:')
for label,methods in [('score',['score']*len(folds)),('flag',['flag']*len(folds)),('single-budget',pick),('greedy',['greedy']*len(folds))]:
    scores = [row[m]['by_fold'][j] for j,m in enumerate(methods)]
    print(label, float(mean(r[0] for r in scores)),float(mean(r[1] for r in scores)))
print('Single-budget changes vs score at accepted folds, held-out loss, accuracy pp')
for j,m in enumerate(pick):
    if m == 'flag':
        print(j+1,*[float(row[m]['by_fold'][j][i]-row['score']['by_fold'][j][i]) for i in [0,1]])

# Compare other archived challengers against the same static baseline.
# Only order labels and regularized calibration errors enter the guards.
from statistics import stdev
print('Other challengers against score. Endpoints included in feasibility only.')
for challenger in ['flag','greedy','magnitude','unrefitted']:
    stat = [0]*4
    chosen = []
    for j,cal in enumerate(g['calibrations']):
        orders = cal['orders']
        a,b = (masks(orders[m]) for m in ['score',challenger])
        s,f = ([row[m]['train_by_fold'][j][0] for row in g['budgets']] for m in ['score',challenger])
        assert 0 <= s[0]==f[0]<Fraction(1,10**24)
        s[0]=f[0]=0
        assert all(x==y for i,(x,y) in enumerate(zip(s,f)) if a[i]==b[i])
        args = orders['score'], orders[challenger], s, f
        q = masks(two_pass_guard(*args))
        p = masks(segment_guard(*args))
        distinct = {i for i in range(len(s)) if a[i]!=b[i]}
        wins = {i for i in distinct if f[i]<s[i]}
        assert all(f[i]!=s[i] for i in distinct)
        def selected(seq):
            assert all(x<y for x,y in zip(seq,seq[1:]))
            assert all(x in [a[r],b[r]] for r,x in enumerate(seq))
            used = {r for r,x in enumerate(seq) if x!=a[r]}
            assert used<=wins
            return used
        pq,qq = selected(p),selected(q)
        available = [{a[i],b[i]} if i in wins else {a[i]} for i in range(len(s))]
        paths = [path for path in product(*available) if all(x<y for x,y in zip(path,path[1:]))]
        assert qq==set().union(*(selected(path) for path in paths))
        stat = [x+len(y) for x,y in zip(stat,[distinct,wins,pq,qq])]
        chosen.append(qq)
        print(challenger,j+1,'wins',sorted(wins),'segment',sorted(pq),'two pass',sorted(qq))
    print(challenger,'totals distinct/wins/segment/two pass',stat)
    if challenger=='unrefitted':
        group11 = [g['budgets'][11]['unrefitted' if 11 in ranks else 'score']['by_fold'][j] for j,ranks in enumerate(chosen)]
        print('Guarded uncompensated ranking at 11, loss and accuracy',*[float(mean(x[k] for x in group11)) for k in (0,1)])
    if challenger=='greedy':
        selected_greedy = chosen
print('Grouped score vs greedy challenger, by deletion rank. Means across calibration folds.')
print('r,accepted,score_loss,score_acc,greedy_loss,greedy_acc,guard_loss,guard_acc,paired_delta_loss_sd,paired_delta_acc_sd')
for r,row in enumerate(g['budgets']):
    a = row['score']['by_fold']
    b = row['greedy']['by_fold']
    c = [b[j] if r in pick else a[j] for j,pick in enumerate(selected_greedy)]
    values = [mean(x[k] for x in group) for group in [a,b,c] for k in (0,1)]
    delta_sd = [stdev(x[k]-y[k] for x,y in zip(c,a)) for k in (0,1)]
    print(r,sum(r in pick for pick in selected_greedy),
          *[round(float(x),5) for x in values+delta_sd],sep=',')
decisions = [(row['greedy']['by_fold'][j],row['score']['by_fold'][j]) for j,sel in enumerate(selected_greedy)
             for r,row in enumerate(g['budgets']) if r in sel]
for k in (0,1):
    print(['logit error','accuracy'][k],'lower, equal, higher at accepted switches',
          [sum((x[k]>y[k])-(x[k]<y[k])==sign for x,y in decisions) for sign in (-1,0,1)])

# Distinguish reported exposed stages from the ID-ordered intermediate ranks.
exposed_distinct = exposed_wins = interior_distinct = interior_wins = 0
for j,cal in enumerate(g['calibrations']):
    a,b = (masks(cal['orders'][m]) for m in ['score','flag'])
    diff = {r for r in range(len(a)) if a[r]!=b[r]}
    ranks = set(cal['ranks'])
    assert all(b[r]==frozenset(cal['profile'][r][1]) for r in ranks)
    margin = [row['score']['train_by_fold'][j][0]-row['flag']['train_by_fold'][j][0]
              for row in g['budgets']]
    wins = {r for r in diff if margin[r]>0}
    exposed_distinct+=len(diff&ranks)
    interior_distinct+=len(diff-ranks)
    exposed_wins+=len(wins&ranks)
    interior_wins+=len(wins-ranks)
    for r in wins:
        assert r not in ranks and {r-1,r+1}<=ranks
        assert margin[r-1]<0 and margin[r+1]<0
        # The previous static mask is forced. All possible intermediate
        # flag masks must lie inside the next exposed flag mask.
        missing = a[r-1]-b[r+1]
        assert missing=={1,6}
        print('Fold',j+1,'interior win at',r,'cannot include forced previous static prefix under either refinement. Missing',sorted(missing))
print('exposed distinct/wins',exposed_distinct,exposed_wins,'refined distinct/wins',interior_distinct,interior_wins)
joint = sum(x[0]<y[0] and x[1]>y[1] for x,y in decisions)
regressions = [(j+1,r) for j,sel in enumerate(selected_greedy) for r in sel
               if g['budgets'][r]['greedy']['by_fold'][j][0] > g['budgets'][r]['score']['by_fold'][j][0]
               and g['budgets'][r]['greedy']['by_fold'][j][1] < g['budgets'][r]['score']['by_fold'][j][1]]
print('Joint greedy wins on held-out metrics:',joint,'joint regressions (fold,rank):',regressions)
assert joint==18 and regressions==[(2,8)]
