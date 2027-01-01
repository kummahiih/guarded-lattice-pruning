"""Measure guard-only scaling and paired toy inference. No numerical back end."""
from fractions import Fraction
from statistics import median
from itertools import permutations
import sys
import timeit

import guarded_lattice_pruning as glp
from glp_measure import D, ROWS, stats, case


def guard_cost():
    # Pair swaps create many common cuts, both accepted and rejected candidates.
    # This tests the scans with supplied loss vectors only.
    for n in (8,768,4096,11008):
        a,b = tuple(range(n)),tuple(i^1 for i in range(n))
        s = tuple(Fraction(3*i,7) for i in range(n+1))
        f = tuple(Fraction(3*i+[0,-1,0,1][i%4],7) for i in range(n+1))
        expected = tuple((i^1) if i%4<2 else i for i in range(n))
        for guard in (glp.segment_guard,glp.two_pass_guard):
            assert guard(a,b,s,f)==expected
            print('n',n,guard.__name__,'ms median/min/max',
                  stats(lambda:guard(a,b,s,f),count=max(3,18000//n),repeats=7))


def paired():
    nets = [glp.compact_network(*D,0)[0], glp.compact_network(*D,2,candidate=None)[0],
            glp.compact_network(*D,2)[0]]
    def loop(net):
        return tuple(net(x) for x in ROWS)
    timers = [timeit.Timer(lambda m=m:loop(m)) for m in nets]
    for t in timers:
        t.timeit(100)
    times = [[],[],[]]
    for _ in range(3):
        for perm in permutations(range(3)):
            for idx in perm:
                times[idx].append(timers[idx].timeit(250)*1e6/(250*len(ROWS)))
    for title,ts in zip(('original','static','two-pass'),times):
        print(title,'us per row (median, min, max)',median(ts),min(ts),max(ts))
    for title,ts in zip(('static','two-pass'),times[1:]):
        ratios = [a/b for a,b in zip(times[0],ts)]
        print(title,'paired speed ratio vs original (median, min, max)',
              median(ratios),min(ratios),max(ratios))


def refit_counts():
    # Count both internal references to refit, without patching the source.
    for d,n in ((8,8),(24,8),(24,24)):
        masks = []
        args = case(d,n)
        def record(frame,event,arg):
            if event=='call' and frame.f_code is glp.refit.__code__:
                masks.append(frozenset(frame.f_locals['deleted']))
        original = sys.getprofile()
        sys.setprofile(record)
        try:
            p = glp.plan(*args,[n//2])
        finally:
            sys.setprofile(original)
        assert len(masks)==(2*n+2 if p.candidate_order is None else 3*n+3)
        print('d',d,'n',n,'full refit calls',len(masks),'unique masks',len(set(masks)))


if __name__=='__main__':
    if not __debug__:
        sys.exit("Run without -O so checks are enabled.")
    paired()
    guard_cost()
    refit_counts()
