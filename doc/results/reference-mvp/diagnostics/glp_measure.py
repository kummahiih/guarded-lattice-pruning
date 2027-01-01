"""Small deterministic CPU diagnostics for the exact GLP reference. See README.md."""
from fractions import Fraction
from statistics import median
import platform
import sys
import timeit
import tracemalloc
import cProfile
import pstats

import guarded_lattice_pruning as glp

I = ((1,0,0), (0,1,0), (0,0,1))
ROWS = ((1,0,2),)*2 + ((1,0,1),(1,0,0)) + ((0,1,0),)*3
D = (I,(0,0,0),((1,1,1),),(5,),ROWS)


def stats(fn, count=1, repeats=5, scale=1000):
    """Median, min, max in ms by default. Warm up before timing."""
    fn()
    samples = [elapsed * scale/count for elapsed in timeit.repeat(fn, number=count, repeat=repeats)]
    return [round(x, 4) for x in (median(samples), min(samples), max(samples))]


def case(d, n):
    assert d % n == 0
    v = tuple((3*i+2)%7-3 for i in range(d))
    H = tuple(tuple((i+1)*(i==j) + 1 + v[i]*v[j] for j in range(d)) for i in range(d))
    W = ((1,)*d, tuple((5*i+1)%7-3 for i in range(d)))
    groups = tuple(tuple(range(g,d,n)) for g in range(n))
    return W,H,groups


def timings():
    print('All timings in [median, min, max]. Plans in ms, one requested midpoint budget.')
    for d,n in [(4,4),(6,6),(8,8),(9,9),(12,12),(16,16),(24,24),(16,8),(24,8),(32,8)]:
        args = case(d,n)
        kwargs = dict(budgets=(n//2,))
        default = glp.plan(*args, **kwargs)
        fallback = default.candidate_order is None
        static = stats(lambda: glp.plan(*args, **kwargs, candidate=None))
        standard = stats(lambda: glp.plan(*args, **kwargs))
        print('d', d, 'n', n, 'static', static, 'default', standard,
              'fallback', fallback, 'different masks', None if fallback else
              sum(set(default.static_order[:r])!=set(default.candidate_order[:r]) for r in range(n+1)),
              flush=True)
    for d,n in [(8,8),(24,24),(24,8)]:
        args = case(d,n)
        result = glp.plan(*args, [n//2])
        S,F = result.static_order, result.candidate_order
        base = stats(lambda: glp.static_order(*args))
        curve = stats(lambda: glp.loss_curve(*args,S))
        fit = stats(lambda: glp.refit(args[0],args[1],tuple(i for g in result.order[:n//2] for i in args[2][g])))
        all_ranks = stats(lambda: glp.plan(*args,range(n+1)))
        print('d',d,'n',n,'components in ms. static scores',base,'one curve',curve,
              'one final fit',fit,'all-ranks plan',all_ranks)
        if F is not None:
            flag = stats(lambda:glp.exact_flag(*args))
            other = stats(lambda:glp.loss_curve(*args,F))
            guard = stats(lambda:glp.two_pass_guard(S,F,result.static_losses,result.candidate_losses),
                          count=2000,scale=1_000_000)
            print('flag ms',flag,'candidate curve ms',other,'guard MICROseconds',guard)
        print('orders', S,F, 'selected',result.order,flush=True)


def profile():
    for d,n in [(8,8),(24,24),(24,8)]:
        args = case(d,n)
        p = cProfile.Profile()
        p.runcall(glp.plan,*args,[n//2])
        log = pstats.Stats(p)
        print('d',d,'n',n,'profile total seconds',round(log.total_tt,4))
        for (file,line,name),(cc,nc,tt,ct,_) in sorted(log.stats.items()):
            if name in ('refit','factor_spd','static_order','loss_curve','exact_flag','two_pass_guard','_scaled_determinant','exact_matrices'):
                print(' ',name,'calls',nc,'inclusive %',round(100*ct/log.total_tt,3))


def network():
    original = glp.compact_network(*D,0)[0]
    static = glp.compact_network(*D,2,candidate=None)[0]
    guarded = glp.compact_network(*D,2)[0]
    for label,model in [('original',original), ('static',static), ('two-pass',guarded)]:
        print(label,'microseconds/row, seven rows per loop',
              stats(lambda:tuple(model(x) for x in ROWS),count=1000,repeats=9,scale=1_000_000/7))
    print('D compact_network total ms',stats(lambda:glp.compact_network(*D,2),count=20,repeats=9))
    for scale in (10,100,1000):
        rows = ROWS*scale
        tracemalloc.start()
        H = original.calibration_moment(rows)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert H[0][0] == Fraction(4,7)
        print('D calibration',len(rows),'rows, peak Python bytes',peak)


if __name__ == '__main__':
    if not __debug__:
        sys.exit("Run without -O so checks are enabled.")
    print(platform.python_implementation(),platform.python_version(),platform.machine())
    timings()
    network()
    profile()
