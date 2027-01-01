"""Independent raw-row projection checks for the exact GLP reference."""
from fractions import Fraction as Q
from itertools import combinations, permutations
from math import prod
import sys
import guarded_lattice_pruning as glp


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def residual(x,basis):
    # Project in sample space, without H, its inverse or a matrix solve.
    return tuple(xi - sum(q[i]*Q(dot(x,q),dot(q,q)) for q in basis)
                 for i,xi in enumerate(x))


def orthogonal(vectors):
    basis = []
    for x in vectors:
        q = residual(x,basis)
        assert dot(q,q)>0
        basis.append(q)
    return basis


def identity(d):
    return tuple(tuple(int(i==j) for j in range(d)) for i in range(d))


def singletons(d):
    return tuple((i,) for i in range(d))


def check(label,X,W,groups):
    columns = tuple(zip(*X))
    N,d,n = len(X),len(columns),len(groups)
    H = tuple(tuple(Q(dot(a,b),N) for a in columns) for b in columns)
    targets = [tuple(dot(w,x) for x in X) for w in W]
    scales = [dot(c,c) for c in zip(*W)]
    oracle,volumes = {},{}
    for r in range(n+1):
        for mask in combinations(range(n),r):
            deleted = {i for j in mask for i in groups[j]}
            kept = tuple(i for i in range(d) if i not in deleted)
            basis = orthogonal(columns[i] for i in kept)
            errors = tuple(residual(t,basis) for t in targets)
            loss = Q(sum(dot(e,e) for e in errors),N)
            oracle[mask] = loss
            q = orthogonal(columns[i] for i in sorted(deleted))
            volumes[mask] = prod(Q(dot(x,x),N) for x in q)*prod(scales[i] for i in deleted)
            ids,weights,actual = glp.refit(W,H,tuple(sorted(deleted)))
            assert kept==ids and actual==loss and len(weights)==len(W)
            for t,e,w in zip(targets,errors,weights,strict=True):
                assert tuple(a-dot(w,tuple(x[i] for i in kept)) for a,x in zip(t,X))==e

    # Test every possible supporting chord, independent of the incremental hull.
    best = [min((v,m) for m,v in volumes.items() if len(m)==r) for r in range(n+1)]
    delta = tuple(v for v,m in best)
    exposed = tuple(m for h,(v,m) in enumerate(best) if all(
        v**(b-a)<delta[a]**(b-h)*delta[b]**(h-a)
        for a in range(h) for b in range(h+1,n+1)))
    order = tuple(j for a,b in zip(exposed,exposed[1:]) for j in sorted(set(b)-set(a)))
    assert glp.exact_flag(W,H,groups)==(order,exposed,delta)
    static = tuple(sorted(range(n), key=lambda j:(oracle[(j,)],j)))
    assert glp.static_order(W,H,groups)==(static,tuple(oracle[(j,)] for j in range(n)))
    # Greedy comparison uses only independently measured projections.
    greedy = ()
    while len(greedy)<n:
        _,j = min((oracle[tuple(sorted(greedy+(j,)))], j) for j in range(n) if j not in greedy)
        greedy += (j,)
    def curve(path):
        return tuple(oracle[tuple(sorted(path[:r]))] for r in range(n+1))
    print(label,'masks',len(oracle),'exposed',exposed,'N',N)
    for mode in ('two_pass','segment'):
        p = glp.plan(W,H,groups,range(n+1),guard=mode)
        assert p.static_losses==curve(static) and p.candidate_losses==curve(order)
        assert p.losses==curve(p.order)
        for r in range(n+1):
            assert set(p.order[:r]) in (set(order[:r]),set(static[:r]))
            assert p.fits[r][2]==p.losses[r]<=p.static_losses[r]
            mask = tuple(i for j in p.order[:r] for i in groups[j])
            assert p.fits[r]==glp.refit(W,H,mask)
        if mode=='two_pass':
            chosen = p.order
        else:
            segment = p.order
    for name,path in [('static',static),('flag',order),('segment',segment),
                      ('two-pass',chosen),('greedy',greedy)]:
        print(' ',name,path,'sum squared error across rows',*[str(x*N) for x in curve(path)])
    return len(oracle),curve(chosen),curve(greedy)


def forwards(X,W,bias):
    d=len(W[0])
    args = identity(d),(0,)*d,W,(bias,),X
    for b in range(d):
        net,p = glp.compact_network(*args,b)
        assert len(net.producer_weights)==len(net.consumer_weights[0])==d-b
        mse = sum((net(x)[0]-bias-dot(W[0],x))**2 for x in X)/len(X)
        assert mse==p.losses[b]
        print(' width',d,'budget',b,'kept',p.fits[b][0],'MSE',mse,'weights',(d-b)*(d+1))
    return args


def run():
    D = ((1,0,2),)*2 + ((1,0,1),(1,0,0)) + ((0,1,0),)*3
    w = ((1,1,1),)
    total,a,g = check('D',D,w,singletons(3))
    assert a==g
    args=forwards(D,w,5)
    x=(0,2,0)
    y0=glp.compact_network(*args,0)[0](x)[0]
    ys=glp.compact_network(*args,2,candidate=None)[0](x)[0]
    yq=glp.compact_network(*args,2)[0](x)[0]
    assert (y0,ys,yq)==(7,7,5)
    print('Off-calibration probe',x,'original, static, two-pass:',y0,ys,yq)
    C = ((1,0,1,0),)+((0,0,1,0),)*2+((0,1,0,1),)*3+((0,0,0,2),)
    for sign in (-1,1):
        count,a,g = check('C'+str(sign),C,((1,1,sign,1),),singletons(4))
        assert a==g
        total += count
    # Deliberately favorable fixed witness. No held-out claim.
    E = tuple(x+(0,0) for x in ((2,2,0),(1,1,1),(1,0,1),(0,3,3))+
              ((0,1,1),)*2+((0,0,1),)*3)
    E += tuple((0,0,0)+x for x in ((4,4),(2,2),(2,2),(0,2),(0,2)))
    w = ((1,1,-1,1,1),)
    count,a,g = check('E',E,w,singletons(5))
    assert (a[2]*14,g[2]*14,a[3]*14,g[3]*14)==(Q(79,4),10,20,Q(335,16))
    total += count
    forwards(E,w,0)
    # Relabel groups, keeping the underlying five physical columns fixed.
    HE=tuple(tuple(dot(a,b) for a in zip(*E)) for b in zip(*E))
    for perm in permutations(range(5)):
        p=glp.plan(w,HE,tuple((i,) for i in perm),[3])
        assert tuple(sorted(perm[j] for j in p.order[:3]))==(0,1,2)
        assert tuple(sorted(p.candidate_order[:3])) in p.exposed_masks
        assert p.static_losses[3]==Q(103,4) and p.losses[3]==p.candidate_losses[3]==20
    print('E strict rank-three improvement retained for all 120 group labelings.')
    X = identity(8)+((0,1,2,1,-1,2,4,0),(3,-1,5,0,0,1,1,3),(1,1,0,2,1,2,-1,0))
    W = ((1,0,3,-2,1,Q(1,2),1,-1),(0,2,0,1,Q(2,3),-2,1,1))
    for groups in (singletons(8),((7,0),(5,2),(6,3),(1,4)),((2,6,0,4),(5,3,1,7))):
        total += check('multi-output',X,W,groups)[0]
    print('Passed for',total,'mask and fixture combinations.')


if __name__=='__main__':
    if not __debug__:
        sys.exit("Run without -O so checks are enabled.")
    run()
