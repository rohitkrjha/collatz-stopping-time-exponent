"""Direct small cases for the moment computations, independent of the packed arithmetic."""
from fractions import Fraction as F
from math import comb
import regenerate as gen


def exact_binary(n, r):
    law = []
    for x in range(2**n):
        p = F(1)
        for _ in range(n):
            if x & 1:
                x = (3*x+1)//2
                p *= r
            else:
                x //= 2
                p *= 1-r
        law.append(p)
    return law


def exact_ternary(n, r):
    # Sum geometric gaps by period, instead of iterating lower bounds.
    law = [F(1)]
    for j in range(1, n+1):
        N = 3**j
        period = 2*(N//3)
        z = [F(0)]*N
        for g in range(1,period+1):
            mass = r*(1-r)**(g-1)/(1-(1-r)**period)
            for i,p in enumerate(law):
                z[((1+3*i)*pow(2,-g,N))%N] += mass*p
        law = z
    return law


def direct(law, P, q):
    N = len(law)
    f = [N*sum(p*law[(i-j)%N] for i,p in enumerate(law)) for j in range(N)]
    k = N//q
    means = [sum(f[i::k])/q for i in range(k)]
    if q == 3:
        return sum(x*x for x in f)/N - sum(x*x for x in means)/k
    diffs = sorted(abs(f[i]-means[i]) for i in range(k))
    return sum(comb(P,j)*x**j*y**(P-j) for x,y in zip(diffs,sorted(means))
               for j in range(2,P+1,2))/k


def test(q, n, a, b, P):
    exact = (exact_binary if q == 2 else exact_ternary)(n,F(a,b))
    assert sum(exact)==1
    raw = (gen.binary if q == 2 else gen.ternary)(n,a,b)
    assert all(F(int(t),gen.B)<=p for t,p in zip(raw,exact))
    # At these sizes convolve() also compares every folded coefficient
    # with a direct integer sum.
    h,e,_,_ = gen.approximation(raw, q==3)
    bound = gen.bound_two(h,e,P) if q==2 else gen.bound_three(h,e)
    assert direct(exact,P,q)<=bound
    print(f"level {n}, q={q}, P={P}: exact small case OK")


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    for row in [(2,7,5747,10000,20),(2,8,129,200,6),
                (3,4,127,200,2),(2,7,301,500,3)]:
        test(*row)
