#!/usr/bin/env python3
"""Integer certificate for four prime-power moment estimates.
Dependencies are Python >=3.11, numpy and gmpy2. Do not use -O.
The large ternary case can use several GB of RAM. No floating-point
computations are used to accept an estimate.
"""
from fractions import Fraction as F
from math import isqrt
import json
import sys

import numpy as np
import gmpy2 as gmp

B = 1 << 60
UNIT = 1 << 56
# All sums of masses are <= B. Every coefficient in a convolution
# and in its cyclic folding is <= B**2 < 2**128.

def binary(n, a, b):
    # Count odd inputs of each residue in [0, 2**n).
    assert n <= 30
    counts = np.zeros(1, dtype=np.uint8)
    for _ in range(n):
        t = len(counts)
        z = np.empty(2*t, dtype=np.uint8)
        z[::2] = counts
        z[1::2] = counts[(3*np.arange(t, dtype=np.int64)+2) % t]+1
        counts = z
    tab = np.array([B*a**j*(b-a)**(n-j)//b**n for j in range(n+1)], dtype='<u8')
    return tab[counts]

def ternary(n, a, b):
    # Law of (1+3Z')/2**g with geometric gaps of parameter a/b.
    # Two is a generator modulo 3**j. The check of the first return
    # below makes the calculation independent of that fact.
    law = np.array([B], dtype='<u8')
    for _ in range(n):
        m = len(law)
        N = 3*m
        out = np.zeros(N, dtype='<u8')
        t = 1
        y = 0
        # Propagate lower bounds, warming up before recording a full turn.
        for j in range(160 + 2*m):
            z = int(law[t//3]) if t%3==1 else 0
            y = (a*z + (b-a)*y)//b
            t = (t + N*(t%2))//2
            if j < 2*m:
                assert (t==1) == (j==2*m-1)
            if j >= 160:
                out[t] = y
        law = out
    return law

def pack(x):
    y = np.zeros((len(x),2), dtype='<u8')
    y[:,0] = x
    return gmp.mpz.from_bytes(memoryview(y).cast('B'), 'little')

def convolve(x, plus):
    N = len(x)
    z = pack(x)
    if plus:
        t = z*z
    else:
        reverse = np.roll(x[::-1],1)
        t = z*pack(reverse)
        del reverse
    del z
    # Keep the upper 64 bits in each slot. Adding both floors
    # costs < 2 units, each of size N/2**56 in the density.
    data = t.to_bytes(32*N,'little')
    del t
    m = np.frombuffer(data, dtype='<u8')[1::2]
    top = m[:N]+m[N:]
    if N <= 2500:
        for j in range(N):
            z = sum(int(x[i])*int(x[(j-i if plus else i-j)%N]) for i in range(N))
            assert 0 <= z-(int(top[j])<<64) < (2<<64)
    return top

def approximation(law, plus):
    N = len(law)
    # Integer nonnegative lower masses. The total cannot exceed B by
    # construction, so the uint64 sum does not wrap.
    deficit = B-int(law.sum(dtype=np.uint64))
    assert 0 <= deficit <= B
    largest = int(law.max())
    # The missing probability mass costs at most twice the deficit
    # times an upper bound on a single point probability.
    error = 2 + (2*deficit*(largest+deficit) + (1<<64)-1)//(1<<64)
    h = convolve(law, plus)
    assert int(h.max()) + error < (1<<61)
    return h,error,deficit,largest

def bound_two(h, e, P):
    N = len(h)
    a,b = np.split(h.astype(np.int64), 2)
    m = a+b+2*e
    t = np.abs(a-b)+e
    del a,b
    m.sort()
    t.sort()
    # Both m and t below are in density units N/(2*UNIT).
    # Upper Riemann sums for the decreasing rearrangements.
    accum = 0
    first = 0
    while first < N//2:
        length = min(N//2-first, max(1, first//2048))
        j = N//2-1-first
        M,T = int(m[j]), int(t[j])
        # Sum of binom(P,i) M**(P-i) T**i over even i >= 2.
        v = ((M+T)**P+(M-T)**P)//2 - M**P
        accum += length*v
        first += length
    return F(2*accum,N)*F(N,2*UNIT)**P

def squares(a):
    # Split each entry into limbs of 16 bits. Each dot product
    # below is < 2**62 when n <= 3**17.
    assert len(a) < 1<<30
    a = np.abs(a)
    ans=0
    for i in range(4):
        x = (a>>(16*i))&65535
        for j in range(i+1):
            y = (a>>(16*j))&65535
            ans += int(np.dot(x,y)) << (16*(i+j)+int(i!=j))
    return ans

def bound_three(h, e):
    # Use the sum convolution. Its top-level squared L2 norm
    # agrees with that of the difference by Parseval.
    N = len(h)
    a,b,c = np.split(h.astype(np.int64),3)
    sums = squares(a-b)+squares(a-c)+squares(b-c)
    square = F(sums,3*N)
    # Integer upper bound on the norm, followed by the triangle inequality.
    v = isqrt(square.numerator//square.denominator) + 1
    assert v*v >= square
    return F(N*(v+e),UNIT)**2

def run(base,n,a,b,P):
    assert 0<a<b and base in (2,3) and (base==2 or P==2)
    law = (binary if base==2 else ternary)(n,a,b)
    h,e,d,m = approximation(law, base==3)
    del law
    S = bound_two(h,e,P) if base==2 else bound_three(h,e)
    lo,hi=0,10**12
    def check(z):
        return z*(10**12+z)**(n-1)*S.denominator>=S.numerator*10**(12*n)
    assert check(hi)
    while hi-lo>1:
        j=(hi+lo)//2
        if check(j): hi=j
        else: lo=j
    assert check(hi) and not check(lo)
    print(json.dumps(dict(base=base,n=n,a=a,b=b,P=P,deficit=d,largest=m,error=e,
                          S=str(S),rho=hi)), flush=True)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Assertions are required')
    for arg in sys.argv[1:] or ['2,21,5747,10000,20','2,23,129,200,6',
                                '3,16,127,200,2','2,18,301,500,3']:
        run(*map(int,arg.split(',')))
