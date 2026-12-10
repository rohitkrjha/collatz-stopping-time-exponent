#!/usr/bin/env python3
"""exact integer polynomial arithmetic, Q_{2,p}(s) from the counts N_K, the polynomial
E_s = 4s Q^2 - p(1-p)(Q Q'' - Q'^2), a Sturm chain (sign-correct primitive remainder sequence) and a
Taylor-bound positivity certificate.  Polynomials are lists of Python ints, lowest degree first."""
import json
from fractions import Fraction
from math import gcd, comb

def trim(a):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a

def padd(a, b):
    n = max(len(a), len(b))
    return trim([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)])

def psub(a, b):
    n = max(len(a), len(b))
    return trim([(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0) for i in range(n)])

def pmul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return trim(out)

def pscale(a, c):
    return trim([c * x for x in a])

def pder(a):
    return trim([i * a[i] for i in range(1, len(a))]) if len(a) > 1 else [0]

def peval(a, x):
    """exact value at a Fraction/int x (Horner)."""
    r = 0
    for c in reversed(a):
        r = r * x + c
    return r

def content(a):
    g = 0
    for x in a:
        g = gcd(g, abs(x))
    return g

def load_N(s):
    d = json.load(open(f"nk_s{s}.json"))
    assert d["s"] == s
    return [int(x) for x in d["N"]]

def Q_poly(s, N=None):
    """Q_{2,p}(s) = 2^s sum_K N_K p^K (1-p)^{4s-K} as an integer polynomial in p (degree <= 4s)."""
    if N is None:
        N = load_N(s)
    d = 4 * s
    out = [0] * (d + 1)
    for K, nk in enumerate(N):
        if nk == 0:
            continue
        # p^K (1-p)^{d-K} = sum_j C(d-K, j) (-1)^j p^{K+j}
        for j in range(d - K + 1):
            out[K + j] += nk * comb(d - K, j) * (-1 if j & 1 else 1)
    return trim([(1 << s) * x for x in out])

def E_poly(s, Q):
    """E_s = 4s Q^2 - p(1-p)(Q Q'' - Q'^2)."""
    Q1 = pder(Q); Q2 = pder(Q1)
    inner = psub(pmul(Q, Q2), pmul(Q1, Q1))
    return psub(pscale(pmul(Q, Q), 4 * s), pmul([0, 1, -1], inner))

def prem_signed(A, B):
    """Return R = (positive rational multiple of) rem(A, B) with integer coefficients, primitive.
    Pseudo-division: lc(B)^(dA-dB+1) * A = q*B + prem; rem = prem / lc(B)^(dA-dB+1)."""
    A = trim(A); B = trim(B)
    dA, dB = len(A) - 1, len(B) - 1
    if dA < dB:
        R = A[:]
    else:
        lb = B[-1]
        R = A[:]
        e = dA - dB + 1
        for _ in range(e):
            dR = len(R) - 1
            if dR < dB or R == [0]:
                R = [lb * x for x in R]          # keep the total multiplier lc(B)^e
                continue
            lr = R[-1]
            sh = dR - dB
            R = [lb * x for x in R]
            for i, bc in enumerate(B):
                R[i + sh] -= lr * bc
            assert R[-1] == 0
            R.pop()
            R = trim(R) if R else [0]
        if lb < 0 and (e & 1):
            R = [-x for x in R]
    R = trim(R)
    g = content(R)
    if g > 1:
        R = [x // g for x in R]
    return R

def sturm_chain(P):
    P0 = trim(P)
    g = content(P0)
    P0 = [x // g for x in P0]
    P1 = pder(P0)
    g = content(P1)
    if g > 1:
        P1 = [x // g for x in P1]
    chain = [P0, P1]
    while True:
        R = prem_signed(chain[-2], chain[-1])
        if R == [0]:
            break
        chain.append([-x for x in R])
    return chain

def sign(x):
    return (x > 0) - (x < 0)

def variations(chain, x):
    sg = [sign(peval(P, x)) for P in chain]
    sg = [t for t in sg if t != 0]
    return sum(1 for i in range(len(sg) - 1) if sg[i] != sg[i + 1])

def count_roots(chain, a, b):
    """number of distinct real roots of chain[0] in (a, b]; requires chain[0](a) != 0 != chain[0](b)."""
    assert peval(chain[0], a) != 0 and peval(chain[0], b) != 0
    return variations(chain, a) - variations(chain, b)

def taylor_shift(P, m):
    """coefficients of P(m + h) in h, exact Fractions (m a Fraction)."""
    c = [Fraction(x) for x in P]
    n = len(c)
    out = []
    for i in range(n):
        # synthetic division by (x - m): remainder = next Taylor coefficient
        for j in range(n - 2, i - 1, -1):
            c[j] += m * c[j + 1]
        out.append(c[i])
    return out

def taylor_positive(P, a, b, max_depth=40):
    """Certify P > 0 on [a,b] (Fractions) by bisection: on [m-h, m+h], P >= P(m) - sum_{j>=1} |c_j| h^j.
    Returns (number of intervals used, minimal certified lower bound / P(m) ratio) or raises."""
    stack = [(Fraction(a), Fraction(b), 0)]
    used = 0
    worst = None
    while stack:
        lo, hi, depth = stack.pop()
        m = (lo + hi) / 2
        h = (hi - lo) / 2
        c = taylor_shift(P, m)
        lowb = c[0]
        hp = Fraction(1)
        for j in range(1, len(c)):
            hp *= h
            lowb -= abs(c[j]) * hp
        if lowb > 0:
            used += 1
            r = float(lowb / c[0])
            worst = r if worst is None else min(worst, r)
        else:
            if depth >= max_depth or c[0] <= 0:
                raise RuntimeError(f"positivity NOT certified near {float(m)} (P(m) = {float(c[0]):.3e})")
            stack.append((lo, m, depth + 1))
            stack.append((m, hi, depth + 1))
    return used, worst
