#!/usr/bin/env python3
"""the convexity certificate E_s > 0.
For each s:  (1) Q_{2,p}(s) rebuilt from the counts N_K (nk_s*.json);  Q(0) = Q(1) = 2^s, Q(1/2) = 1 exactly;
             for s <= 8 an independent evaluation at rational p (law of y by the first-letter recursion, Fractions);
             (2) E_s = 4s Q^2 - p(1-p)(QQ'' - Q'^2): own Sturm chain: number of distinct real roots in (0,1], and in
             (1/2,3/4], (2/5,4/5];  E_s(0), E_s(1), E_s(1/2);
             (3) second certificate (no Sturm): Taylor-bound bisection on the same intervals, exact Fractions.
Usage: python3 -B convexity_cert.py 1 2 3 ... """
import sys, time
from fractions import Fraction as Fr
from poly import *

def law_rec(n, p):
    """law of y(W_{<n}) on Z/2^n, by the first letter: y = 2y' (letter 0) or (2y'-1)/3 (letter 1)."""
    q = 1 - p
    mu = [Fr(1)]
    for m in range(1, n + 1):
        M = 1 << m
        half = M >> 1
        new = [Fr(0)] * M
        for a in range(M):
            if a & 1 == 0:
                new[a] = q * mu[a >> 1]
            else:
                new[a] = p * mu[((3 * a + 1) >> 1) % half]
        mu = new
    return mu

def Q_direct(n, p):
    mu = law_rec(n, p)
    M = 1 << n
    f = [Fr(0)] * M
    for a in range(M):
        if mu[a]:
            for b in range(M):
                f[(a + b) % M] += mu[a] * mu[b]
    return M * sum(x * x for x in f)

if __name__ == "__main__":
    for s in map(int, sys.argv[1:]):
        t0 = time.time()
        Q = Q_poly(s)
        assert peval(Q, 0) == 1 << s and peval(Q, 1) == 1 << s and peval(Q, Fr(1, 2)) == 1
        msg = f"s={s}: deg Q = {len(Q)-1}; Q(0)=Q(1)=2^s, Q(1/2)=1 exact OK"
        if s <= 8:
            for p in (Fr(5, 8), Fr(2, 3), Fr(1, 5), Fr(3, 4)):
                assert peval(Q, p) == Q_direct(s, p)
            msg += "; Q(p) == direct Fractions value at p = 5/8, 2/3, 1/5, 3/4"
        print(msg, flush=True)
        print(f"   Q(5/8) = {float(peval(Q, Fr(5,8))):.7f}  Q(2/3) = {float(peval(Q, Fr(2,3))):.7f}  Q(3/5) = {float(peval(Q, Fr(3,5))):.7f}"
              f"  Q(2/5) = {float(peval(Q, Fr(2,5))):.7f}  Q(3/4) = {float(peval(Q, Fr(3,4))):.7f}", flush=True)
        E = E_poly(s, Q)
        e0, e1, eh = peval(E, 0), peval(E, 1), peval(E, Fr(1, 2))
        assert e0 == 4 * s * 4 ** s and e1 == 4 * s * 4 ** s and eh == 4 * s
        ch = sturm_chain(E)
        gdeg = len(ch[-1]) - 1
        r01 = count_roots(ch, Fr(0), Fr(1))
        rc = count_roots(ch, Fr(1, 2), Fr(3, 4))
        rw = count_roots(ch, Fr(2, 5), Fr(4, 5))
        print(f"   E_s: degree {len(E)-1}, E(0)=E(1)=4s*4^s, E(1/2)=4s; Sturm chain length {len(ch)}, gcd degree {gdeg}; "
              f"distinct real roots in (0,1]: {r01};  in (1/2,3/4]: {rc};  in (2/5,4/5]: {rw}   [{time.time()-t0:.1f}s]", flush=True)
        for (a, b) in ((Fr(0), Fr(1)), (Fr(2, 5), Fr(4, 5)), (Fr(1, 2), Fr(3, 4))):
            try:
                used, worst = taylor_positive(E, a, b)
                print(f"   Taylor-bound certificate: E_s > 0 on [{a},{b}] with {used} intervals (min certified bound/value {worst:.3g})   [{time.time()-t0:.1f}s]", flush=True)
            except RuntimeError as ex:
                print(f"   Taylor-bound certificate on [{a},{b}]: FAILED: {ex}", flush=True)
