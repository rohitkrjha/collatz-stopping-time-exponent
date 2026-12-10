#!/usr/bin/env python3
"""the flatness function  c^_s(p) = log2(1 + S_s(p)),  S_s(p) = Q_{2,p}(s) - Q_{2,p}(s-1)  (Theorem 3).
 (1) S_s as an exact integer polynomial; exact test of  S_n <= Q(n-m) S_m  and  Q(n) <= Q(m)(1+S_m)^{n-m}  at rational p;
 (2) certificate (Sturm + Taylor) of  E^_s := 4(1+S)^2 - p(1-p)((1+S)S'' - S'^2) > 0  on K = [1/2,3/4]
     (convexity of chi for c^_s on K);
 (3) constants in interval arithmetic (400 bits) and the outer check with c^(1) outside K.
Usage: python3 -B flatness.py s [s ...]      (needs nk_s<s>.json and nk_s<s-1>.json)"""
import sys, time
from fractions import Fraction as Fr
from mpmath import iv, mpf, nstr, floor, ceil
from poly import *
import constants as C

class FlatHat:
    def __init__(self, s):
        self.s = s
        self.f1 = C.Flat(s)
        self.f0 = C.Flat(s - 1) if s >= 2 else None
    def SS1(self, p):
        Q, Q1 = self.f1.QQ1(p)
        if self.f0 is None:
            return Q - 1, Q1
        R, R1 = self.f0.QQ1(p)
        return Q - R, Q1 - R1
    def c(self, p):
        S, _ = self.SS1(p)
        return C.log2(1 + S)
    def c1(self, p):
        S, S1 = self.SS1(p)
        return S1 / ((1 + S) * C.LN2)

def S_poly(s):
    Q = Q_poly(s)
    R = Q_poly(s - 1) if s >= 2 else [1]
    return psub(Q, R)

def Ehat_poly(S):
    S1 = pder(S); S2 = pder(S1)
    onepS = padd([1], S)
    inner = psub(pmul(onepS, S2), pmul(S1, S1))
    return psub(pscale(pmul(onepS, onepS), 4), pmul([0, 1, -1], inner))

def exact_tests(nmax):
    """S_n <= Q(n-m) S_m (1 <= m < n <= nmax) and Q(n) <= Q(m)(1+S_m)^(n-m), exact rationals."""
    Qs = {0: [1]}
    for n in range(1, nmax + 1):
        Qs[n] = Q_poly(n)
    cnt = 0
    worst = 0.0
    for p in (Fr(5, 8), Fr(2, 3), Fr(3, 5), Fr(1, 2) + Fr(1, 100), Fr(3, 4), Fr(1, 5), Fr(9, 10)):
        Qv = {n: peval(Qs[n], p) for n in Qs}
        Sv = {n: Qv[n] - Qv[n - 1] for n in range(1, nmax + 1)}
        for n in range(2, nmax + 1):
            assert Sv[n] >= 0
            for m in range(1, n):
                assert Sv[n] <= Qv[n - m] * Sv[m], ("S", n, m, p)
                assert Qv[n] <= Qv[m] * (1 + Sv[m]) ** (n - m), ("Q", n, m, p)
                if Sv[m] > 0:
                    worst = max(worst, float(Sv[n] / (Qv[n - m] * Sv[m])))
                cnt += 2
    # control: the top-level corollary must not contradict the diagonal lower bound Q(n) >= ((1+b^2)^2/2)^n,
    # i.e. 1 + S_s(p) >= (1+b^2)^2/2 for every s  (non-trivial for |b| > 0.6436)
    ctl = []
    for p in (Fr(9, 10), Fr(19, 20), Fr(99, 100), Fr(1, 20)):
        b2 = (2 * p - 1) ** 2
        diag = (1 + b2) ** 2 / 2
        Qv = {n: peval(Qs[n], p) for n in Qs}
        ratios = []
        for s in range(1, nmax + 1):
            one_plus_S = 1 + Qv[s] - Qv[s - 1]
            assert one_plus_S >= diag, ("control", p, s)
            assert Qv[s] >= diag ** s
            ratios.append(float(one_plus_S / diag))
        ctl.append((str(p), float(diag), min(ratios), ratios[-1]))
    print("control (diagonal lower bound): for p in 9/10, 19/20, 99/100, 1/20 and all s <= %d: 1 + S_s(p) >= (1+b^2)^2/2 and "
          "Q(s) >= ((1+b^2)^2/2)^s hold exactly;  (p, diagonal rate, min ratio, ratio at s=%d): %s" % (nmax, nmax, ctl), flush=True)
    return cnt, worst

if __name__ == "__main__":
    ss = [int(a) for a in sys.argv[1:]]
    t0 = time.time()
    cnt, worst = exact_tests(min(22, max(ss)))
    print(f"exact tests of S_n <= Q(n-m)S_m and Q(n) <= Q(m)(1+S_m)^(n-m), n <= {min(22, max(ss))}, 7 rational p: {cnt} inequalities, "
          f"no violation; max S_n/(Q(n-m)S_m) = {worst:.6f}   [{time.time()-t0:.0f}s]", flush=True)
    for s in ss:
        t0 = time.time()
        S = S_poly(s)
        assert peval(S, Fr(1, 2)) == 0 and peval(S, 0) == (1 << s) - (1 << (s - 1) if s >= 2 else 1)
        E = Ehat_poly(S)
        assert peval(E, Fr(1, 2)) == 4
        ch = sturm_chain(E)
        rK = count_roots(ch, Fr(1, 2), Fr(3, 4))
        used, wr = taylor_positive(E, Fr(1, 2), Fr(3, 4))
        print(f"--- s = {s} ---  deg S = {len(S)-1}, deg E^ = {len(E)-1}; E^(1/2) = 4; distinct real roots of E^_s in (1/2,3/4]: {rK}; "
              f"Taylor certificate on [1/2,3/4]: {used} interval(s), min bound/value {wr:.3g}   [{time.time()-t0:.0f}s]", flush=True)
        assert rK == 0
        fl = FlatHat(s)
        Sb, _ = fl.SS1(C.BETA)
        print(f"   S_s(beta) = {C.show(Sb, 12)}   c^_s(beta) = {C.show(fl.c(C.BETA), 12)}   (c^(1)(beta) = {C.show(C.c4(C.BETA), 8)})")
        vp, vm = C.optimal_pair(fl)
        for digits in (5, 7):
            vpr = Fr(int(ceil(vp * 10 ** digits)), 10 ** digits); vmr = Fr(int(floor(vm * 10 ** digits)), 10 ** digits)
            r = C.constants(fl, vpr, vmr)
            print(f"   pair (v+, v-) = ({float(vpr):.{digits}f}, {float(vmr):.{digits}f});  p+ = {nstr(mpf(r['pp'].mid), 9)}, p- = {nstr(mpf(r['pm'].mid), 9)}")
            print(f"      mu+ = {C.show(r['mup'], 14)}   mu- = {C.show(r['mum'], 14)}   mu+ + mu- - 1/4 >= {nstr(r['margin'], 6)}")
            print(f"      I = {C.show(r['I'], 14)}   g = {C.show(r['g'], 14)}   exponent (4H(beta)-g)/3 = {C.show(r['expo'], 14)}   <= {nstr(C.hi(r['expo']), 12)}")
            print(f"      checks: basic: {r['ok_basic']};  tangent points inside K: {r['tangents_inside_K']};  outer check with c^(1): {r['ok_outer']}"
                  f"  (min margins: value {nstr(min(m[1] for m in r['margins']), 4)}, slope {nstr(min(m[2] for m in r['margins']), 4)});"
                  f"  c^_s(beta) < c^(1)(beta): {C.hi(fl.c(C.BETA)) < C.lo(C.c4(C.BETA))}   [{time.time()-t0:.0f}s]", flush=True)
