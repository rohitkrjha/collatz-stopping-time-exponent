#!/usr/bin/env python3
"""the constants of Theorem 2 for c^{(s)}(p) = log2 Q_{2,p}(s)/s, in INTERVAL arithmetic
(mpmath iv, 400 bits), from the counts N_K.   For a pair (v+, v-) of rationals:
   p± = (1+v±)/theta,  mu+ = chi'(v+),  mu- = -chi'(v-),  I = min(chi(v±) - v± chi'(v±)),  g = A + 4I, A = 1 - c(beta),
   exponent = (4H(beta) - g)/3.
Checks (all with interval bounds):  0 <= mu+ <= 1/4,  mu- >= 0,  mu+ + mu- >= 1/4;
outer check (needed when chi_s is only known to be convex on K = [1/2,3/4] in p): with the convex minorant
   chi~(v) = D(p||beta) - (c^{(1)}(p) - c^{(s)}(beta))/4  <= chi_s(v)   (c^{(s)} <= c^{(1)} = log2(1+(2p-1)^4)),
   at p = 3/4:  chi~ >= both lines and chi~' >= both slopes;   at p = 1/2:  chi~ >= both lines and chi~' <= both slopes.
Usage: python3 -B constants.py [s ...]      (s = 0 means c == 0)
"""
import sys
from fractions import Fraction as Fr
from mpmath import iv, mp, mpf
from poly import load_N

iv.prec = 400
mp.prec = 400
LN2 = iv.log(2)
THETA = iv.log(3) / LN2
BETA = 1 / THETA

def log2(x):
    return iv.log(x) / LN2

class Flat:
    """c^{(s)} from the counts N_K (s >= 1), or c == 0 (s = 0)."""
    def __init__(self, s):
        self.s = s
        self.N = load_N(s) if s >= 1 else None
    def QQ1(self, p):
        """(Q(p), Q'(p)) for an interval p inside (0,1); positive-term form."""
        if self.s == 0:
            return iv.mpf(1), iv.mpf(0)
        d = 4 * self.s
        q = 1 - p
        # powers
        pp = [iv.mpf(1)]
        qq = [iv.mpf(1)]
        for _ in range(d):
            pp.append(pp[-1] * p)
            qq.append(qq[-1] * q)
        Q = iv.mpf(0)
        Q1 = iv.mpf(0)
        for K, nk in enumerate(self.N):
            if nk == 0:
                continue
            Q += nk * pp[K] * qq[d - K]
            if K >= 1:
                Q1 += nk * K * pp[K - 1] * qq[d - K]
            if K <= d - 1:
                Q1 -= nk * (d - K) * pp[K] * qq[d - K - 1]
        sc = iv.mpf(2) ** self.s
        return sc * Q, sc * Q1
    def c(self, p):
        if self.s == 0:
            return iv.mpf(0)
        return log2(self.QQ1(p)[0]) / self.s
    def c1(self, p):
        """dc/dp"""
        if self.s == 0:
            return iv.mpf(0)
        Q, Q1 = self.QQ1(p)
        return Q1 / (Q * self.s * LN2)

def D(p):
    return p * log2(p / BETA) + (1 - p) * log2((1 - p) / (1 - BETA))

def D1(p):
    return log2(p / BETA) - log2((1 - p) / (1 - BETA))

def H(p):
    return -p * log2(p) - (1 - p) * log2(1 - p)

def c4(p):
    b = 2 * p - 1
    return log2(1 + b ** 4)

def c4_1(p):
    b = 2 * p - 1
    return 8 * b ** 3 / ((1 + b ** 4) * LN2)

def lo(x): return mpf(x.a)
def hi(x): return mpf(x.b)

def constants(fl, vp, vm, verbose=True):
    """vp, vm: Fractions.  Returns dict of intervals and booleans."""
    cb = fl.c(BETA)
    A = 1 - cb
    out = {}
    res = {}
    for name, v in (("+", vp), ("-", vm)):
        v = iv.mpf(v.numerator) / v.denominator
        p = (1 + v) / THETA
        chi = D(p) - (fl.c(p) - cb) / 4
        chi1 = (D1(p) - fl.c1(p) / 4) / THETA          # d chi / d v
        res[name] = (v, p, chi, chi1, chi - v * chi1)
    mup = res["+"][3]
    mum = -res["-"][3]
    icp = res["+"][4]
    icm = res["-"][4]
    I_lo = min(lo(icp), lo(icm))                      # rigorous lower bound of I
    I_hi = min(hi(icp), hi(icm))
    I = iv.mpf([I_lo, I_hi])
    g = A + 4 * I
    expo = (4 * H(BETA) - g) / 3
    ok_basic = (lo(mup) >= 0) and (hi(mup) <= mpf(1) / 4) and (lo(mum) >= 0) and (lo(mup + mum) >= mpf(1) / 4)
    # outer check with the convex minorant chi~ (uses c^{(1)} = c4 >= c^{(s)})
    ok_outer = True
    margins = []
    for pedge, side in ((iv.mpf(3) / 4, "R"), (iv.mpf(1) / 2, "L")):
        v = THETA * pedge - 1
        chit = D(pedge) - (c4(pedge) - cb) / 4
        chit1 = (D1(pedge) - c4_1(pedge) / 4) / THETA
        for slope in (mup, -mum):
            line = I + slope * v
            m_val = lo(chit - line)
            m_der = lo(chit1 - slope) if side == "R" else lo(slope - chit1)
            margins.append((side, m_val, m_der))
            ok_outer = ok_outer and (m_val > 0) and (m_der > 0)
    out.update(dict(cb=cb, A=A, mup=mup, mum=mum, I=I, g=g, expo=expo, ok_basic=ok_basic, ok_outer=ok_outer,
                    margin=lo(mup + mum) - mpf(1) / 4, pp=res["+"][1], pm=res["-"][1], margins=margins,
                    tangents_inside_K=(lo(res["-"][1]) > mpf(1) / 2 and hi(res["+"][1]) < mpf(3) / 4)))
    return out

def optimal_pair(fl):
    """floating search (mp): mu+ + mu- = 1/4 and equal intercepts; returns (v+, v-) as mp floats."""
    from mpmath import findroot
    def chi1(v):
        p = (1 + iv.mpf(v)) / THETA
        return mpf(((D1(p) - fl.c1(p) / 4) / THETA).mid)
    def icpt(v):
        p = (1 + iv.mpf(v)) / THETA
        cb = fl.c(BETA)
        chi = D(p) - (fl.c(p) - cb) / 4
        c1 = (D1(p) - fl.c1(p) / 4) / THETA
        return mpf((chi - iv.mpf(v) * c1).mid)
    def vminus(vp):
        target = -(mpf(1) / 4 - chi1(vp))
        a, b = mpf("-0.3"), mpf("-1e-6")
        for _ in range(200):
            m = (a + b) / 2
            if chi1(m) < target: a = m
            else: b = m
        return (a + b) / 2
    a, b = mpf("0.02"), mpf("0.12")
    for _ in range(120):
        m = (a + b) / 2
        if icpt(m) - icpt(vminus(m)) > 0: a = m      # intercept at v+ decreases with v+
        else: b = m
    vp = (a + b) / 2
    return vp, vminus(vp)

REF_PAIRS = {3: ("0.05986", "-0.05772"), 4: ("0.05864", "-0.05686"), 6: ("0.05680", "-0.05557"), 8: ("0.05549", "-0.05469"),
            10: ("0.05455", "-0.05409"), 12: ("0.05385", "-0.05365"), 14: ("0.05332", "-0.05332"),
            1: ("0.06457", "-0.06110"), 2: ("0.06195", "-0.05919")}

def show(x, d=22):
    from mpmath import nstr
    return nstr(mpf(x.mid), d) + " ±" + nstr(mpf(x.delta) / 2, 2)

if __name__ == "__main__":
    from mpmath import nstr, floor, ceil
    ss = [int(a) for a in sys.argv[1:]]
    print(f"theta = {show(THETA)}   beta = {show(BETA)}   H(beta) = {show(H(BETA))}")
    for s in ss:
        fl = Flat(s)
        print(f"--- s = {s} ---  c(beta) = {show(fl.c(BETA))}   A = {show(1 - fl.c(BETA))}")
        pairs = []
        if s in REF_PAIRS:
            pairs.append(("reference pair", Fr(REF_PAIRS[s][0]), Fr(REF_PAIRS[s][1])))
        vp, vm = optimal_pair(fl)
        # round outwards to 5 decimals: v+ up, v- down  (then mu+ + mu- >= 1/4 where chi is convex)
        vpr = Fr(int(ceil(vp * 10 ** 5)), 10 ** 5)
        vmr = Fr(int(floor(vm * 10 ** 5)), 10 ** 5)
        pairs.append(("own pair (optimal, rounded outwards)", vpr, vmr))
        print(f"   optimal pair (floating): v+ = {nstr(vp, 12)}, v- = {nstr(vm, 12)}")
        for name, a, b in pairs:
            r = constants(fl, a, b)
            print(f"   {name}: (v+, v-) = ({float(a):.5f}, {float(b):.5f});  p+ = {nstr(mpf(r['pp'].mid), 8)}, p- = {nstr(mpf(r['pm'].mid), 8)}")
            print(f"      mu+ = {show(r['mup'], 14)}   mu- = {show(r['mum'], 14)}   mu+ + mu- - 1/4 >= {nstr(r['margin'], 6)}")
            print(f"      I = {show(r['I'], 14)}   g = {show(r['g'], 14)}   exponent (4H(beta)-g)/3 = {show(r['expo'], 14)}   <= {nstr(hi(r['expo']), 12)}")
            print(f"      checks: basic (0<=mu+<=1/4, mu->=0, sum>=1/4): {r['ok_basic']};  tangent points inside K=[1/2,3/4]: {r['tangents_inside_K']};"
                  f"  outer check with c^(1): {r['ok_outer']}  (min margins: value {nstr(min(m[1] for m in r['margins']), 4)}, slope {nstr(min(m[2] for m in r['margins']), 4)})")
