#!/usr/bin/env python3
"""Theorem 3, general form.  Flatness function  c* = min(c^_s, c^{(s1)}),  c^_s(p) = log2(1 + S_s(p)),
S_s = Q_{2,p}(s) - Q_{2,p}(s-1);  K = [PL, PR] (rational), outer function c^{(s1)} (chi convex on [0,1] for s1 <= 14).
 (1) exact tests of the top-level inequality and its corollary and the diagonal control (once, n <= 22);
 (2) certificate: E^_s = 4(1+S)^2 - p(1-p)((1+S)S'' - S'^2) > 0 on K  (Sturm count on (PL,PR], E^(PL) > 0; and Taylor bounds);
 (3) constants in interval arithmetic; checks (H3), c^_s(beta) <= c^{(s1)}(beta), outer check at PL and PR with
     chi~(v) = D(p||beta) - (c^{(s1)}(p) - c^_s(beta))/4.
Usage: python3 -B theorem3_cert.py [test] s [s ...]"""
import sys, time
from fractions import Fraction as Fr
from mpmath import iv, mpf, nstr, floor, ceil
from poly import *
import constants as C
from flatness import FlatHat, S_poly, Ehat_poly, exact_tests

PL, PR = Fr(11, 20), Fr(7, 10)
S1 = 14

def constants2(fl, fout, vp, vm):
    cb = fl.c(C.BETA)
    A = 1 - cb
    res = {}
    for name, v in (("+", vp), ("-", vm)):
        v = iv.mpf(v.numerator) / v.denominator
        p = (1 + v) / C.THETA
        chi = C.D(p) - (fl.c(p) - cb) / 4
        chi1 = (C.D1(p) - fl.c1(p) / 4) / C.THETA
        res[name] = (v, p, chi, chi1, chi - v * chi1)
    mup = res["+"][3]; mum = -res["-"][3]
    I = iv.mpf([min(C.lo(res["+"][4]), C.lo(res["-"][4])), min(C.hi(res["+"][4]), C.hi(res["-"][4]))])
    g = A + 4 * I
    expo = (4 * C.H(C.BETA) - g) / 3
    ok_basic = (C.lo(mup) >= 0) and (C.hi(mup) <= mpf(1) / 4) and (C.lo(mum) >= 0) and (C.lo(mup + mum) >= mpf(1) / 4)
    inside = (C.lo(res["-"][1]) > mpf(PL.numerator) / PL.denominator) and (C.hi(res["+"][1]) < mpf(PR.numerator) / PR.denominator)
    ok_cb = C.hi(cb) <= C.lo(fout.c(C.BETA))
    ok_outer = True
    margins = []
    for pedge, side in ((PR, "R"), (PL, "L")):
        pe = iv.mpf(pedge.numerator) / pedge.denominator
        v = C.THETA * pe - 1
        chit = C.D(pe) - (fout.c(pe) - cb) / 4
        chit1 = (C.D1(pe) - fout.c1(pe) / 4) / C.THETA
        for slope in (mup, -mum):
            line = I + slope * v
            m_val = C.lo(chit - line)
            m_der = C.lo(chit1 - slope) if side == "R" else C.lo(slope - chit1)
            margins.append((side, m_val, m_der))
            ok_outer = ok_outer and (m_val > 0) and (m_der > 0)
    return dict(cb=cb, A=A, mup=mup, mum=mum, I=I, g=g, expo=expo, ok_basic=ok_basic, inside=inside, ok_cb=ok_cb,
                ok_outer=ok_outer, margins=margins, margin=C.lo(mup + mum) - mpf(1) / 4, pp=res["+"][1], pm=res["-"][1])

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "test":
        t0 = time.time()
        cnt, worst = exact_tests(22)
        print(f"exact tests of S_n <= Q(n-m)S_m and Q(n) <= Q(m)(1+S_m)^(n-m), n <= 22, 7 rational p: {cnt} inequalities, "
              f"no violation; max S_n/(Q(n-m)S_m) = {worst:.6f}   [{time.time()-t0:.0f}s]", flush=True)
        args = args[1:]
    fout = C.Flat(S1)
    for s in map(int, args):
        t0 = time.time()
        S = S_poly(s)
        assert peval(S, Fr(1, 2)) == 0
        E = Ehat_poly(S)
        assert peval(E, Fr(1, 2)) == 4 and peval(E, PL) > 0 and peval(E, PR) > 0
        ch = sturm_chain(E)
        rK = count_roots(ch, PL, PR)
        loc = []
        for i in range(64):
            a, b = Fr(i, 64), Fr(i + 1, 64)
            if peval(E, a) != 0 and peval(E, b) != 0:
                c = count_roots(ch, a, b)
                if c:
                    loc.append((float(a), float(b), c))
        print(f"--- s = {s} ---  deg S = {len(S)-1}, deg E^ = {len(E)-1}; E^(PL), E^(PR) > 0; distinct real roots of E^_s in ({PL},{PR}]: {rK}; "
              f"all real roots in (0,1] lie in: {loc}   [{time.time()-t0:.0f}s]", flush=True)
        assert rK == 0
        used, wr = taylor_positive(E, PL, PR)
        print(f"   Taylor certificate E^_s > 0 on [{PL},{PR}]: {used} interval(s), min bound/value {wr:.3g}   [{time.time()-t0:.0f}s]", flush=True)
        fl = FlatHat(s)
        Sb, _ = fl.SS1(C.BETA)
        print(f"   S_s(beta) = {C.show(Sb, 12)}   c^_s(beta) = {C.show(fl.c(C.BETA), 12)}   c^({S1})(beta) = {C.show(fout.c(C.BETA), 10)}", flush=True)
        vp, vm = C.optimal_pair(fl)
        for digits in (5, 7):
            vpr = Fr(int(ceil(vp * 10 ** digits)), 10 ** digits); vmr = Fr(int(floor(vm * 10 ** digits)), 10 ** digits)
            r = constants2(fl, fout, vpr, vmr)
            print(f"   pair (v+, v-) = ({float(vpr):.{digits}f}, {float(vmr):.{digits}f});  p+ = {nstr(mpf(r['pp'].mid), 9)}, p- = {nstr(mpf(r['pm'].mid), 9)};"
                  f"  S_s(p+) = {nstr(mpf(fl.SS1(r['pp'])[0].mid), 6)}, S_s(p-) = {nstr(mpf(fl.SS1(r['pm'])[0].mid), 6)}")
            print(f"      mu+ = {C.show(r['mup'], 14)}   mu- = {C.show(r['mum'], 14)}   mu+ + mu- - 1/4 >= {nstr(r['margin'], 6)}")
            print(f"      I = {C.show(r['I'], 14)}   g = {C.show(r['g'], 14)}   exponent (4H(beta)-g)/3 = {C.show(r['expo'], 14)}   <= {nstr(C.hi(r['expo']), 12)}")
            print(f"      checks: (H3): {r['ok_basic']};  p+- inside K: {r['inside']};  c^_s(beta) <= c^({S1})(beta): {r['ok_cb']};  outer check: {r['ok_outer']}"
                  f"  (min margins: value {nstr(min(m[1] for m in r['margins']), 4)}, slope {nstr(min(m[2] for m in r['margins']), 4)})   [{time.time()-t0:.0f}s]", flush=True)
