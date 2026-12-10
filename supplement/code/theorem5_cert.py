#!/usr/bin/env python3
"""certificate for the mixed-moment proposition (mixed moments: E_P <= E_2^{w0} E_Q^{1-w0}, E_2 by the 2-adic/3-adic hybrid, E_Q 2-adically).
INTERVAL arithmetic (mpmath iv, 300 bits) on EXACT input.

Parameters: integers P >= 2, Q >= P;  w0 = (Q-P)/(Q-2) (w0 = 1 if P = Q = 2),  b0 = 2 w0/P,  bQ = (1-w0) Q/P  (b0 + bQ = 1),
            varpi = (P-1)/(2P),  wR = (P-1-w0)/(2P)  (weight of the rise).
Input:  2-adic references (rho_r, eps_r^[2]), (rho_r, eps_r^[Q])  from moments2_n<n0>.jsonl  (rates() of envelope.py: the top-level lemma);
        3-adic references (p'_r, kappa_r) from the certified files (exact fractions Sbar >= S^(3)_k0(p'); kappa_r >= log2 r,
        r^(k0-1)(r-1) >= Sbar verified exactly; the 3-adic lemmas), the references p' being explicit dyadic rationals.
Lines (all affine in p):   lam2_r(p)  = p log2(rho_r/beta) + (1-p) log2((1-rho_r)/(1-beta)) - eps_r^[2]
                           lamQ_r(p)  = the same with eps_r^[Q]
                           lam3_r(p)  = p log2(p'_r/beta) + (1-p) log2((1-p'_r)/(1-beta)) - p kappa_r/4
chi_b = b0 max_r lam2_r + bQ max_r lamQ_r   (cells before the block minimum),   chi_a = b0 max_r lam3_r + bQ max_r lamQ_r   (after it).
Verified:  chi_b(p) >= I - mu- (theta p - 1)  and  chi_a(p) >= I + mu+ (theta p - 1)  on [0,1]  (bisection into rational intervals; on each
interval one pair of references is positive at both endpoints),  0 <= mu+ <= wR, mu- = wR - mu+,  a1 + mu+ >= wR.
Output: g = 1 + I/varpi and the exponent H(beta) - ((P-1)/(P+1)) (g - H(beta)).
Usage: python3 -B theorem5_cert.py P Q cert3file v10file[,v10file...] [margin]"""
import sys, json
from fractions import Fraction as Fr
from math import log2
from mpmath import iv, mp
import envelope as E
iv.prec = 300; mp.prec = 300
ivq = E.ivq; ivlog2 = E.ivlog2; THETA = E.THETA; BETA = E.BETA

def refs3(files):
    best = {}
    for fn in files.split(","):
        for line in open(fn):
            if not line.startswith("{"): continue
            d = json.loads(line)
            pf = Fr(d["p_frac"]); k0 = d["k0"]; Sbar = Fr(d["Sbar"])
            assert Sbar > 0 and 0 < pf < 1
            lo, hi = 0.0, float(Sbar) + 1e-300
            for _ in range(200):
                mid = (lo + hi) / 2
                if mid * (1 + mid) ** (k0 - 1) >= float(Sbar): hi = mid
                else: lo = mid
            x = Fr(hi) * (1 + Fr(1, 10 ** 9)) + Fr(1, 10 ** 40)
            assert x * (1 + x) ** (k0 - 1) >= Sbar, "root verification failed"
            k_iv = ivlog2(1 + ivq(x))
            kap = Fr(int(mp.floor(mp.mpf(k_iv.b) * 10 ** 12)) + 2, 10 ** 12)
            assert ivq(kap).a >= k_iv.b
            if pf not in best or kap < best[pf][0]: best[pf] = (kap, k0, float(Sbar))
    return best

def main():
    P = int(sys.argv[1]); Q = int(sys.argv[2]); f2 = sys.argv[3]; f3 = sys.argv[4]
    margin = float(sys.argv[5]) if len(sys.argv) > 5 else 3e-7
    w0 = Fr(Q - P, Q - 2) if Q > 2 else Fr(1)
    b0 = 2 * w0 / P; bQ = (1 - w0) * Q / P; assert b0 + bQ == 1 and 2 * w0 + Q * (1 - w0) == P
    varpi = Fr(P - 1, 2 * P); wR = (P - 1 - w0) / (2 * P)
    R2 = E.rates(2, f2); RQ = E.rates(Q, f2) if Q != 2 else R2; R3 = refs3(f3)
    print("P = %d  Q = %d  w0 = %s  b0 = %s  bQ = %s  varpi = %s  rise weight wR = %s   (c = %s)" % (P, Q, w0, b0, bQ, varpi, wR, Fr(2 * P, P + 1)))
    print("   2-adic references: %d (file %s);  3-adic references: %d (files %s)" % (len(R2), f2, len(R3), f3))
    print("   3-adic references  p'_r (k0):  kappa_r <= ")
    print("     " + "  ".join("%.4f(%d): %.6f" % (float(p), R3[p][1], float(R3[p][0])) for p in sorted(R3)))
    th = float(mp.log(3) / mp.log(2)); be = 1 / th
    def lines(refs, kind):
        out = []
        for r in sorted(refs):
            A = log2(float(r) / be); B = log2((1 - float(r)) / (1 - be)); e = float(refs[r][0])
            out.append((A - e / 4, B, 0.0) if kind == 3 else (A, B, e))
        return out
    L2 = lines(R2, 2); LQ = lines(RQ, 2); L3 = lines(R3, 3)
    def env(Ls, p): return max(p * A + (1 - p) * B - e for (A, B, e) in Ls)
    grid = [i / 20000 for i in range(20001)]
    e2 = [env(L2, p) for p in grid]; eQ = [env(LQ, p) for p in grid]; e3 = [env(L3, p) for p in grid]; vv = [th * p - 1 for p in grid]
    chib = [float(b0) * a + float(bQ) * b for a, b in zip(e2, eQ)]; chia = [float(b0) * a + float(bQ) * b for a, b in zip(e3, eQ)]
    best = (-1e9, 0); wRf = float(wR)
    for k in range(0, 2001):
        mup = wRf * k / 2000; mum = wRf - mup
        I = min(min(c + mum * v for c, v in zip(chib, vv)), min(c - mup * v for c, v in zip(chia, vv)))
        if I > best[0]: best = (I, k)
    mup = wR * Fr(best[1], 2000); mum = wR - mup
    I = Fr(int((best[0] - margin) * 10 ** 9) - 1, 10 ** 9)
    print("   floating optimum I = %.9f at mu+ = %s (= %.6f), mu- = %s (= %.6f);  certified with I = %s" % (best[0], mup, float(mup), mum, float(mum), I))
    assert 0 <= mup <= wR and mum >= 0 and mup + mum >= wR
    a1 = BETA * ivlog2(BETA / (1 - BETA))
    assert (a1 + ivq(mup) - ivq(wR)).a > 0
    # rigorous verification
    def mk(refs, kind):
        d = {}
        for r in refs:
            A = ivlog2(ivq(r) / BETA); B = ivlog2((1 - ivq(r)) / (1 - BETA)); e = ivq(refs[r][0])
            d[r] = (A - e / 4, B, iv.mpf(0)) if kind == 3 else (A, B, e)
        return d
    D2 = mk(R2, 2); DQ = mk(RQ, 2); D3 = mk(R3, 3)
    def val(d, r, pi): return pi * d[r][0] + (1 - pi) * d[r][1] - d[r][2]
    for name, dA, sign in (("before the minimum: chi_b >= I - mu- v", D2, -1), ("after the minimum:  chi_a >= I + mu+ v", D3, +1)):
        stack = [(Fr(i, 64), Fr(i + 1, 64)) for i in range(64)]; nint = 0; minm = None; usedA = {}; usedQ = {}
        while stack:
            lo, hi = stack.pop(); mid = float((lo + hi) / 2)
            candA = sorted(dA, key=lambda r: -(mid * float(dA[r][0].mid) + (1 - mid) * float(dA[r][1].mid) - float(dA[r][2].mid)))[:3]
            candQ = sorted(DQ, key=lambda r: -(mid * float(DQ[r][0].mid) + (1 - mid) * float(DQ[r][1].mid) - float(DQ[r][2].mid)))[:3]
            ok = None
            for ra in candA:
                for rq in candQ:
                    ms = []
                    for p in (lo, hi):
                        pi = ivq(p)
                        T = ivq(I) + (ivq(mup) if sign > 0 else -ivq(mum)) * (THETA * pi - 1)
                        ms.append((ivq(b0) * val(dA, ra, pi) + ivq(bQ) * val(DQ, rq, pi) - T).a)
                    if ms[0] > 0 and ms[1] > 0: ok = (ra, rq, min(ms)); break
                if ok: break
            if ok is None:
                assert hi - lo > Fr(1, 2 ** 60), "verification failed near p = %f (%s)" % (float(lo), name)
                m2 = (lo + hi) / 2; stack.append((lo, m2)); stack.append((m2, hi)); continue
            nint += 1; usedA[ok[0]] = usedA.get(ok[0], 0) + 1; usedQ[ok[1]] = usedQ.get(ok[1], 0) + 1
            if minm is None or ok[2] < minm[0]: minm = (ok[2], float(lo), float(hi), ok[0], ok[1])
        print("   (E1') %s: verified on [0,1] with %d intervals; smallest certified margin %.3e on [%.6f, %.6f] (references %s / %s)" %
              (name, nint, float(minm[0]), minm[1], minm[2], minm[3], minm[4]))
    g = 1 + ivq(I) / ivq(varpi)
    Hb = -(BETA * ivlog2(BETA) + (1 - BETA) * ivlog2(1 - BETA))
    e = Hb - iv.mpf(P - 1) / (P + 1) * (g - Hb)
    print("   RESULT P = %d, Q = %d:  g = 1 + I/varpi >= %s   exponent <= %s" % (P, Q, mp.nstr(mp.mpf(g.a), 12), mp.nstr(mp.mpf(e.b), 12)))

if __name__ == "__main__":
    main()
