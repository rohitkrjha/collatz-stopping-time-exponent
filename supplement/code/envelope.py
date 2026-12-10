#!/usr/bin/env python3
"""certificate for the main proposition (pure 2-adic P-design).  INTERVAL arithmetic (mpmath iv, 300 bits) on EXACT input.

Input: moments2_n<n0>.jsonl (exact integers SA[P], SD[P] of moments2_cert.py for dyadic reference densities rho_r = a/2^b).
Step A (rates). For each reference:  F^P = Q^[P](n0-1) = (N/2)^(P-1) SA[P] / 2^(2 b n0 P),  delta^P = (N/2)^(P-1) SD[P] / 2^(2 b n0 P),
   Shat := sum_{j even, 2<=j<=P} C(P,j) delta^j F^(P-j)   (the corresponding lemma,  x_r > 0 with x_r (1+x_r)^(n0-1) >= Shat  (verified),
   eps_r := an upper bound of log2(1+x_r)/(2P)   (rational, rounded up to 12 decimals).   The reference 1/2 has eps = 0 exactly.
Step B (parameters). A floating search proposes mu+; mu- := varpi - mu+ (exact rationals); I := (floating optimum) - margin, rounded down.
Step C (verification of (E1)). For both lines T(p) = I + mu+ (theta p - 1) and T(p) = I - mu- (theta p - 1), [0,1] is cut by bisection
   into rational intervals on each of which ONE reference r has lambda_r - T > 0 at both endpoints (both are affine in p, so this
   proves lambda_r >= T on the interval), lambda_r(p) = p log2(rho_r/beta) + (1-p) log2((1-rho_r)/(1-beta)) - eps_r.
Output: g = 1 + I/varpi and the exponent H(beta) - ((P-1)/(P+1)) (g - H(beta)), with rigorous upper bounds.
Records of moments2_cert.py (with SR) use the rearrangement bound S*_n of the corresponding lemma — an exact rational —
in place of the Hoelder bound; several certificate files may be given, separated by commas (the best eps_r per reference is used).
Usage: python3 -B envelope.py P certfile[,certfile...] [margin]"""
import sys, json
from fractions import Fraction as Fr
from math import comb, log2
from mpmath import iv, mp
iv.prec = 300; mp.prec = 300

def ivq(fr): return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)
LN2 = iv.log(2); LN3 = iv.log(3); THETA = LN3 / LN2; BETA = LN2 / LN3
def ivlog2(x): return iv.log(x) / LN2

def rates(P, fns):
    refs = {}
    lines = []
    for fn in fns.split(","): lines += [l for l in open(fn) if l.startswith("{")]
    for line in lines:
        r = json.loads(line); n = r["n"]; a = r["a"]; b = r["b"]
        if str(P) not in r["SA"]: continue
        N = 1 << n; h = N // 2; den = 1 << (2 * b * n * P)
        FP = Fr(h ** (P - 1) * int(r["SA"][str(P)]), den); dP = Fr(h ** (P - 1) * int(r["SD"][str(P)]), den)
        if "SR" in r:      # rearrangement bound S*_n of the corresponding lemma: an exact rational
            S_up = Fr(h ** (P - 1) * sum(comb(P, j) * int(r["SR"]["%d,%d" % (P, j)]) for j in range(2, P + 1, 2)), den)
            S_true = Fr(h ** (P - 1) * sum(comb(P, j) * int(r["SM"]["%d,%d" % (P, j)]) for j in range(2, P + 1, 2)), den)
            assert S_up >= S_true >= 0
            shat = ivq(S_up)
        else:              # Hoelder bound of the corresponding lemma
            F = iv.exp(iv.log(ivq(FP)) / P); dl = iv.exp(iv.log(ivq(dP)) / P)      # interval P-th roots
            shat = sum(comb(P, j) * dl ** j * F ** (P - j) for j in range(2, P + 1, 2))
            S_up = Fr(str(mp.mpf(shat.b))) * (1 + Fr(1, 10 ** 30)) + Fr(1, 10 ** 60)       # rational upper bound of Shat
            assert ivq(S_up).a >= shat.b
        if S_up > 10 ** 6: continue                           # a useless reference (the L^P norm explodes at this density)
        lo, hi = 0.0, float(S_up) + 1e-300                    # floating bisection for the root, then exact verification
        for _ in range(200):
            mid = (lo + hi) / 2
            if mid * (1 + mid) ** (n - 1) >= float(S_up): hi = mid
            else: lo = mid
        x = Fr(hi) * (1 + Fr(1, 10 ** 9)) + Fr(1, 10 ** 40)
        assert x * (1 + x) ** (n - 1) >= S_up, "root verification failed"
        e_iv = ivlog2(1 + ivq(x)) / (2 * P)
        eps = Fr(int(mp.floor(mp.mpf(e_iv.b) * 10 ** 12)) + 2, 10 ** 12)
        assert ivq(eps).a >= e_iv.b
        rho = Fr(a, 1 << b)
        if rho not in refs or eps < refs[rho][0]:
            refs[rho] = (eps, n, float(FP), float(shat.b), float(x))
    refs[Fr(1, 2)] = (Fr(0), 0, 1.0, 0.0, 0.0)               # Bernoulli(1/2): y(W) is uniform, f = 1, Q = 1 for all n
    return refs

def main():
    P = int(sys.argv[1]); fn = sys.argv[2]; margin = float(sys.argv[3]) if len(sys.argv) > 3 else 2e-7
    varpi = Fr(P - 1, 2 * P)
    refs = rates(P, fn)
    R = sorted(refs)
    print("P = %d  varpi = %s  c = 2P/(P+1) = %s   references: %d (file %s)" % (P, varpi, Fr(2 * P, P + 1), len(R), fn))
    print("   rho_r        n0   Q^[P](n0-1)     Shat-bound    root x        eps_r = log2(1+x)/(2P) (upper bound)")
    for rho in R:
        eps, n, FP, sh, x = refs[rho]
        print("   %-11s %3d   %.8f   %.6e   %.6e   %.12f" % ("%d/%d" % (rho.numerator, rho.denominator), n, FP, sh, x, float(eps)))
    # ---- Step B: floating search
    th = float(mp.log(3) / mp.log(2)); be = 1 / th
    lines = [(log2(float(rho) / be), log2((1 - float(rho)) / (1 - be)), float(refs[rho][0])) for rho in R]
    def chi(p): return max(p * A + (1 - p) * B - e for (A, B, e) in lines)
    grid = [i / 20000 for i in range(20001)]
    # candidate minimisers: grid points and pairwise intersections of the lines
    cand = set(grid)
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            A1, B1, e1 = lines[i]; A2, B2, e2 = lines[j]
            dn = (A1 - B1) - (A2 - B2)
            if abs(dn) > 1e-15:
                p = ((B2 - e2) - (B1 - e1)) / dn
                if 0 <= p <= 1: cand.add(p)
    cand = sorted(cand); chiv = [chi(p) for p in cand]; vv = [th * p - 1 for p in cand]
    best = (-1e9, 0)
    vp = float(varpi)
    for k in range(0, 4001):
        mup = vp * k / 4000; mum = vp - mup
        I = min(min(c - mup * v for c, v in zip(chiv, vv)), min(c + mum * v for c, v in zip(chiv, vv)))
        if I > best[0]: best = (I, k)
    mup = varpi * Fr(best[1], 4000); mum = varpi - mup
    I = Fr(int((best[0] - margin) * 10 ** 9) - 1, 10 ** 9)          # rounded down (I < 0)
    print("   floating optimum I = %.9f at mu+ = %s (= %.6f), mu- = %s (= %.6f);  certified with I = %s" % (best[0], mup, float(mup), mum, float(mum), I))
    # ---- (E2) and a1 + mu+ >= varpi
    assert 0 <= mup <= varpi and mum >= 0 and mup + mum >= varpi
    a1 = BETA * ivlog2(BETA / (1 - BETA))
    assert (a1 + ivq(mup) - ivq(varpi)).a > 0, "a1 + mu+ >= varpi fails"
    # ---- Step C: rigorous verification
    LA = {rho: ivlog2(ivq(rho) / BETA) for rho in R}; LB = {rho: ivlog2((1 - ivq(rho)) / (1 - BETA)) for rho in R}
    def lam_minus_T(rho, p, sign):          # lower bound of lambda_r(p) - T(p), p a Fraction
        pi = ivq(p)
        lam = pi * LA[rho] + (1 - pi) * LB[rho] - ivq(refs[rho][0])
        T = ivq(I) + (ivq(mup) if sign > 0 else -ivq(mum)) * (THETA * pi - 1)
        return (lam - T).a
    stats = {}
    for sign in (+1, -1):
        stack = [(Fr(i, 64), Fr(i + 1, 64)) for i in range(64)]; nint = 0; minmargin = None; used = {}
        while stack:
            lo, hi = stack.pop()
            ok = None
            for rho in sorted(R, key=lambda r: abs(float(r) - float((lo + hi) / 2))):
                m1 = lam_minus_T(rho, lo, sign)
                if m1 <= 0: continue
                m2 = lam_minus_T(rho, hi, sign)
                if m2 > 0: ok = (rho, min(m1, m2)); break
            if ok is None:
                assert hi - lo > Fr(1, 2 ** 60), "verification failed near p = %f (sign %d)" % (float(lo), sign)
                mid = (lo + hi) / 2; stack.append((lo, mid)); stack.append((mid, hi)); continue
            nint += 1; used[ok[0]] = used.get(ok[0], 0) + 1
            if minmargin is None or ok[1] < minmargin[0]: minmargin = (ok[1], float(lo), float(hi), ok[0])
        stats[sign] = (nint, minmargin, used)
        print("   (E1) line %s: verified on [0,1] with %d intervals; smallest certified margin %.3e on [%.6f, %.6f] with reference %s; references used: %s" %
              ("I + mu+ v" if sign > 0 else "I - mu- v", nint, float(minmargin[0]), minmargin[1], minmargin[2], minmargin[3],
               " ".join("%s:%d" % (k, v) for k, v in sorted(used.items()))))
    g = 1 + ivq(I) / ivq(varpi)
    Hb = -(BETA * ivlog2(BETA) + (1 - BETA) * ivlog2(1 - BETA))
    e = Hb - iv.mpf(P - 1) / (P + 1) * (g - Hb)
    # floor of the route for this P (perfect flatness): I_inf(varpi), floating
    def minus_phistar(mu): return mu - log2(1 - be + be * 3 ** mu)
    If = max(min(minus_phistar(vp * k / 100000), minus_phistar(-(vp - vp * k / 100000))) for k in range(100001))
    ginf = 1 + If / vp; einf = float(Hb.b) - (P - 1) / (P + 1) * (ginf - float(Hb.b))
    print("   RESULT P = %d:  g = 1 + I/varpi >= %s   exponent H(beta) - ((P-1)/(P+1))(g - H(beta)) <= %s" % (P, mp.nstr(mp.mpf(g.a), 12), mp.nstr(mp.mpf(e.b), 12)))
    print("   (floor of the route for this P, perfect flatness, FLOATING: I_inf = %.9f, g_inf = %.8f, exponent %.8f;  equidistribution at this c: %.8f)" %
          (If, ginf, einf, float(Hb.b) - (P - 1) / (P + 1) * (1 - float(Hb.b))))

if __name__ == "__main__":
    main()
