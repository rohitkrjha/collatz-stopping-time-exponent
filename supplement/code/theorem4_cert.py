#!/usr/bin/env python3
"""certificate for Theorem 4 (hybrid of the rise bound and the 3-adic bound), interval arithmetic (mpmath iv, 400 bits).

Data:  2-adic: c2 = c* = min(c^_s, c^{(14)}), s = 22 (needs nk_s21.json, nk_s22.json, nk_s14.json); window [11/20, 7/10].
       3-adic: reference densities p'_r with certified Sbar_r >= S3_{k0}(p'_r), Qbar_r >= Q_{p'_r}(k0) from moment3_k*.jsonl;
               kappa_r := min( log2(1+Sbar_r), log2(Qbar_r)/k0 )   (bits per ternary digit; K3 = 3^k0),
               c3(p) := min( theta*p,  min_r [ 4 D(p||p'_r) + p*kappa_r ] ).
Parameters t, mu+ (rationals), mu- := t/4 - mu+, I (rational).  Verified:
 (A) chi_2(v) >= I - mu- v on [-1, theta-1]:  (A1) on the window by convexity of chi_{c^_s} (tangent at a rational v-), (A2) outside
     by the convex minorant chi~ with c^{(14)} (value and slope at both ends of the window), (A3) c^_s(beta) <= c^{(14)}(beta);
 (B) chi_{3,t}(v) = D(p||beta) - (t*c2(p) + (1-t)*c3(p) - c2(beta))/4 >= I + mu+ v on [-1, theta-1]: adaptive intervals in p; on each
     interval one reference (or the cap), c2 <= an interval-wise upper bound (window: exact Taylor bound of the polynomial S_s;
     outside: c^{(1)}), and the convex lower bound F(p) >= F(m) - |F'(m)| h;  the two end intervals by monotonicity of D.
Usage: python3 -B theorem4_cert.py [scan | t mu+ I] moment3_k14.jsonl [moment3_k16.jsonl ...]
   scan: floating search for (t, mu+, I), then certification with a safety margin.  Fractions as 'a/b' or decimals."""
import sys, json, time
from fractions import Fraction as Fr
from math import log2
import numpy as np
from mpmath import iv, mpf, nstr
from poly import taylor_shift
import constants as C
from flatness import FlatHat, S_poly

S2 = 22
S1 = 14
PL, PR = Fr(11, 20), Fr(7, 10)
A0, B0 = Fr(1, 50), Fr(49, 50)

def ivf(x):
    x = Fr(x)
    return iv.mpf(x.numerator) / x.denominator

def Div(p, r):
    """D(p||r) in bits, iv; p, r iv in (0,1)."""
    return p * C.log2(p / r) + (1 - p) * C.log2((1 - p) / (1 - r))

def D1iv(p, r):
    return C.log2(p / r) - C.log2((1 - p) / (1 - r))

def root_kappa(Sbar, k0):
    """upper bound (mpf) of log2 r, r >= 1 the root of r^(k0-1) (r-1) = Sbar; verified with intervals:
    for the returned x: x (1+x)^(k0-1) >= Sbar, hence r <= 1 + x (the left side is increasing in x >= 0)."""
    from mpmath import mp
    S = mpf(Sbar.numerator) / Sbar.denominator
    a, b = mpf(0), S
    for _ in range(200):
        m = (a + b) / 2
        if m * (1 + m) ** (k0 - 1) < S: a = m
        else: b = m
    x = b * (1 + mpf(10) ** -40)
    xi = iv.mpf(x)
    assert C.lo(xi * (1 + xi) ** (k0 - 1)) >= C.hi(ivf(Sbar))
    return C.hi(C.log2(1 + xi))

def load_refs(files):
    best = {}
    for fn in files:
        for line in open(fn):
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            pf = Fr(d["p_frac"]); k0 = d["k0"]
            Sbar = Fr(d["Sbar"]); Qbar = Fr(d["Qbar_k"])
            assert Sbar > 0 and Qbar >= 1
            kS = C.hi(C.log2(1 + ivf(Sbar)))
            kS = min(kS, root_kappa(Sbar, k0))          # root of r^(k0-1)(r-1) = S  (the 3-adic top-level inequality, sharper form)
            kQ = C.hi(C.log2(ivf(Qbar)) / k0)
            kap = min(kS, kQ)
            if pf not in best or kap < best[pf][0]:
                best[pf] = (kap, k0, float(Sbar), float(Qbar))
    refs = sorted((pf, v[0], v[1], v[2], v[3]) for pf, v in best.items())
    return refs

class Cert:
    def __init__(self, refs):
        self.refs = refs
        self.hat = FlatHat(S2)
        self.out = C.Flat(S1)
        self.cb = self.hat.c(C.BETA)                    # c2(beta) = c^_s(beta), iv
        self.Spoly = S_poly(S2)
        self.refs_f = [(float(pf), float(k)) for pf, k, _, _, _ in refs]
        self.theta_f = log2(3.0); self.beta_f = 1 / self.theta_f

    # ---------- (A) ----------
    def check_A(self, I, mum, vminus):
        v = ivf(vminus); p = (1 + v) / C.THETA
        ok_in = C.lo(p) > mpf(PL.numerator) / PL.denominator and C.hi(p) < mpf(PR.numerator) / PR.denominator
        chi = Div(p, C.BETA) - (self.hat.c(p) - self.cb) / 4
        chi1 = (D1iv(p, C.BETA) - self.hat.c1(p) / 4) / C.THETA
        g0 = chi - (ivf(I) - ivf(mum) * v)
        e = chi1 + ivf(mum)
        emax = max(abs(C.lo(e)), abs(C.hi(e)))
        vL = C.THETA * ivf(PL) - 1; vR = C.THETA * ivf(PR) - 1
        m1 = C.lo(g0) - emax * C.hi(vR - vL)
        ok1 = ok_in and m1 > 0
        ok2 = True; margins = []
        for pedge, side in ((PR, "R"), (PL, "L")):
            pe = ivf(pedge); ve = C.THETA * pe - 1
            chit = Div(pe, C.BETA) - (self.out.c(pe) - self.cb) / 4
            chit1 = (D1iv(pe, C.BETA) - self.out.c1(pe) / 4) / C.THETA
            mv = C.lo(chit - (ivf(I) - ivf(mum) * ve))
            md = C.lo(chit1 + ivf(mum)) if side == "R" else C.lo(-ivf(mum) - chit1)
            margins.append((side, mv, md)); ok2 = ok2 and mv > 0 and md > 0
        ok3 = C.hi(self.cb) <= C.lo(self.out.c(C.BETA))
        return ok1, ok2, ok3, m1, margins

    # ---------- (B) ----------
    def c2_up(self, a, b):
        """upper bound (mpf) of c2 = c* on [a,b] (Fractions)."""
        if a >= PL and b <= PR:
            m = (a + b) / 2; h = (b - a) / 2
            c = taylor_shift(self.Spoly, m)
            U = c[0]; hp = Fr(1)
            for j in range(1, len(c)):
                hp *= h
                U += abs(c[j]) * hp
            return C.hi(C.log2(1 + ivf(U)))
        bm = max(abs(2 * a - 1), abs(2 * b - 1))
        return C.hi(C.log2(1 + ivf(bm) ** 4))

    def F_lower(self, a, b, t, mup, I):
        """best certified lower bound (mpf) of chi_{3,t}(v) - I - mu+ v on [a,b] over the choices: cap, or a reference."""
        m = (a + b) / 2; h = (b - a) / 2
        mi = ivf(m); ti = ivf(t)
        c2u = self.c2_up(a, b)
        common = Div(mi, C.BETA) - ti * c2u / 4 + self.cb / 4 - ivf(I) - ivf(mup) * (C.THETA * mi - 1)
        dcommon = D1iv(mi, C.BETA) - ivf(mup) * C.THETA
        best = None; which = None
        # candidates: cap, and the references nearest (in the floating objective) to optimal
        mf = float(m)
        cands = sorted(range(len(self.refs)), key=lambda r: 4 * self._Df(mf, self.refs_f[r][0]) + mf * self.refs_f[r][1])[:3]
        for r in [-1] + cands:
            if r == -1:
                F = common - (1 - ti) * C.THETA * mi / 4
                dF = dcommon - (1 - ti) * C.THETA / 4
            else:
                pr = ivf(self.refs[r][0]); kap = self.refs[r][1]
                F = common - (1 - ti) * (Div(mi, pr) + mi * kap / 4)
                dF = dcommon - (1 - ti) * (D1iv(mi, pr) + iv.mpf(kap) / 4)
            lb = C.lo(F) - max(abs(C.lo(dF)), abs(C.hi(dF))) * (mpf(h.numerator) / h.denominator)
            if best is None or lb > best:
                best = lb; which = r
        return best, which

    def _Df(self, p, r):
        return p * log2(p / r) + (1 - p) * log2((1 - p) / (1 - r))

    def check_B(self, t, mup, I, max_depth=26):
        ti = ivf(t)
        # end intervals by monotonicity of D(.||beta) (decreasing on [0,beta], increasing on [beta,1]); c3 <= theta p, c2 <= 1
        a0 = ivf(A0); b0 = ivf(B0)
        endL = C.lo(Div(a0, C.BETA) - (1 - ti) * C.THETA * a0 / 4 - ti / 4 + self.cb / 4 - ivf(I) - ivf(mup) * (C.THETA * a0 - 1))
        endR = C.lo(Div(b0, C.BETA) - (1 - ti) * C.THETA / 4 - ti / 4 + self.cb / 4 - ivf(I) - ivf(mup) * (C.THETA - 1))
        if not (endL > 0 and endR > 0 and mup >= 0):
            return False, "end intervals", None
        stack = []
        pts = [A0, PL, PR, B0]
        for a, b in zip(pts[:-1], pts[1:]):
            n = 40
            for i in range(n):
                stack.append((a + (b - a) * i / n, a + (b - a) * (i + 1) / n, 0))
        used = 0; worst = None; usage = {}
        while stack:
            a, b, d = stack.pop()
            lb, which = self.F_lower(a, b, t, mup, I)
            if lb > 0:
                used += 1
                usage[which] = usage.get(which, 0) + 1
                if worst is None or lb < worst[0]:
                    worst = (lb, float(a), float(b), which)
            else:
                if d >= max_depth:
                    return False, f"not certified near p = {float((a+b)/2):.6f} (lower bound {nstr(lb, 5)})", None
                m = (a + b) / 2
                stack.append((a, m, d + 1)); stack.append((m, b, d + 1))
        return True, (used, worst, usage), (endL, endR)

    # ---------- floating search ----------
    def scan(self):
        th = self.theta_f; be = self.beta_f
        pg = np.arange(0.02, 0.98001, 0.00025)
        vg = th * pg - 1
        Dg = pg * np.log2(pg / be) + (1 - pg) * np.log2((1 - pg) / (1 - be))
        c3 = th * pg
        for pr, kap in self.refs_f:
            c3 = np.minimum(c3, 4 * (pg * np.log2(pg / pr) + (1 - pg) * np.log2((1 - pg) / (1 - pr))) + pg * kap)
        # c2: inside the window c^_s (sampled with iv, interpolated), outside c^(1)
        xs = np.linspace(float(PL), float(PR), 61)
        Ss = np.array([float(mpf(self.hat.SS1(iv.mpf(float(x)))[0].mid)) for x in xs])
        c2 = np.log2(1 + (2 * pg - 1) ** 4)
        inside = (pg >= float(PL)) & (pg <= float(PR))
        c2[inside] = np.log2(1 + np.exp(np.interp(pg[inside], xs, np.log(Ss))))
        cb = float(mpf(self.cb.mid))
        chi2 = Dg - (c2 - cb) / 4
        best = None
        for t in np.arange(0.02, 0.6001, 0.005):
            chi3 = Dg - (t * c2 + (1 - t) * c3 - cb) / 4
            for mup in np.linspace(0, t / 4, 26):
                mum = t / 4 - mup
                IA = float((chi2 + mum * vg).min()); IB = float((chi3 - mup * vg).min())
                val = min(IA, IB)
                if best is None or val > best[0]:
                    best = (val, t, mup, mum, pg[int(np.argmin(chi2 + mum * vg))], pg[int(np.argmin(chi3 - mup * vg))])
        return best

    def vminus_for(self, mum):
        """rational v- (7 decimals) in the window with chi_{c^_s}'(v-) ~ -mu-."""
        def chi1(v):
            p = (1 + iv.mpf(v)) / C.THETA
            return mpf(((D1iv(p, C.BETA) - self.hat.c1(p) / 4) / C.THETA).mid)
        a, b = mpf("-0.12"), mpf("0.0")
        target = -mpf(mum.numerator) / mum.denominator
        for _ in range(60):
            m = (a + b) / 2
            if chi1(m) < target: a = m
            else: b = m
        return Fr(int(round(float((a + b) / 2) * 10 ** 7)), 10 ** 7)

def run(cert, t, mup, I):
    t0 = time.time()
    mum = t / 4 - mup
    assert 0 <= mup <= t / 4 and mum >= 0 and 0 <= t <= 1          # (H3'), exact
    vminus = cert.vminus_for(mum) if mum > 0 else Fr(0)
    ok1, ok2, ok3, m1, margins = cert.check_A(I, mum, vminus)
    print(f"   (A) line I - mu- v below chi_2:  v- = {float(vminus):.7f}: window margin {nstr(m1, 5)} -> {ok1};  outer check -> {ok2} "
          f"(min value margin {nstr(min(x[1] for x in margins), 4)}, slope margin {nstr(min(x[2] for x in margins), 4)});  c^_s(beta) <= c^(14)(beta): {ok3}", flush=True)
    okB, info, ends = cert.check_B(t, mup, I)
    if okB:
        used, worst, usage = info
        names = {(-1): "cap"}
        us = ", ".join(f"{'cap' if r == -1 else float(cert.refs[r][0])}: {n}" for r, n in sorted(usage.items()))
        print(f"   (B) chi_3t >= I + mu+ v on [0,1]: certified with {used} intervals; smallest lower bound {nstr(worst[0], 4)} on [{worst[1]:.6f},{worst[2]:.6f}] "
              f"(ref {'cap' if worst[3] == -1 else float(cert.refs[worst[3]][0])}); end intervals margins {nstr(ends[0], 4)}, {nstr(ends[1], 4)}", flush=True)
        print(f"       intervals per reference: {us}", flush=True)
    else:
        print(f"   (B) FAILED: {info}", flush=True)
    ok = ok1 and ok2 and ok3 and okB
    g = 1 - cert.cb + 4 * ivf(I)
    expo = (4 * C.H(C.BETA) - g) / 3
    print(f"   t = {t} = {float(t):.6f}, mu+ = {mup}, mu- = {mum} = {float(mum):.6f}, I = {I} = {float(I):.9f}:  ALL CHECKS {'PASSED' if ok else 'FAILED'};"
          f"  g = {C.show(g, 12)},  exponent (4H(beta)-g)/3 = {C.show(expo, 12)}  <= {nstr(C.hi(expo), 11)}   [{time.time()-t0:.0f}s]", flush=True)
    return ok

if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "scan":
        files = args[1:]
        refs = load_refs(files)
    else:
        files = args[3:]
        refs = load_refs(files)
    print(f"{len(refs)} reference densities (p', kappa upper bound in bits/ternary digit, k0, Sbar, Qbar):", flush=True)
    for pf, kap, k0, Sb, Qb in refs:
        print(f"   p' = {float(pf):.4f} = {pf}:  kappa <= {nstr(kap, 8)}  (k0 = {k0}, Sbar = {Sb:.6e}, Qbar = {Qb:.6f})")
    cert = Cert(refs)
    print(f"c2(beta) = c^_{S2}(beta) = {C.show(cert.cb, 10)}", flush=True)
    if args[0] == "scan":
        val, t, mup, mum, pA, pB = cert.scan()
        print(f"floating search: best I = {val:.9f} at t = {t:.4f}, mu+ = {mup:.5f}, mu- = {mum:.5f} (contact densities: before-min {pA:.4f}, after-min {pB:.4f});"
              f"  g ~ {1 - float(mpf(cert.cb.mid)) + 4*val:.7f}", flush=True)
        tq = Fr(int(round(t * 1000)), 1000)
        mq = Fr(int(round(mup * 10000)), 10000)
        mq = min(mq, tq / 4)
        for margin in (2e-6, 5e-6, 1e-5, 3e-5):
            Iq = Fr(int((val - margin) * 10 ** 8) - 1, 10 ** 8)
            print(f"certifying with margin {margin}:", flush=True)
            if run(cert, tq, mq, Iq):
                break
    else:
        run(cert, Fr(args[0]), Fr(args[1]), Fr(args[2]))
