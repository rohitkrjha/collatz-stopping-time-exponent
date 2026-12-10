#!/usr/bin/env python3
"""EXACT data for the 2-adic L^P collision rates at a dyadic reference density rho = a/2^b  (integers only).

W = Bernoulli(rho) word of length n;  y(W) in Z/2^n its Terras residue;  D = y(W) - y(W') mod 2^n (two independent copies);
A(x) := 2^(2bn) P(D = x)  (an integer);  f_n(x) = 2^n P(D = x) the density of D;  f_{n-1}(x mod 2^(n-1)) = (f_n(x) + f_n(x+2^(n-1)))/2.
Output (one JSON line, all numbers exact integers, as decimal strings):
   SQ[P] = sum_x A(x)^P,   SA[P] = sum_{x < N/2} (A(x) + A(x+N/2))^P,   SD[P] = sum_{x < N/2} |A(x) - A(x+N/2)|^P ,  N = 2^n,
so that   Q^[P](n)   = E f_n^P                 = N^(P-1) SQ[P] / 2^(2bnP),
          Q^[P](n-1) = E f_{n-1}^P             = (N/2)^(P-1) SA[P] / 2^(2bnP),
          delta_P^P  = E |f_n - f_{n-1}|^P     = (N/2)^(P-1) SD[P] / 2^(2bnP).
Method: k(z) = number of odd terms among z, T(z), ..., T^(n-1)(z) (so P(y(W) = z) = a^k (2^b-a)^(n-k) / 2^(bn));
the cyclic autocorrelation by ONE big-integer product (Kronecker substitution, gmpy2), folded mod B^N.
Self-checks (asserted): sum_x A(x) = 2^(2bn);  A(x) = A(-x) on a sample;  SQ[2] N - SA[2] N/2 ... i.e. Q2(n) - Q2(n-1) = delta_2^2;
for n <= 12 the autocorrelation is recomputed directly (O(N^2), Python integers).
Also records the data for the rearrangement bound of the corresponding lemma: with s_i = A(i) + A(i+N/2),
d_i = |A(i) - A(i+N/2)| (i < N/2):
   SM[P,j] = sum_i d_i^j s_i^(P-j)   and   SR[P,j] = sum_i (d*_i)^j (s*_i)^(P-j)   (s*, d* sorted decreasingly),  j even, 2 <= j <= P;
   asserted: 2^(P-1) SQ[P] = SA[P] + sum_{j even >= 2} C(P,j) SM[P,j]   (i.e. Q(n) - Q(n-1) = S_n)   and   SR >= SM.
Usage: python3 -B moments2_cert.py n a b [Pmax]      (appends to moments2_n<n>.jsonl)"""
import sys, json, time
from math import comb
import numpy as np
import gmpy2

def kcount(n):
    """k(z) for z in [0, 2^n), by the first-letter recursion  word(2y') = 0.word(y'),  word((2y'-1)/3 mod 2^n) = 1.word(y')."""
    kc = np.zeros(1, dtype=np.uint8)
    for m in range(1, n + 1):
        N = 1 << m
        inv3 = pow(3, -1, N) if m >= 2 else 1
        yp = np.arange(N // 2, dtype=np.int64)
        new = np.full(N, 255, dtype=np.uint8)
        new[(2 * yp) % N] = kc
        new[((2 * yp - 1) * inv3) % N] = kc + 1
        assert new.max() <= m
        kc = new
    return kc

def kcount_direct(n):
    z = np.arange(1 << n, dtype=np.uint64); k = np.zeros(1 << n, dtype=np.uint8)
    for _ in range(n):
        odd = (z & np.uint64(1)).astype(bool)
        k += odd.astype(np.uint8)
        z = np.where(odd, (np.uint64(3) * z + np.uint64(1)) >> np.uint64(1), z >> np.uint64(1))
    return k

def autocorr_exact(kc, n, a, b):
    N = 1 << n
    wts = [a ** k * ((1 << b) - a) ** (n - k) for k in range(n + 1)]
    slotbits = 2 * b * n + n + 2
    sb = (slotbits + 7) // 8
    table = np.zeros((n + 1, sb), dtype=np.uint8)
    for k in range(n + 1):
        table[k] = np.frombuffer(wts[k].to_bytes(sb, "little"), dtype=np.uint8)
    X = gmpy2.mpz(int.from_bytes(table[kc].tobytes(), "little"))
    Y = gmpy2.mpz(int.from_bytes(table[kc[::-1]].tobytes(), "little"))
    Z = X * Y
    del X, Y
    shift = 8 * sb * N
    fold = (Z & ((gmpy2.mpz(1) << shift) - 1)) + (Z >> shift)      # position x-1 holds A(x), x = 1..N (x = N is A(0))
    del Z
    raw = int(fold).to_bytes(sb * N + 8, "little")
    assert raw[sb * N:] == bytes(8)
    return raw, sb, wts

def mixed(sl, dl, Pmax):
    """sum_i dl[i]^j * sl[i]^(P-j) for 2 <= j <= P <= Pmax, j even (exact integers)."""
    keys = [(P, j) for P in range(2, Pmax + 1) for j in range(2, P + 1, 2)]
    acc = {k: 0 for k in keys}
    for s, d in zip(sl, dl):
        sp = [1]
        for _ in range(Pmax): sp.append(sp[-1] * s)
        d2 = d * d; dj = 1
        for j in range(2, Pmax + 1, 2):
            dj *= d2
            for P in range(j, Pmax + 1): acc[(P, j)] += dj * sp[P - j]
    return acc

def main():
    n = int(sys.argv[1]); a = int(sys.argv[2]); b = int(sys.argv[3]); Pmax = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    t0 = time.time(); N = 1 << n; h = N // 2
    kc = kcount(n)
    if n <= 22: assert np.array_equal(kc, kcount_direct(n)), "k(z) recursion disagrees with direct iteration"
    raw, sb, wts = autocorr_exact(kc, n, a, b)
    Ps = list(range(2, Pmax + 1))
    SQ = {P: 0 for P in Ps}; SA = {P: 0 for P in Ps}; SD = {P: 0 for P in Ps}; tot = 0
    fb = int.from_bytes
    slist = [0] * h; dlist = [0] * h
    for i in range(h):
        u = fb(raw[sb * i: sb * (i + 1)], "little"); v = fb(raw[sb * (i + h): sb * (i + h + 1)], "little")
        tot += u + v
        s = u + v; d = abs(u - v)
        slist[i] = s; dlist[i] = d
        up = u; vp = v; sp = s; dp = d
        for P in Ps:
            up *= u; vp *= v; sp *= s; dp *= d
            SQ[P] += up + vp; SA[P] += sp; SD[P] += dp
    assert tot == 1 << (2 * b * n), "sum of the autocorrelation is not 2^(2bn)"
    SM = mixed(slist, dlist, Pmax)                      # unsorted pairing: sum_i d_i^j s_i^(P-j), j even
    slist.sort(reverse=True); dlist.sort(reverse=True)
    SR = mixed(slist, dlist, Pmax)                      # both sorted decreasingly (rearrangement bound)
    for P in Ps:
        # f_n = fbar +- t on a fibre:  2^(P-1) (u^P + v^P) = sum_{j even} C(P,j) s^(P-j) d^j
        assert (1 << (P - 1)) * SQ[P] == SA[P] + sum(comb(P, j) * SM[(P, j)] for j in range(2, P + 1, 2)), "fibre identity fails"
        for j in range(2, P + 1, 2): assert SR[(P, j)] >= SM[(P, j)], "rearrangement inequality violated"
        if P % 2 == 0: assert SM[(P, P)] == SD[P] and SR[(P, P)] == SD[P]
    # symmetry A(x) = A(N - x): positions x-1 and N-x-1
    for x in (1, 2, 3, 5, h - 1, h, N // 3, N - 7):
        assert fb(raw[sb * (x - 1): sb * x], "little") == fb(raw[sb * (N - x - 1): sb * (N - x)], "little")
    # Q2(n) - Q2(n-1) = delta_2^2 :  N SQ2 - (N/2) SA2 = (N/2) SD2
    assert N * SQ[2] - h * SA[2] == h * SD[2], "martingale identity for P = 2 fails"
    if n <= 12:   # direct O(N^2) recomputation
        w = [wts[int(k)] for k in kc]
        for x in (0, 1, 2, 7, h, N - 1):
            A = sum(w[z] * w[(z + x) % N] for z in range(N))
            pos = (x - 1) % N
            assert A == fb(raw[sb * pos: sb * (pos + 1)], "little"), "Kronecker autocorrelation disagrees with the direct sum"
        full = [sum(w[z] * w[(z + x) % N] for z in range(N)) for x in range(N)] if n <= 9 else None
        if full:
            for P in Ps:
                assert SQ[P] == sum(A ** P for A in full)
                assert SA[P] == sum((full[x] + full[x + h]) ** P for x in range(h))
                assert SD[P] == sum(abs(full[x] - full[x + h]) ** P for x in range(h))
                ss = sorted((full[x] + full[x + h] for x in range(h)), reverse=True)
                dd = sorted((abs(full[x] - full[x + h]) for x in range(h)), reverse=True)
                for j in range(2, P + 1, 2):
                    assert SM[(P, j)] == sum(abs(full[x] - full[x + h]) ** j * (full[x] + full[x + h]) ** (P - j) for x in range(h))
                    assert SR[(P, j)] == sum(dd[i] ** j * ss[i] ** (P - j) for i in range(h))
    rec = {"n": n, "a": a, "b": b, "SQ": {str(P): str(SQ[P]) for P in Ps}, "SA": {str(P): str(SA[P]) for P in Ps},
           "SD": {str(P): str(SD[P]) for P in Ps},
           "SM": {"%d,%d" % k: str(v) for k, v in SM.items()}, "SR": {"%d,%d" % k: str(v) for k, v in SR.items()},
           "seconds": round(time.time() - t0, 1)}
    with open("moments2_n%d.jsonl" % n, "a") as fo: fo.write(json.dumps(rec) + "\n")
    # floating summary
    den = lambda P: 2.0 ** (2 * b * n * P)
    msg = "n=%d rho=%d/2^%d=%.6f" % (n, a, b, a / 2 ** b)
    for P in Ps[:4]:
        Qn = float(gmpy2.mpq(N ** (P - 1) * SQ[P], 1 << (2 * b * n * P))); Qm = float(gmpy2.mpq(h ** (P - 1) * SA[P], 1 << (2 * b * n * P)))
        dl = float(gmpy2.mpq(h ** (P - 1) * SD[P], 1 << (2 * b * n * P))) ** (1.0 / P)
        St = float(gmpy2.mpq(h ** (P - 1) * sum(comb(P, j) * SM[(P, j)] for j in range(2, P + 1, 2)), 1 << (2 * b * n * P)))
        Ss = float(gmpy2.mpq(h ** (P - 1) * sum(comb(P, j) * SR[(P, j)] for j in range(2, P + 1, 2)), 1 << (2 * b * n * P)))
        Sh = sum(comb(P, j) * dl ** j * Qm ** ((P - j) / P) for j in range(2, P + 1, 2))
        msg += " | P%d Q(n)=%.6f S=%.3e S*=%.3e Hoelder=%.3e" % (P, Qn, St, Ss, Sh)
    print(msg, "| %.0fs" % (time.time() - t0), flush=True)

if __name__ == "__main__":
    main()
