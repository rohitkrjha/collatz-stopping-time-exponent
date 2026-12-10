#!/usr/bin/env python3
"""CERTIFIED bounds for the 3-adic fourth moment at one reference density p' (gaps geometric(p')):
    Qbar(k0) >= Q_{p'}(k0)   and   Qlow(k0-1) <= Q_{p'}(k0-1),   hence  Sbar = Qbar(k0) - Qlow(k0-1) >= S3_{k0}(p').
Method (every step with a proved error bound):
 1. p' := the double nearest to the given decimal (an exact dyadic rational, printed as a fraction); q := fl(1-p').
 2. sub-law L_k(z) = P(Z mod 3^k = z, all k gaps <= G) by the first-gap recursion Z = 2^{-g}(1+3Z') in double precision.
    Only multiplications and additions of positive numbers: computed value = true value * (1+d), |d| <= (1+u)^{k(3G+2)} - 1.
    [weights w_g = p' q^{g-1} with the *computed* q: they are the weights of the law used; the mismatch q vs 1-p' is one
     rounding (zero for p' >= 1/2 by Sterbenz) and is included in the exponent of (1+u).]
 3. integers U(z) = ceil(L_fl(z) (1+RHO) 2^60) >= 2^60 L(z) and V(z) = floor(L_fl(z) (1-RHO) 2^60) <= 2^60 L(z), RHO = 1e-10.
 4. exact C_U = sum_c (U*U)(c)^2 (cyclic convolution mod 3^k) by ONE exact big-integer squaring (Kronecker substitution,
    160-bit slots, gmpy2) and exact dot products of 32-bit limbs; same for V.
 5. P(collision) <= C_U/2^240 + 4*tau, tau = k q^G/(1-q)... (mass of {some gap > G}) ;  P(collision) >= C_V/2^240.
Usage: python3 -B moment3_cert.py k0 p [G]     -> appends one JSON line to moment3_k<k0>.jsonl"""
import sys, json, time
from fractions import Fraction as Fr
import numpy as np
import gmpy2

RHO = 1e-10
B = 60
SLOT = 20                      # bytes per Kronecker slot (160 bits)

def sublaws(p, k0, G):
    """floating sub-laws L_{k0-1}, L_{k0} (unnormalised; gaps truncated at G)."""
    q = 1.0 - p
    w = np.empty(G)
    w[0] = p
    for g in range(1, G):
        w[g] = w[g - 1] * q
    law = np.array([1.0])
    prev = None
    for k in range(1, k0 + 1):
        N = 3 ** k
        inv2 = pow(2, -1, N)
        base = 1 + 3 * np.arange(N // 3, dtype=np.int64)
        new = np.zeros(N)
        mult = 1
        for g in range(1, G + 1):
            mult = (mult * inv2) % N
            idx = (base * mult) % N
            new[idx] += w[g - 1] * law
        prev, law = law, new
    return prev, law, q

def coll_exact(Uint):
    """exact sum_c (U*U)(c)^2 for a uint64 vector U (entries < 2^61), cyclic convolution mod N = len(U)."""
    N = len(Uint)
    arr = np.zeros((N, SLOT), dtype=np.uint8)
    arr[:, :8] = Uint.astype('<u8').view(np.uint8).reshape(N, 8)
    big = gmpy2.mpz(int.from_bytes(arr.tobytes(), 'little'))
    del arr
    sq = big * big
    del big
    buf = int(sq).to_bytes(2 * N * SLOT, 'little')
    del sq
    limbs = np.frombuffer(buf, dtype='<u4').reshape(2 * N, SLOT // 4)     # 5 limbs of 32 bits
    a = limbs[:N].astype(np.uint64)
    b = limbs[N:].astype(np.uint64)
    del limbs, buf
    f = np.empty((N, SLOT // 4), dtype=np.uint64)
    carry = np.zeros(N, dtype=np.uint64)
    mask = np.uint64(0xFFFFFFFF)
    for i in range(SLOT // 4):
        s = a[:, i] + b[:, i] + carry
        f[:, i] = s & mask
        carry = s >> np.uint64(32)
    assert int(carry.max()) == 0
    del a, b, carry
    total_mass = sum(int(f[:, i].sum(dtype=np.uint64)) << (32 * i) for i in range(SLOT // 4))   # = (sum U)^2
    tot = 0
    CH = 1 << 22
    for i in range(SLOT // 4):
        for j in range(i, SLOT // 4):
            hi = 0; lo = 0
            for st in range(0, N, CH):
                pr = f[st:st + CH, i] * f[st:st + CH, j]              # exact: both < 2^32
                hi += int((pr >> np.uint64(32)).sum(dtype=np.uint64))
                lo += int((pr & mask).sum(dtype=np.uint64))
            d = (hi << 32) + lo
            tot += (d if i == j else 2 * d) << (32 * (i + j))
    return tot, total_mass

def certify(p, k0, G):
    t0 = time.time()
    prev, law, q = sublaws(p, k0, G)
    # rigorous relative error of the floating sub-laws
    u = Fr(1, 2 ** 53)
    rel = (1 + u) ** (k0 * (3 * G + 2)) - 1
    assert rel < Fr(1, 10 ** 11)
    out = {"p": p, "p_frac": str(Fr(p)), "k0": k0, "G": G}
    # tail: P(some of the k gaps of one word > G) <= k * q_true^G, q_true = 1 - p <= q(1+u)
    qf = Fr(q) * (1 + u)
    res = {}
    for name, vec, k in (("U", law, k0), ("V", prev, k0 - 1), ("Uprev", prev, k0 - 1)):
        N = 3 ** k
        if name == "V":
            I = np.floor(vec * (1.0 - RHO) * float(2 ** B)).astype(np.uint64)
            I = np.where(I > 0, I - np.uint64(1), I)       # absolute slack 2^-60: covers any underflow in the recursion
        else:
            I = np.ceil(vec * (1.0 + RHO) * float(2 ** B)).astype(np.uint64) + np.uint64(1)   # +1: absolute slack 2^-60 (underflow)
        C, mass2 = coll_exact(I)
        assert mass2 == sum(int(x) for x in I.reshape(-1, 1 << 12 if len(I) % (1 << 12) == 0 else 1).sum(axis=1, dtype=np.uint64)) ** 2 if len(I) < 3 ** 13 else mass2 > 0
        P = Fr(C, 2 ** (4 * B))
        if name == "V":
            out["Qlow_km1"] = str(N * P); out["Qlow_km1_f"] = float(N * P)
        else:
            tau = k * qf ** G
            Pup = P + 4 * tau
            key = "Qbar_k" if name == "U" else "Qbar_km1"
            out[key] = str(N * Pup); out[key + "_f"] = float(N * Pup)
        out["mass_" + name] = float(I.astype(np.float64).sum() / 2.0 ** B)
    Sbar = Fr(out["Qbar_k"]) - Fr(out["Qlow_km1"])
    out["Sbar"] = str(Sbar); out["Sbar_f"] = float(Sbar)
    out["seconds"] = round(time.time() - t0, 1)
    return out

if __name__ == "__main__":
    k0 = int(sys.argv[1]); p = float(sys.argv[2])
    G = int(sys.argv[3]) if len(sys.argv) > 3 else (90 if p >= 0.5 else 130)
    out = certify(p, k0, G)
    with open(f"moment3_k{k0}.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.items() if not k in ("Qbar_k", "Qlow_km1", "Qbar_km1", "Sbar")}), flush=True)
