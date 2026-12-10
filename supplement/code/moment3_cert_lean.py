#!/usr/bin/env python3
"""memory-lean variant of moment3_cert.py (same mathematics, same integers U, V; the fold and the limb dot products
are done chunk by chunk).  Used for k0 = 17.  `python3 -B moment3_cert_lean.py selftest` checks that it returns exactly the same
exact fractions as moment3_cert.certify for k0 = 12, 13.
Usage: python3 -B moment3_cert_lean.py k0 p [G]   -> appends one JSON line to moment3_k<k0>.jsonl"""
import sys, json, time
from fractions import Fraction as Fr
import numpy as np
import gmpy2
import moment3_cert as C1

SLOT = C1.SLOT
NL = SLOT // 4

def coll_exact2(Uint):
    N = len(Uint)
    arr = np.zeros((N, SLOT), dtype=np.uint8)
    arr[:, :8] = Uint.astype('<u8').view(np.uint8).reshape(N, 8)
    big = gmpy2.mpz(int.from_bytes(arr.tobytes(), 'little'))
    del arr
    sq = big * big
    del big
    raw = gmpy2.to_binary(sq)            # 2 header bytes, then the magnitude, little-endian
    del sq
    assert raw[0] == 1 and raw[1] == 1
    need = 2 * N * SLOT
    body = bytes(raw[2:]) if False else None
    mv = memoryview(raw)[2:]
    L = len(mv)
    assert L <= need
    mask = np.uint64(0xFFFFFFFF)
    CH = 1 << 21
    acc_hi = [[0] * NL for _ in range(NL)]; acc_lo = [[0] * NL for _ in range(NL)]
    mass = [0] * NL
    def limbs(c0, c1):
        """limbs of coefficients c0..c1-1 of the product (zero-padded beyond the stored length)."""
        b0 = c0 * SLOT; b1 = c1 * SLOT
        out = np.zeros((c1 - c0) * SLOT, dtype=np.uint8)
        if b0 < L:
            seg = np.frombuffer(mv[b0:min(b1, L)], dtype=np.uint8)
            out[:len(seg)] = seg
        return out.view('<u4').reshape(c1 - c0, NL).astype(np.uint64)
    for c0 in range(0, N, CH):
        c1 = min(N, c0 + CH)
        a = limbs(c0, c1); b = limbs(N + c0, N + c1)
        f = np.empty_like(a)
        carry = np.zeros(c1 - c0, dtype=np.uint64)
        for i in range(NL):
            s = a[:, i] + b[:, i] + carry
            f[:, i] = s & mask
            carry = s >> np.uint64(32)
        assert int(carry.max()) == 0
        for i in range(NL):
            mass[i] += int(f[:, i].sum(dtype=np.uint64))
            for j in range(i, NL):
                pr = f[:, i] * f[:, j]
                acc_hi[i][j] += int((pr >> np.uint64(32)).sum(dtype=np.uint64))
                acc_lo[i][j] += int((pr & mask).sum(dtype=np.uint64))
    tot = 0
    for i in range(NL):
        for j in range(i, NL):
            d = (acc_hi[i][j] << 32) + acc_lo[i][j]
            tot += (d if i == j else 2 * d) << (32 * (i + j))
    total_mass = sum(mass[i] << (32 * i) for i in range(NL))
    return tot, total_mass

def certify2(p, k0, G):
    C1.coll_exact = coll_exact2
    return C1.certify(p, k0, G)

if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        for p, k0 in ((0.63, 12), (0.66, 13)):
            keep = C1.coll_exact
            a = C1.certify(p, k0, 60)
            b = certify2(p, k0, 60)
            C1.coll_exact = keep
            same = all(a[k] == b[k] for k in ("Qbar_k", "Qlow_km1", "Qbar_km1", "Sbar"))
            print(f"p={p} k0={k0}: lean variant returns the same exact fractions: {same}; Sbar = {a['Sbar_f']:.6e}; time {a['seconds']}s vs {b['seconds']}s", flush=True)
            assert same
    else:
        k0 = int(sys.argv[1]); p = float(sys.argv[2])
        G = int(sys.argv[3]) if len(sys.argv) > 3 else 60
        out = certify2(p, k0, G)
        with open(f"moment3_k{k0}.jsonl", "a") as fh:
            fh.write(json.dumps(out) + "\n")
        print(json.dumps({k: v for k, v in out.items() if not k in ("Qbar_k", "Qlow_km1", "Qbar_km1", "Sbar")}), flush=True)
