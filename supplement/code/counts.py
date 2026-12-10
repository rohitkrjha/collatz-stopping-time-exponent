#!/usr/bin/env python3
"""exact integers
    N_K(s) = #{(a,b,c,d) in (Z/2^s)^4 : a+b = c+d (mod 2^s),  k(a)+k(b)+k(c)+k(d) = K},
k(a) = number of odd terms among a, T(a), ..., T^{s-1}(a),  T(x) = x/2 or (3x+1)/2.

Three independent methods:
  G : Kronecker substitution, one exact big-integer squaring (gmpy2)        -- any s (memory permitting)
  D : direct enumeration of pairs (numpy int64 histograms)                   -- s <= 14
  B : brute-force enumeration of 4-tuples in pure Python                     -- s <= 5
Usage: python3 -B counts.py G 14      (writes nk_s14.json)
       python3 -B counts.py check 12  (methods G, D [, B] compared for s = 1..12)
"""
import sys, json, time
import numpy as np

def kvec(s):
    n = 1 << s
    y = np.arange(n, dtype=np.int64)
    k = np.zeros(n, dtype=np.int64)
    for _ in range(s):
        odd = y & 1
        k += odd
        y = np.where(odd == 1, (3 * y + 1) >> 1, y >> 1)
    return k

def kvec_py(s):
    out = []
    for a in range(1 << s):
        y, k = a, 0
        for _ in range(s):
            if y & 1:
                k += 1; y = (3 * y + 1) // 2
            else:
                y //= 2
        out.append(k)
    return out

def gram_exact(nmat, s):
    """sum_c n_c[j] n_c[j'] as Python ints (chunked so that int64 cannot overflow)."""
    rows, w = nmat.shape
    G = [[0] * w for _ in range(w)]
    chunk = max(1, min(rows, 1 << max(0, 62 - 2 * s)))
    for start in range(0, rows, chunk):
        A = nmat[start:start + chunk].astype(np.int64)
        g = A.T @ A
        for i in range(w):
            gi = g[i]
            Gi = G[i]
            for j in range(w):
                Gi[j] += int(gi[j])
    return G

def NK_from_gram(G, s):
    w = 2 * s + 1
    N = [0] * (4 * s + 1)
    for i in range(w):
        for j in range(w):
            N[i + j] += G[i][j]
    return N

def method_G(s):
    import gmpy2
    n = 1 << s
    w = 2 * s + 1
    k = kvec(s)
    arr = np.zeros((n, w), dtype=np.uint32)
    arr[np.arange(n), k] = 1
    F = gmpy2.mpz(int.from_bytes(arr.tobytes(), 'little'))
    del arr
    F2 = F * F
    del F
    nbytes = 4 * (2 * n) * w
    buf = int(F2).to_bytes(nbytes, 'little')
    del F2
    full = np.frombuffer(buf, dtype=np.uint32).reshape(2 * n, w)
    nmat = full[:n].astype(np.int64) + full[n:].astype(np.int64)   # fold c' >= 2^s
    assert int(nmat.sum()) == n * n
    assert (nmat.sum(axis=1) == n).all()
    return NK_from_gram(gram_exact(nmat, s), s)

def method_D(s):
    n = 1 << s
    w = 2 * s + 1
    k = kvec(s)
    a = np.arange(n, dtype=np.int64)
    rows_per = max(1, min(n, (1 << 22) // n))
    nmat = np.zeros((n, w), dtype=np.int64)
    for start in range(0, n, rows_per):
        c = np.arange(start, min(n, start + rows_per), dtype=np.int64)
        idx = (c[:, None] - a[None, :]) & (n - 1)
        vals = k[None, :] + k[idx]
        off = (np.arange(len(c), dtype=np.int64) * w)[:, None]
        h = np.bincount((vals + off).ravel(), minlength=len(c) * w).reshape(len(c), w)
        nmat[start:start + len(c)] = h
    return NK_from_gram(gram_exact(nmat, s), s)

def method_B(s):
    n = 1 << s
    k = kvec_py(s)
    N = [0] * (4 * s + 1)
    for a in range(n):
        for b in range(n):
            for c in range(n):
                d = (a + b - c) % n
                N[k[a] + k[b] + k[c] + k[d]] += 1
    return N

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "G":
        for s in map(int, sys.argv[2:]):
            t0 = time.time()
            N = method_G(s)
            assert sum(N) == 8 ** s, "sum N_K != 2^{3s}"
            json.dump({"s": s, "N": [str(x) for x in N]}, open(f"nk_s{s}.json", "w"))
            print(f"s={s}: N_K computed by method G in {time.time()-t0:.1f}s; sum = 2^(3s) ok; N_0={N[0]} N_4s={N[-1]}", flush=True)
    elif mode == "check":
        smax = int(sys.argv[2])
        for s in range(1, smax + 1):
            t0 = time.time()
            NG = method_G(s)
            ND = method_D(s) if s <= 14 else None
            NB = method_B(s) if s <= 5 else None
            ok = (ND is None or NG == ND) and (NB is None or NG == NB) and sum(NG) == 8 ** s
            print(f"s={s}: G==D: {None if ND is None else NG==ND}; G==B: {None if NB is None else NG==NB}; sum=8^s: {sum(NG)==8**s}; "
                  f"{time.time()-t0:.1f}s", flush=True)
            assert ok
            json.dump({"s": s, "N": [str(x) for x in NG]}, open(f"nk_s{s}.json", "w"))
