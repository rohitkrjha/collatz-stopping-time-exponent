#!/usr/bin/env python3
"""Check the four moment certificates and both counting estimates.
Uses only the Python standard library. Run regenerate.py to rebuild the inputs.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import sys

def ln(x):
    assert F(1,3) <= x <= 3
    z = (x-1)/(x+1)
    y = z*z
    n = 45
    s = sum(2*z*y**j/(2*j+1) for j in range(n))
    err = 2*abs(z)*y**n/((2*n+1)*(1-y))
    return s-err,s+err

from functools import lru_cache

@lru_cache(None)
def lg(x):
    a,b = ln(F(x))
    l,u = ln(F(2))
    v = [t/d for t in (a,b) for d in (l,u)]
    scale = 10**18
    return F(min(v)*scale//1,scale), F(max(v)*scale//1+1,scale)


ROWS = [
    (2,21,5747,10000,20,1234053963,'0.000045',1320864,10234458743682,4),
    (2,23,129,200,6,1932379464,'0.000233',3061819,48047763418996,18),
    (3,16,127,200,2,5463273881,'0.001970',33726082,940426661163392,3441),
    (2,18,301,500,3,9689298,'0.000003',84542,124318735041626,4),
]

def verify_rates(path):
    data = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    assert len(data) == len(ROWS)
    for item, (q,m,a,b,P,z,d,D,M,E) in zip(data, ROWS):
        keys = 'base n a b P rho deficit largest error'.split()
        assert tuple(item[k] for k in keys) == (q,m,a,b,P,z,D,M,E)
        assert E == 2 + (2*D*(M+D)+(1<<64)-1)//(1<<64)
        S = F(item['S'])
        R = 1 + F(z,10**12)
        prev = R - F(1,10**12)
        assert 0 <= prev**(m-1)*(prev-1) < S <= R**(m-1)*(R-1)
        assert lg(R)[1] <= 2*P*F(d)
        print(f"rate q={q}, m={m}, P={P}: OK")

def long():
    # Endpoints of each affine piece. Round down only for printing.
    c, cut = F('0.9229'), F('0.65403')
    out = []
    for i, (q,m,a,b,P,z,d,*_) in enumerate(ROWS[:3]):
        u, r = F(P-1,2*P), F(a,b)
        for end in (i,i+1):
            bounds=[]
            for th,h,x,y in product(lg(3),lg(F(5747,4253)),lg(r),lg(1-r)):
                beta = 1/th
                assert F('0.63') < beta < cut
                p = (F(0),beta,cut,F(1))[end]
                D = 1-u*max(1,th*p)
                assert F('0.525') <= D <= F('0.75')
                G = -p*x-(1-p)*y + (F(d)-u if q==2 else p*(F(d)-u*th))
                bounds.append(c*D-h*(p-beta)-G)
            out.append(min(bounds))
    assert all(x>F(4,10**6) for x in out)
    print("long: endpoint margins (millionths, rounded down)",[int(x*10**6) for x in out])

def short():
    # For 1 <= b <= 4/3 put p=b/theta. At each corner of the
    # log intervals, b times the gap is quadratic in b.
    c = F('0.9288')
    low, mid, high = [], [[],[]], []
    ranges = [lg(3),lg(F(301,199))]
    for i in (3,1,2):
        r = F(ROWS[i][2],ROWS[i][3])
        ranges.extend([lg(r),lg(1-r)])
    ds,dm,dh = [F(ROWS[i][6]) for i in (3,1,2)]
    for th,h,xs,ys,xm,ym,xh,yh in product(*ranges):
        beta = 1/th
        def target(p):
            return c*F(2,3)-h*(p-beta)
        for p in (0,beta):
            low.append(target(p)+p*xs+(1-p)*ys-ds+F(1,3))
        def gap(b):
            p = b*beta
            gm = -p*xm-(1-p)*ym+dm-F(5,12)
            gh = -p*xh-(1-p)*yh+p*dh-b/4
            return b*(target(p)-gh)-(2-3*b/2)*(gm-gh)
        cut = F(209,200)
        for i,(a,b) in enumerate(((F(1),cut),(cut,F(4,3)))):
            left,right = gap(a),gap(b)
            middle = 2*gap((a+b)/2)-(left+right)/2
            mid[i].append((left,middle,right))
        for p in (4*beta/3,F(1)):
            high.append(target(p)+p*xh+(1-p)*yh+F(1,3)-4*beta*dh/3)
    out=[min(low)]+[min(v) for sub in mid for v in zip(*sub)]+[min(high)]
    assert all(x>F(32,10**6) for x in out)
    print("short: margins / Bernstein coefficients (millionths, rounded down)",
          [int(x*10**6) for x in out])

def stages():
    c = F('0.9229')
    assert 1-c+lg(F(5747,4253))[1] < F('0.512')
    assert 1-F('0.9288')+lg(F(301,199))[1] < F('0.669')
    assert F('1.91')*F('0.525')>1 and F('1.50')*F(2,3)==1
    a = F(1)
    for j in range(8):
        d = F(11,4)**j / 12500
        assert d<a/8 and c*a+F('0.512')*d < F('0.923')
        a -= d
    assert F('0.84') < a < F('0.86')
    assert 8*F('1.91')<16
    assert c+F('0.512')/20000 < F('0.92299')
    assert F('1.91')*20000 < 50000
    print("time, height and interval compression checks: OK")

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Assertions must be enabled; omit -O.")
    verify_rates(Path(sys.argv[1]) if len(sys.argv)>1 else
                 Path(__file__).with_name("certificates.jsonl"))
    long()
    short()
    stages()
