# Independent floating-point cross-check of the three-block theorem (P = 3, Q = 6) and of the pure 2-adic cases P = 3, 4.
import numpy as np, math, re
from math import comb
th=math.log2(3); beta=1/th; n=22
def H(p): return -p*math.log2(p)-(1-p)*math.log2(1-p)
x=np.arange(2**n,dtype=np.int64); cnt=np.zeros(2**n,dtype=np.int64)
for _ in range(n):
    o=x&1; cnt+=o; x=np.where(o==1,(3*x+1)>>1,x>>1)
def root(S,k0):
    lo,hi=1.0,1.0+S+1e-15
    for _ in range(200):
        mid=(lo+hi)/2
        if mid**(k0-1)*(mid-1)>=S: hi=mid
        else: lo=mid
    return hi
refs=[0.5]+[a/128 for a in range(66,97)]+[100/128,104/128]
eps={P:{} for P in (2,3,4,6)}
for rho in refs:
    if rho==0.5:
        for P in eps: eps[P][rho]=0.0
        continue
    law=np.exp(cnt*math.log(rho)+(n-cnt)*math.log(1-rho))
    f=np.fft.irfft(np.abs(np.fft.rfft(law))**2,2**n)*2**n          # density of D = y(W)-y(W') mod 2^n
    h=2**(n-1); phi=0.5*(f[:h]+f[h:]); tau=np.abs(f[:h]-phi)
    ps=np.sort(phi)[::-1]; ts=np.sort(tau)[::-1]
    for P in eps:
        S=sum(comb(P,j)*np.mean(ts**j*ps**(P-j)) for j in range(2,P+1,2))
        eps[P][rho]=math.log2(root(S,n))/(2*P)
    print("rho",round(rho,4),{P:float(f"{eps[P][rho]:.4g}") for P in eps},flush=True)
# 3-adic rates from the earlier cross-check output
kap={}
for line in open("expected_output/crosscheck.txt"):
    m=re.match(r"3adic k0 (\d+) p' ([\d.]+) Q ([\d.]+) S ([\d.e+-]+) kappa",line)
    if m:
        k0=int(m.group(1)); pp=float(m.group(2)); Q=float(m.group(3)); S=float(m.group(4))
        ka=min(math.log2(root(S,k0)),math.log2(Q)/k0); kap[pp]=min(kap.get(pp,9),ka)
grid=np.arange(0.001,0.9995,0.0002); v=th*grid-1
def lam(rho,e): return grid*math.log2(rho/beta)+(1-grid)*math.log2((1-rho)/(1-beta))-e
def env(P): return np.max(np.array([lam(r,eps[P][r]) for r in refs]),axis=0)
env3=np.max(np.array([grid*math.log2(pp/beta)+(1-grid)*math.log2((1-pp)/(1-beta))-grid*ka/4 for pp,ka in kap.items()]),axis=0)
def report(tag,P,I,mp,mm,chib,chia,wR):
    vp=P-1; w=vp/(2*P); g=1+I/w
    A=chib-(I-mm*v); B=chia-(I+mp*v)
    print(tag,"min margin (before-min line)",A.min(),"at p",round(grid[A.argmin()],4),"; (after-min line)",B.min(),"at p",round(grid[B.argmin()],4),
          "; mu+ <= wR:",mp<=wR,"; mu sum - wR:",mp+mm-wR,"; g",g,"; exponent",H(beta)-(P-1)/(P+1)*(g-H(beta)),flush=True)
# pure 2-adic
e3=env(3); report("P=3 pure 2-adic:",3,-1134457/200000000,671/4000,1987/12000,e3,e3,1/3)
e4=env(4); report("P=4 pure 2-adic:",4,-3674463/500000000,747/4000,753/4000,e4,e4,3/8)
# mixed (P,Q) = (3,6): w0 = 3/4, b0 = 1/2, bQ = 1/2, wR = 5/24
e2=env(2); e6=env(6)
report("P=3,Q=6 mixed:",3,-803009/250000000,269/3200,1193/9600,0.5*e2+0.5*e6,0.5*env3+0.5*e6,5/24)
