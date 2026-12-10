# Floating-point cross-check of the constants and final inequalities of Theorems 3 and 4 (independent of the certificate scripts).
import numpy as np, math, sys, json, time
th=math.log2(3); beta=1/th
def H(p): return -p*math.log2(p)-(1-p)*math.log2(1-p)
def D(p,r): return p*math.log2(p/r)+(1-p)*math.log2((1-p)/(1-r))
# ---------- 2-adic ----------
def counts(n):
    x=np.arange(2**n,dtype=np.int64); c=np.zeros(2**n,dtype=np.int64)
    for _ in range(n):
        o=x&1; c+=o; x=np.where(o==1,(3*x+1)>>1,x>>1)
    return c
def S2(cnt,n,p):   # S_n(p) = sum over odd xi of |psi|^4 ; also Q(n)
    P=np.exp(cnt*math.log(p)+(n-cnt)*math.log(1-p))
    f=np.abs(np.fft.rfft(P))**4
    S=2*f[1::2].sum()
    Q=f[0]+f[-1]+2*f[1:-1].sum()
    return S,Q
# ---------- 3-adic ----------
def law3(k,pp):
    L=np.array([1.0])
    for j in range(1,k+1):
        m=3**j; A=np.zeros(m); A[1::3]=L          # A[1+3z']=L[z']
        out=np.zeros(m); idx=np.arange(m,dtype=np.int64); w=pp; tot=0.0; g=1
        cur=idx.copy()
        while w>1e-18:
            cur=(cur*2)%m                             # cur = z*2^g
            out+=w*A[cur]; tot+=w; w*=(1-pp); g+=1
        L=out/tot
    return L
def Q3(L):
    f=np.abs(np.fft.rfft(L))**4
    n=len(L)
    return f[0]+2*f[1:].sum()      # n odd: no Nyquist term
def S3Q(k,pp):
    Lk=law3(k,pp)
    # law mod 3^(k-1) is the push-forward
    Lk1=Lk.reshape(3,-1).sum(axis=0)
    return Q3(Lk)-Q3(Lk1), Q3(Lk)
def kappa(S,k0):
    lo,hi=1.0,1.0+S+1e-15
    for _ in range(200):
        mid=(lo+hi)/2
        if mid**(k0-1)*(mid-1)>=S: hi=mid
        else: lo=mid
    return math.log2(hi)
out={}
t0=time.time()
# 2-adic table check at beta
for n in (8,12,14,16,20,22):
    c=counts(n); S,Q=S2(c,n,beta); out[f"S2_{n}_beta"]=S; out[f"Q2_{n}_beta"]=Q
    print("2adic n",n,"S",S,"Q",Q,"c^(n)",math.log2(Q)/n,flush=True)
c22=counts(22); c14=counts(14)
grid=np.round(np.arange(0.02,0.9801,0.0005),4)
chat=np.array([math.log2(1+S2(c22,22,p)[0]) for p in grid])
c14g=np.array([math.log2(S2(c14,14,p)[1])/14 for p in grid])
cstar=np.minimum(chat,c14g)
chb=math.log2(1+S2(c22,22,beta)[0]); print("chat22(beta)",chb,"time",time.time()-t0,flush=True)
Dg=np.array([D(p,beta) for p in grid]); v=th*grid-1
# Theorem 3, s=22
I,mp,mm=-0.00316687024,0.12569151792,0.12430865467
chi=Dg-(cstar-chb)/4
print("Theorem 3 (s=22): min margin line+ ",(chi-(I+mp*v)).min()," line- ",(chi-(I-mm*v)).min()," mu sum-1/4",mp+mm-0.25,
      " g",1-chb+4*I," exponent",(4*H(beta)-(1-chb+4*I))/3,flush=True)
# 3-adic reference data
refs14=[0.5,0.55,0.58,0.6,0.61,0.62,0.625,0.63,0.635,0.64,0.645,0.65,0.66,0.67,0.68,0.69,0.7,0.72,0.74,0.76,0.78,0.8]
refs16=[0.6,0.61,0.62,0.625,0.63,0.635,0.64,0.65,0.66,0.67,0.68,0.7]
refs17=[0.61,0.62,0.625,0.63,0.635,0.64,0.65,0.66]
kap={}
def run(k0,refs,tag):
    for pp in refs:
        S,Q=S3Q(k0,pp); ka=min(kappa(S,k0),math.log2(Q)/k0)
        kap.setdefault(tag,{})[pp]=ka
        print("3adic k0",k0,"p'",pp,"Q",round(Q,6),"S",S,"kappa",round(ka,6),"t",round(time.time()-t0),flush=True)
def hybrid(tags,t,I):
    best={}
    for tg in tags:
        for pp,ka in kap[tg].items(): best[pp]=min(best.get(pp,9),ka)
    c3=th*grid.copy()
    for pp,ka in best.items():
        c3=np.minimum(c3,np.array([4*D(p,pp)+p*ka for p in grid]))
    A=Dg-(cstar-chb)/4-(I-(t/4)*v)
    B=Dg-(t*cstar+(1-t)*c3-chb)/4-I
    g=1-chb+4*I
    print("HYBRID",tags,"t",t,"I",I,"min margin A",A.min(),"at p",grid[A.argmin()],"min margin B",B.min(),"at p",grid[B.argmin()],
          "g",g,"exponent",(4*H(beta)-g)/3,flush=True)
run(14,refs14,"k14"); hybrid(["k14"],0.29,-0.00107389)
if len(sys.argv)>1 and int(sys.argv[1])>=16:
    run(16,refs16,"k16"); hybrid(["k14","k16"],0.235,-0.00072197)
if len(sys.argv)>1 and int(sys.argv[1])>=17:
    run(17,refs17,"k17"); hybrid(["k14","k16","k17"],0.21,-0.0005887)
