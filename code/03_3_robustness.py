import numpy as np
from numpy.linalg import eigvals
rng = np.random.default_rng(0)
al = 1.0

def coeffs(phil,phiY,kp,kr,es,f,s0,rs,ell,gam,th,pib):
    a11=al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
    a12=-al*(kp*(rs+f*ell*es)+kr*es); a13=-al*(f*ell*kp+kr)
    J=np.array([[a11,a12,a13],[gam*ell,-gam,0.0],[th*(phiY-phil*ell),th*phil,-th]])
    c2=-np.trace(J)
    c1=sum(np.linalg.det(J[np.ix_(q,q)]) for q in [(0,1),(0,2),(1,2)])
    c0=-np.linalg.det(J); return c2,c1,c0,J

def hopf_closed(pars):
    phiY,kp,kr,es,f,s0,rs,ell,gam,th,pib = pars
    c2,c1_0,c0,_ = coeffs(0.0,phiY,kp,kr,es,f,s0,rs,ell,gam,th,pib)
    return (c1_0*c2 - c0)/(al*ell*th*c2*(f*ell*kp+kr))

def sample():
    return [rng.uniform(0.2,0.8),            # phiY
            rng.uniform(0.10,0.20),          # kp  (anchored)
            rng.uniform(0.8,1.2),            # kr  (anchored)
            rng.uniform(0.0,0.08),           # es  (provisional anchor)
            rng.uniform(0.5,1.0),            # f   (repricing share) -- now swept
            0.20*rng.uniform(0.9,1.1),       # s0  +-10%
            0.03,                            # rs  (fixed: definitional r*)
            1.7*rng.uniform(0.9,1.1),        # ell +-10%
            0.3*rng.uniform(0.9,1.1),        # gam +-10%
            0.25*rng.uniform(0.9,1.1),       # th  +-10%
            0.30*rng.uniform(0.9,1.1)]       # pib +-10%

# validate closed form vs bisection at 3 random full-box points
print("closed-form vs bisection (full box):")
for _ in range(3):
    p=sample(); hc=hopf_closed(p)
    fn=lambda ph: eigvals(coeffs(ph,*p[:1] and p[0:1]+p[1:])[3] if False else coeffs(ph,p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10])[3]).real.max()
    lo,hi=0,5
    for _ in range(60):
        m=(lo+hi)/2
        if fn(m)<0: lo=m
        else: hi=m
    print(f"   closed={hc:.4f}  bisect={0.5*(lo+hi):.4f}  diff={abs(hc-0.5*(lo+hi)):.1e}")

N=30000; inb=below=above=0; hs=[]; failpars=[]
for _ in range(N):
    p=sample(); h=hopf_closed(p); hs.append(h)
    if 0.1<=h<=0.5: inb+=1
    elif h<0.1: below+=1
    else: above+=1; failpars.append(p)
hs=np.array(hs)
print(f"\nN={N} over FULL box (anchored + f + ±10% on s0,ell,gam,th,pib):")
print(f"   in-band [0.1,0.5]: {inb/N:.1%}")
print(f"   below (<0.1): {below/N:.1%}    above (>0.5): {above/N:.1%}")
print(f"   median {np.median(hs):.3f}   5-95 pctile [{np.percentile(hs,5):.3f}, {np.percentile(hs,95):.3f}]")
if failpars:
    fp=np.array(failpars)
    names=['phiY','kp','kr','es','f','s0','rs','ell','gam','th','pib']
    print("   above-band failures cluster at (mean of each param):")
    for i,nm in enumerate(names):
        print(f"      {nm}: {fp[:,i].mean():.3f}", end="")
    print()