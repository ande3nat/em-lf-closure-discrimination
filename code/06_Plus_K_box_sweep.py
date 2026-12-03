import numpy as np
from numpy.linalg import eigvals

al,pib,s0,rs,ell,gam,th,phiY = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5
f,es = 1.0,0.05
rng = np.random.default_rng(1)

def hopf(kp,kr):
    def J(phil):
        a11 = al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
        a12 = -al*(kp*(rs+f*ell*es)+kr*es); a13 = -al*(f*ell*kp+kr)
        return np.array([[a11,a12,a13],[gam*ell,-gam,0.0],
                         [th*(phiY-phil*ell),th*phil,-th]])
    fn = lambda p: eigvals(J(p)).real.max()
    lo,hi = 0.0,3.0
    if fn(hi) < 0: return np.nan
    for _ in range(60):
        m = 0.5*(lo+hi)
        if fn(m) < 0: lo = m
        else: hi = m
    return 0.5*(lo+hi)

N = 4000
kps = rng.uniform(0.10,0.20,N)
krs = rng.uniform(0.8,1.2,N)
H   = np.array([hopf(a,b) for a,b in zip(kps,krs)])
K   = f*ell*kps + krs               # total conduit
lam = krs/K                          # composition (cost-of-capital share)

print("=== joint anchored box (kp in [.10,.20], kr in [.8,1.2]) ===")
print(f"Hopf range: [{np.nanmin(H):.4f}, {np.nanmax(H):.4f}]")
print(f"percentiles 5/50/95: {np.nanpercentile(H,5):.4f} / {np.nanpercentile(H,50):.4f} / {np.nanpercentile(H,95):.4f}")
print(f"total spread: {(np.nanmax(H)-np.nanmin(H))/np.nanmedian(H)*100:.1f}% of median")
print(f"in-band [0.1,0.5] share: {np.mean((H>=0.1)&(H<=0.5))*100:.1f}%")
print(f"\nimplied composition range in box: lambda in [{lam.min():.3f},{lam.max():.3f}]")
print(f"implied conduit range: K in [{K.min():.3f},{K.max():.3f}]")

# THE composition question: fixed strength, defensible mixes only
for tol in [0.02, 0.05]:
    sel = np.abs(K-1.255) < tol*1.255
    Hs, ls = H[sel], lam[sel]
    print(f"\n=== fixed-conduit slice |K-1.255|<{tol*100:.0f}%  (n={sel.sum()}) ===")
    print(f"lambda range on slice: [{ls.min():.3f},{ls.max():.3f}]")
    print(f"Hopf range: [{Hs.min():.4f},{Hs.max():.4f}]  spread = {(Hs.max()-Hs.min()):.4f}")
    print(f"as % of slice median: {(Hs.max()-Hs.min())/np.median(Hs)*100:.1f}%")
    # slope of Hopf in lambda on the slice (the composition sensitivity)
    A = np.polyfit(ls,Hs,1)
    print(f"dHopf/dlambda on slice ~ {A[0]:+.3f}")

# decomposition: how much of total variation is strength vs composition
from numpy.polynomial import polynomial as P
c = np.corrcoef(np.vstack([H,K,lam]))
print(f"\ncorr(Hopf, K) = {c[0,1]:+.3f}   corr(Hopf, lambda) = {c[0,2]:+.3f}")