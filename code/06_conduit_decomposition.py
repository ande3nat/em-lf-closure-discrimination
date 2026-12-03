import numpy as np
from numpy.linalg import eigvals
al,pib,s0,rs,ell,gam,th,phiY=1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5
es,f=0.05,1.0
CONDUIT=f*ell*0.15+1.0   # =1.255, the baseline total we hold fixed

def J(phil,kp,kr):
    a11=al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
    a12=-al*(kp*(rs+f*ell*es)+kr*es)
    a13=-al*(f*ell*kp+kr)
    return np.array([[a11,a12,a13],[gam*ell,-gam,0.0],
                     [th*(phiY-phil*ell),th*phil,-th]])
def hopf(kp,kr):
    fn=lambda p: eigvals(J(p,kp,kr)).real.max()
    lo,hi=0,8
    if fn(hi)<0: return np.inf
    for _ in range(60):
        m=(lo+hi)/2
        if fn(m)<0: lo=m
        else: hi=m
    return 0.5*(lo+hi)

print(f"conduit held fixed at {CONDUIT:.3f}; vary cost-of-capital share lambda")
print(f"{'lambda':>7} {'kappa_prime':>12} {'kappa_r':>8} {'a13':>8} {'Hopf':>8} {'defensible?':>11}")
for lam in [0.0,0.2,0.4,0.6,0.8,0.9,1.0]:
    kr_eff=CONDUIT*lam
    kp_eff=CONDUIT*(1-lam)/(f*ell)
    a13=-al*(f*ell*kp_eff+kr_eff)   # sanity: should be constant = -1.255
    h=hopf(kp_eff,kr_eff)
    defens = "yes" if 0.10<=kp_eff<=0.20 else "no (kp off)"
    print(f"{lam:>7.2f} {kp_eff:>12.4f} {kr_eff:>8.4f} {a13:>8.4f} {h:>8.4f} {defens:>11}")
print("\n  a13 column should be constant (-1.255) => total conduit truly held fixed")
print("  if Hopf MOVES across lambda => composition matters => channels distinguishable")
print(f"\n  baseline sits at lambda = {1.0/1.255:.3f} (kr=1.0 of 1.255)")

# frequency/period too — do the channels leave a signature in the cycle, not just its onset?
print("\n  cycle frequency at the Hopf, across composition:")
for lam in [0.4,0.8,1.0]:
    kr_eff=CONDUIT*lam; kp_eff=CONDUIT*(1-lam)/(f*ell)
    h=hopf(kp_eff,kr_eff); ev=eigvals(J(h,kp_eff,kr_eff)); om=abs(ev[np.argmax(ev.real)].imag)
    print(f"    lambda={lam}: Hopf={h:.3f}, freq={om:.4f}, period={2*np.pi/om:.1f}")