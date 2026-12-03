import numpy as np
from numpy.linalg import eigvals
al,pib,s0,rs,ell,gam,th,eta,phiY,psi0=1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5,0.5,0.5
kp,kr,f=0.15,1.0,1.0
mu=psi0*s0/ell

def J_EM(phil,es):
    a11=al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
    a12=-al*(kp*(rs+f*ell*es)+kr*es); a13=-al*(f*ell*kp+kr)
    return np.array([[a11,a12,a13],[gam*ell,-gam,0.0],[th*(phiY-phil*ell),th*phil,-th]])
def hopf_EM(es):
    fn=lambda p: eigvals(J_EM(p,es)).real.max()
    lo,hi=0,8
    if fn(hi)<0: return np.inf
    for _ in range(60):
        m=(lo+hi)/2
        if fn(m)<0: lo=m
        else: hi=m
    return 0.5*(lo+hi)

def J_LF(phil,b,es):
    drdi,drdpsi=1.0,es*s0/mu; Lstar=psi0*s0/mu; dLdY=psi0*s0/mu; dxdY=pib-f*rs*dLdY
    a11=al*(kp*dxdY-s0); a12=al*(kp*(-f*Lstar)-kr*drdi)
    dLdpsi=s0/mu; dxdpsi=-(f*rs)*dLdpsi-f*Lstar*drdpsi
    a13=al*(kp*dxdpsi-kr*drdpsi)
    a21=th*phiY;a22=-th;a23=th*phil*(s0/mu); a32=eta*b*drdi; a33=-eta+eta*b*drdpsi
    return np.array([[a11,a12,a13],[a21,a22,a23],[0,a32,a33]])
def bstar(es):
    def eroded(b): return max(eigvals(J_LF(p,b,es)).real.max() for p in np.linspace(0.1,0.5,50))>0
    lo,hi=0.3,4.0
    if not eroded(hi): return None
    for _ in range(60):
        m=(lo+hi)/2
        if eroded(m): hi=m
        else: lo=m
    return 0.5*(lo+hi)

print("eta_s sensitivity of the three headline quantities:")
print(f"{'eta_s':>7} {'EM Hopf':>9} {'in band?':>9} {'b* (erosion)':>13} {'margin/anchor':>14}")
for es in [0.0,0.02,0.05,0.08,0.10]:
    h=hopf_EM(es); bs=bstar(es)
    inb = "yes" if 0.1<=h<=0.5 else "NO"
    marg = f"{bs/0.875:.2f}x" if bs else "n/a"
    print(f"{es:>7.2f} {h:>9.4f} {inb:>9} {bs if bs else float('nan'):>13.4f} {marg:>14}")
print("\n  (headline survives if: EM Hopf stays in-band AND b* stays > anchored ~0.875 across the range)")