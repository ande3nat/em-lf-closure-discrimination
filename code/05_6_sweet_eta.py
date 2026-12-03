import numpy as np
from numpy.linalg import eigvals
al,pib,s0,rs,ell,gam,th,phiY,psi0 = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5,0.5
kp,kr,es,f = 0.15,1.0,0.05,1.0
mu = psi0*s0/ell
def J_LF(phil,b,zeta,eta):
    drdi,drdpsi = 1.0, es*s0/mu
    Lstar=psi0*s0/mu; dLdY=psi0*s0/mu; dxdY=pib-f*rs*dLdY
    a11=al*(kp*dxdY-s0)
    a12=al*(kp*(-f*Lstar)-kr*drdi-zeta*drdi)
    dLdpsi=s0/mu; dxdpsi=-(f*rs)*dLdpsi-f*Lstar*drdpsi
    a13=al*(kp*dxdpsi-kr*drdpsi-zeta*drdpsi)
    a21=th*phiY;a22=-th;a23=th*phil*(s0/mu)
    a32=eta*b*drdi;a33=-eta+eta*b*drdpsi
    return np.array([[a11,a12,a13],[a21,a22,a23],[0,a32,a33]])
def eroded(b,eta,zeta=0):
    return max(eigvals(J_LF(p,b,zeta,eta)).real.max() for p in np.linspace(0.1,0.5,60))>0
def bstar(eta):
    lo,hi=0.3,4.0
    if not eroded(hi,eta): return None
    for _ in range(60):
        m=(lo+hi)/2
        if eroded(m,eta): hi=m
        else: lo=m
    return 0.5*(lo+hi)
print("does b* scale as const/eta (pure gating) or bend (eta's own damping)?")
print(f"{'eta':>6} {'b*':>8} {'eta*b*':>8}")
for eta in [0.25,0.5,0.75,1.0,1.5,2.0]:
    bs=bstar(eta)
    print(f"{eta:>6} {bs:>8.4f} {eta*bs:>8.4f}" if bs else f"{eta:>6}   no erosion")