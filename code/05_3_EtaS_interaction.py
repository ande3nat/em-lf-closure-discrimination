import numpy as np
from numpy.linalg import eigvals
al,pib,s0,rs,ell,gam,th,eta,phiY,psi0 = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5,0.5,0.5
kp,kr,es,f = 0.15,1.0,0.05,1.0
mu = psi0*s0/ell
def J_LF(phil,b,zeta=0.0):
    drdi,drdpsi = 1.0, es*s0/mu
    Lstar = psi0*s0/mu; dLdY = psi0*s0/mu; dxdY = pib - f*rs*dLdY
    a11 = al*(kp*dxdY - s0)
    a12 = al*(kp*(-f*Lstar) - kr*drdi - zeta*drdi)
    dLdpsi = s0/mu; dxdpsi = -(f*rs)*dLdpsi - f*Lstar*drdpsi
    a13 = al*(kp*dxdpsi - kr*drdpsi - zeta*drdpsi)
    a21=th*phiY; a22=-th; a23=th*phil*(s0/mu)
    a32=eta*b*drdi; a33=-eta+eta*b*drdpsi
    return np.array([[a11,a12,a13],[a21,a22,a23],[0,a32,a33]])

# find b* where LF first destabilizes at some phi_l in [0.1,0.5]
def eroded(b):
    return max(eigvals(J_LF(p,b)).real.max() for p in np.linspace(0.1,0.5,50)) > 0
lo,hi=1.0,2.5
for _ in range(50):
    m=(lo+hi)/2
    if eroded(m): hi=m
    else: lo=m
bstar=0.5*(lo+hi)
print(f"exact b* (in-band erosion, eta_s live) = {bstar:.4f}")
# which phi_l and what character at b*?
p_at = max(np.linspace(0.1,0.5,50), key=lambda p: eigvals(J_LF(p,bstar)).real.max())
ev=eigvals(J_LF(p_at,bstar)); lead=ev[np.argmax(ev.real)]
print(f"  erodes at phi_l={p_at:.3f}, leading eig={lead:.4f} ({'Hopf' if abs(lead.imag)>1e-4 else 'real'})")
# compare: turn eta_s OFF to isolate the interaction's effect
def J_noES(phil,b): 
    J=J_LF(phil,b); # rebuild with es=0 in the b33 term only
    return J
# cleaner: recompute b* with es=0 entirely
es_save=es
def eroded_noES(b):
    global es; es=0.0
    r=max(eigvals(J_LF(p,b)).real.max() for p in np.linspace(0.1,0.5,50))>0
    es=es_save; return r
lo,hi=1.0,2.5
for _ in range(50):
    m=(lo+hi)/2
    if eroded_noES(m): hi=m
    else: lo=m
print(f"  b* with eta_s=0 (no interaction) = {0.5*(lo+hi):.4f}")