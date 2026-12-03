import numpy as np
al,pib,s0,rs,ell,gam,th,eta,phiY,psi0 = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5,0.5,0.5
kp,kr,es,f = 0.15,1.0,0.05,1.0
mu = psi0*s0/ell

# the bracket in the c0 slope (pure hand-checkable algebra, just evaluated):
bracket = ell*kp*rs - kp*pib + s0
print(f"bracket (ell*kp*r* - kp*pib + s0) = {bracket:.5f}")

# c0(0) = -det(J_LF) at phi_l=0, baseline (b=0,zeta=0). Need J_LF at Lambda=0.
def J_LF0():
    drdi, drdpsi = 1.0, es*s0/mu
    Lstar = psi0*s0/mu
    dLdY = psi0*s0/mu; dxdY = pib - f*rs*dLdY
    a11 = al*(kp*dxdY - s0)
    a12 = al*(kp*(-f*Lstar) - kr*drdi)
    dLdpsi = s0/mu; dxdpsi = -(f*rs)*dLdpsi - f*Lstar*drdpsi
    a13 = al*(kp*dxdpsi - kr*drdpsi)
    a21 = th*phiY; a22=-th; a23=0.0    # phi_l=0
    return np.array([[a11,a12,a13],[a21,a22,a23],[0,0,-eta]])
J0 = J_LF0()
c0_0 = -np.linalg.det(J0)
c2 = -np.trace(J0)
# c1(0): sum of principal 2x2 minors
c1_0 = sum(np.linalg.det(J0[np.ix_(q,q)]) for q in [(0,1),(0,2),(1,2)])
print(f"c0(0) = {c0_0:.6f}")
print(f"c1(0) = {c1_0:.6f}")
print(f"c2    = {c2:.6f}")
# sanity: eigenvalues should be the calm baseline, phi_l-invariant
print("eigs at Lambda=0:", np.round(np.linalg.eigvals(J0),4))