import numpy as np
from numpy.linalg import eig, norm

# Jacobian at the Hopf (baseline parameters, phi_l = 0.363146...)
al,pib,s0,rs,ell,gam,th,phiY = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5
kp,kr,f,es = 0.15,1.0,1.0,0.05
phil = 0.36314601

a11 = al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
a12 = -al*(kp*(rs+f*ell*es)+kr*es)
a13 = -al*(f*ell*kp+kr)
J = np.array([[a11,a12,a13],
              [gam*ell,-gam,0.0],
              [th*(phiY-phil*ell),th*phil,-th]])

lam, V = eig(J)
print("eigenvalues:", np.round(lam,6))

# pick the +i*omega eigenvalue (positive imaginary part, ~zero real part)
k = np.argmax(lam.imag)
omega = lam[k].imag
q = V[:,k].copy()
q = q/ q[0] * abs(q[0])          # rotate phase: q_Y real
q = q / abs(q[0])                # scale: q_Y = 1 exactly
print(f"\nomega = {omega:.6f}   period = {2*np.pi/omega:.3f}")
print(f"check omega^2 = c1?  omega^2 = {omega**2:.6f}")

# left eigenvector: eigenvector of J^T with eigenvalue -i*omega
lamT, W = eig(J.T)
kT = np.argmin(abs(lamT - (-1j*omega)))
p = W[:,kT]
p = p / np.conj(np.vdot(p,q))             # normalize <p,q> = sum conj(p)*q = 1
print("check <p,q> =", np.round(np.vdot(p,q),12))

# biorthogonality: p vs the fast mode's right eigenvector
k3 = np.argmin(abs(lam.imag))    # the real eigenvalue
q3 = V[:,k3]
print("check <p,q3> =", np.round(abs(np.vdot(p,q3)),12), " (should be ~0)")

# residual checks
print("||Jq - i w q|| =", norm(J@q - 1j*omega*q))
print("||J^T p + i w p|| =", norm(J.T@p + 1j*omega*p))

# the choreography: modulus and angle of each component
names = ['Y','L','i']
print("\nq components (swing size, angle, time lag behind Y):")
for nm, comp in zip(names, q):
    ang = np.angle(comp)
    print(f"  q_{nm}: |q|={abs(comp):.4f}  angle={ang:+.4f} rad  lag={-ang/omega:+.3f} time units")
print("\nhand-derived check: |q_L/q_Y| = 1.173?, lag angle = -0.809?")
print(f"  numerical: {abs(q[1]):.4f}, {np.angle(q[1]):+.4f}")
print("\np components (the measuring tool):")
for nm, comp in zip(names, p):
    print(f"  p_{nm}: {comp:+.4f}")