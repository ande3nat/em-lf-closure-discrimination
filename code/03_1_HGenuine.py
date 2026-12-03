
import numpy as np
from numpy.linalg import eigvals

al,pib,s0,rs,ell,gam,th,phiY = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5
kp,kr,es,f = 0.15,1.0,0.05,1.0
def J(phil):
    a11=al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
    a12=-al*(kp*(rs+f*ell*es)+kr*es)
    a13=-al*(f*ell*kp+kr)
    return np.array([[a11,a12,a13],
                     [gam*ell,-gam,0.0],
                     [th*(phiY-phil*ell),th*phil,-th]])

phistar = 0.3631                       # closed-form prediction from Step 2
ev = eigvals(J(phistar))
order = np.argsort(ev.real)            # most-negative first
ev = ev[order]
print("eigenvalues at closed-form phi_l* = 0.3631:")
for e in ev: print(f"   {e.real:+.5f}  {e.imag:+.5f} i")

lead = ev[np.argmax(ev.real)]
print(f"\nleading pair real part: {lead.real:+.2e}   (want ~0)")
print(f"leading pair frequency omega: {abs(lead.imag):.5f}")
print(f"third eigenvalue: {ev[0].real:+.5f}   (Part-2 prediction: -0.5983)")

# by-hand cross-checks
c2 = -np.trace(J(phistar))
c0 = -np.linalg.det(J(phistar))
print(f"\ncross-checks:  c2={c2:.4f}   c0={c0:.5f}")
print(f"  predicted omega = sqrt(c0/c2) = {np.sqrt(c0/c2):.5f}   (matches leading |Im|?)")
print(f"  sum of all Re(lambda) = {ev.real.sum():+.5f}   (must equal -c2 = {-c2:.4f})")

# genuine Hopf?
print(f"\nGENUINE HOPF? complex pair on axis:",
      abs(lead.real)<1e-3 and abs(lead.imag)>1e-3)