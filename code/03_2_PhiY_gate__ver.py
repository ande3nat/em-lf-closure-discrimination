import numpy as np
from numpy.linalg import eigvals
al,pib,s0,rs,ell,gam,th = 1.0,0.30,0.20,0.03,1.7,0.3,0.25
kp,kr,es,f = 0.15,1.0,0.05,1.0
def J(phil,phiY):
    a11=al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
    a12=-al*(kp*(rs+f*ell*es)+kr*es); a13=-al*(f*ell*kp+kr)
    return np.array([[a11,a12,a13],[gam*ell,-gam,0.0],
                     [th*(phiY-phil*ell),th*phil,-th]])
def hopf(phiY):
    f_=lambda p: eigvals(J(p,phiY)).real.max()
    lo,hi=0,3
    for _ in range(60):
        m=(lo+hi)/2
        if f_(m)<0: lo=m
        else: hi=m
    return 0.5*(lo+hi)
print(f"{'phi_Y':>6} {'numeric Hopf':>13} {'analytic line':>14} {'genuine?':>9} {'in band?':>9}")
for pY in [0.2,0.35,0.5,0.65,0.8]:
    h=hopf(pY)
    line=0.3631+0.2934*(pY-0.5)
    ev=eigvals(J(h,pY)); lead=ev[np.argmax(ev.real)]
    gen=abs(lead.imag)>1e-4
    print(f"{pY:>6} {h:>13.4f} {line:>14.4f} {str(gen):>9} {str(h<=0.5):>9}")