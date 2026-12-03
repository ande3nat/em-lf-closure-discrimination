import numpy as np
from numpy.linalg import eigvals
al,pib,s0,rs,ell,gam,th,phiY=1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5
kp,kr,es,f=0.15,1.0,0.05,1.0
def J(phil,cut13=False):
    a11=al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
    a12=-al*(kp*(rs+f*ell*es)+kr*es)
    a13=0.0 if cut13 else -al*(f*ell*kp+kr)
    return np.array([[a11,a12,a13],[gam*ell,-gam,0.0],
                     [th*(phiY-phil*ell),th*phil,-th]])

print("Claim A falsification: cut the conduit a_13, sweep phi_l")
print("  intact  a_13: maxRe across phi_l =",
      {p: round(eigvals(J(p)).real.max(),4) for p in [0,0.363,1.0,3.0]})
print("  severed a_13: maxRe across phi_l =",
      {p: round(eigvals(J(p,cut13=True)).real.max(),4) for p in [0,0.363,1.0,3.0]})
print("  (severed should be flat & stable at every phi_l => policy inert => A confirmed)")