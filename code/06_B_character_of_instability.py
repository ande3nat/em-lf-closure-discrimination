import numpy as np
from numpy.linalg import eigvals
al,pib,s0,rs,ell,gam,th,phiY=1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5
kp,kr,es,f=0.15,1.0,0.05,1.0
def J(phil,cut21=False):
    a11=al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
    a12=-al*(kp*(rs+f*ell*es)+kr*es)
    a13=-al*(f*ell*kp+kr)
    a21=0.0 if cut21 else gam*ell
    return np.array([[a11,a12,a13],[a21,-gam,0.0],
                     [th*(phiY-phil*ell),th*phil,-th]])

print("Claim B: sever a_21 (output->credit arm), check CHARACTER of instability")
print(f"{'phi_l':>6} | {'maxRe':>8} {'Im':>8} {'character':>10}")
for p in [0.363,1.0,3.0,6.0,10.0]:
    ev=eigvals(J(p,cut21=True)); lead=ev[np.argmax(ev.real)]
    char = 'OSC' if abs(lead.imag)>1e-6 else 'real'
    print(f"{p:>6} | {lead.real:>+8.4f} {lead.imag:>+8.4f} {char:>10}")
print("  (with a_21 cut: instability -- if any -- should be REAL/monotone, not OSC)")
print("\n  contrast, intact a_21 at Hopf:")
ev=eigvals(J(0.363)); lead=ev[np.argmax(ev.real)]
print(f"    phi_l=0.363: maxRe={lead.real:+.4f}, Im={lead.imag:+.4f} (OSC = the cycle)")