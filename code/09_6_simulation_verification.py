import numpy as np
from numpy.linalg import eig
from scipy.integrate import solve_ivp

al,pib,s0,rs,ell,gam,th,phiY = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5
kp,kr,f,es = 0.15,1.0,1.0,0.05
kmin,kmax,m = 0.12,0.25,4.6154
sig0,ist,G = 0.01,0.02,0.015
xstar = pib - rs*ell
philH = 0.363170374827

def J_of(phil):
    a11 = al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
    a12 = -al*(kp*(rs+f*ell*es)+kr*es); a13 = -al*(f*ell*kp+kr)
    return np.array([[a11,a12,a13],[gam*ell,-gam,0.0],
                     [th*(phiY-phil*ell),th*phil,-th]])
J = J_of(philH); lam,V = eig(J)
k_ = np.argmax(lam.imag); omega = lam[k_].imag
q = V[:,k_]; q = q/q[0]*abs(q[0]); q = q/abs(q[0])
lamT,W = eig(J.T); kT = np.argmin(abs(lamT-(-1j*omega)))
p = W[:,kT]; p = p/np.conj(np.vdot(p,q))
dJ = np.zeros((3,3)); dJ[2,0] = -th*ell; dJ[2,1] = th
slope = np.vdot(p, dJ@q).real
print(f"sigma slope d(Re)/d(phil) = {slope:+.4f}  (expect ~ +0.349)")

l1 = 0.661474
d_re = np.real(q)                      # kick direction in the oscillation plane
def rhs(t,u,phil):
    Y,L,i = u
    lev=L/Y; r=i+sig0+es*(lev-ell); x=pib*Y-r*L
    kap = kmin+(kmax-kmin)/(1+np.exp(-m*(x-xstar))) - kr*(r-rs)
    return [al*(kap-s0*Y+G), gam*(ell*Y-L), th*(ist+phiY*(Y-1)+phil*(lev-ell)-i)]
def esc(t,u,phil): return abs(u[0]-1.0)-0.6
esc.terminal = True
eq = np.array([1.0,1.7,0.02])

def fate(phil,du,T):
    s = solve_ivp(rhs,[0,T],eq+du,args=(phil,),rtol=1e-9,atol=1e-11,events=esc)
    if s.t_events[0].size: return f"ESCAPED t={s.t_events[0][0]:.0f}"
    tail = solve_ivp(rhs,[0,300],s.y[:,-1],args=(phil,),rtol=1e-9,atol=1e-11,
                     t_eval=np.linspace(0,300,900))
    A = 0.5*(tail.y[0].max()-tail.y[0].min())
    return f"no escape by T={T} (tail amp {A:.4f})"

print("\n(A2) H+0.002, kick 1e-4, T=40000  [prediction: ESCAPES t~15-20k]")
print("   ", fate(philH+0.002, np.array([1e-4,0,0]), 40000))

print("\n(B2) mode-coordinate basin ladders  [edge pred: rho~0.023 @H-0.001, 0.032 @H-0.002]")
for dphi in [0.001, 0.002]:
    sig = slope*dphi
    edge = np.sqrt(sig/l1)
    print(f"   at H-{dphi:.3f} (pred edge rho={edge:.4f}):")
    for fac in [0.5, 0.8, 1.0, 1.3, 1.8, 2.5]:
        rho0 = fac*edge
        du = rho0/abs(np.vdot(p,d_re)) * d_re
        print(f"      rho0={rho0:.4f} ({fac:.1f}x edge): {fate(philH-dphi, du, 40000)}")