
import numpy as np
from numpy.linalg import eigvals

P = dict(alpha=1.0, pi_b=0.30, s0=0.20, zeta=0.0, ell=1.7,
         kmin=0.12, kmax=0.25, kp_star=0.15, kr=1.0, eta_s=0.05, f=1.0,
         gam=0.3, th=0.25, eta=0.5, phiY=0.5,
         Ystar=1.0, istar=0.02, sig0=0.01, psi0=0.5, b=0.0)
P['rstar'] = P['istar'] + P['sig0']                      # 0.03
P['m']     = 4*P['kp_star']/(P['kmax']-P['kmin'])        # 4.6154
P['xc']    = P['pi_b']*P['Ystar'] - P['rstar']*P['ell']*P['Ystar']   # 0.249
P['mu']    = P['psi0']*P['s0']/P['ell']                  # 0.058824
P['G']     = P['s0']*P['Ystar'] - 0.5*(P['kmin']+P['kmax'])          # 0.015

def kb(x):   # base logistic investment
    z = 1/(1+np.exp(-P['m']*(x-P['xc'])))
    return P['kmin'] + (P['kmax']-P['kmin'])*z
def kbp(x):  # its slope
    z = 1/(1+np.exp(-P['m']*(x-P['xc'])))
    return P['m']*(P['kmax']-P['kmin'])*z*(1-z)

def rhs_EM(u, phil):
    Y, L, i = u
    ell = L/Y
    r  = i + P['sig0'] + P['eta_s']*(ell - P['ell'])
    x  = P['pi_b']*Y - (P['f']*r + (1-P['f'])*P['rstar'])*L
    s  = P['s0'] + P['zeta']*(r - P['rstar'])
    kap = kb(x) - P['kr']*(r - P['rstar'])
    itgt = P['istar'] + P['phiY']*(Y-P['Ystar'])/P['Ystar'] + phil*(ell - P['ell'])
    return np.array([P['alpha']*(kap - s*Y + P['G']),
                     P['gam']*(P['ell']*Y - L),
                     P['th']*(itgt - i)])

def rhs_LF(u, phil):
    Y, i, psi = u
    s   = P['s0']                                # zeta=0 keeps this explicit
    ell = psi*s/P['mu']
    r   = i + P['sig0'] + P['eta_s']*(ell - P['ell'])
    L   = psi*s*Y/P['mu']
    x   = P['pi_b']*Y - (P['f']*r + (1-P['f'])*P['rstar'])*L
    kap = kb(x) - P['kr']*(r - P['rstar'])
    psit = P['psi0'] + P['b']*(r - P['rstar'])
    itgt = P['istar'] + P['phiY']*(Y-P['Ystar'])/P['Ystar'] + phil*(ell - P['ell'])
    return np.array([P['alpha']*(kap - s*Y + P['G']),
                     P['th']*(itgt - i),
                     P['eta']*(psit - psi)])

eq_EM = np.array([1.0, 1.7, 0.02])
eq_LF = np.array([1.0, 0.02, 0.5])

print("operating quantities:")
print(f"  r* = {P['rstar']}, x* = {P['xc']:.4f}, kappa'(x*) = {kbp(P['xc']):.4f} (want 0.15)")
print(f"  kappa_base(x*) = {kb(P['xc']):.4f} (want 0.185),  G = {P['G']:.4f},  mu = {P['mu']:.6f}")
print("\nequilibrium residuals (should be ~0):")
print("  EM:", np.round(rhs_EM(eq_EM, 0.0), 12))
print("  LF:", np.round(rhs_LF(eq_LF, 0.0), 12))

def jac(f, u, phil, h=1e-7):
    n=len(u); J=np.zeros((n,n))
    for k in range(n):
        e=np.zeros(n); e[k]=h
        J[:,k]=(f(u+e,phil)-f(u-e,phil))/(2*h)
    return J

print("\ncalm-baseline check (phi_l = 0):")
for lab, f, eq in [("EM", rhs_EM, eq_EM), ("LF", rhs_LF, eq_LF)]:
    ev = eigvals(jac(f, eq, 0.0))
    print(f"  {lab}: maxRe = {ev.real.max():+.4f}   eigs = {np.round(ev,4)}")