import numpy as np
from numpy.linalg import eig, solve, norm

B = np.load('B_arrays.npy'); C = np.load('C_arrays.npy')
al,pib,s0,rs,ell,gam,th,phiY = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5
kp,kr,f,es = 0.15,1.0,1.0,0.05

def J_of(phil):
    a11 = al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
    a12 = -al*(kp*(rs+f*ell*es)+kr*es)
    a13 = -al*(f*ell*kp+kr)
    return np.array([[a11,a12,a13],[gam*ell,-gam,0.0],
                     [th*(phiY-phil*ell),th*phil,-th]])

# refine the Hopf to machine precision
lo,hi = 0.3, 0.45
fn = lambda p: eig(J_of(p))[0].real.max()
for _ in range(80):
    mid = 0.5*(lo+hi)
    if fn(mid) < 0: lo = mid
    else: hi = mid
philH = 0.5*(lo+hi)
J = J_of(philH)
lam, V = eig(J)
k = np.argmax(lam.imag); omega = lam[k].imag
q = V[:,k]; q = q/q[0]*abs(q[0]); q = q/abs(q[0])
lamT, W = eig(J.T)
kT = np.argmin(abs(lamT-(-1j*omega))); p = W[:,kT]
p = p/np.conj(np.vdot(p,q))
print(f"refined Hopf phi_l = {philH:.12f}")
print(f"max Re(eig) = {fn(philH):.2e}   omega = {omega:.8f}")
print(f"<p,q> = {np.vdot(p,q):.2e}")

def Bv(u,v):  # B(u,v): vector with components sum_ab B[k,a,b] u_a v_b
    return np.einsum('kab,a,b->k', B, u, v)
def Cv(u,v,w):
    return np.einsum('kabc,a,b,c->k', C, u, v, w)

qb = np.conj(q)
# route 1: direct cubic
T1 = np.vdot(p, Cv(q,q,qb))
# route 2: DC detour  (solve J s = B(q,qb); term uses -J^{-1}B = -s)
s_dc = solve(J, Bv(q,qb))
T2 = -2*np.vdot(p, Bv(q, s_dc))
# route 3: second-harmonic detour
h2 = solve(2j*omega*np.eye(3)-J, Bv(q,q))
T3 = np.vdot(p, Bv(qb, h2))
l1 = (T1 + T2 + T3).real/(2*omega)

print("\nthe three routes (real parts, before 1/2w):")
print(f"  direct cubic   <p,C(q,q,qb)>          = {T1.real:+.6f}  (Im {T1.imag:+.4f})")
print(f"  DC detour      -2<p,B(q,J^-1 B(q,qb))> = {T2.real:+.6f}  (Im {T2.imag:+.4f})")
print(f"  2w detour      <p,B(qb,(2iwI-J)^-1 B(q,q))> = {T3.real:+.6f}  (Im {T3.imag:+.4f})")
print(f"\nell_1 = {l1:+.6f}")
print("VERDICT:", "SUBCRITICAL (hard onset)" if l1>0 else "SUPERCRITICAL (soft onset)")