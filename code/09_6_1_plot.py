import numpy as np
from numpy.linalg import eig
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

al,pib,s0,rs,ell,gam,th,phiY = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5
kp,kr,f,es = 0.15,1.0,1.0,0.05
kmin,kmax,m = 0.12,0.25,4.6154
sig0,ist,G = 0.01,0.02,0.015
xstar = pib - rs*ell
philH = 0.363170374827
w = 0.5
w_far = 0.05    # strong saturation for the far-field branch only

l1_base = 0.661474

# --- local-honesty gate ---
J = np.array([[al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0),
               -al*(kp*(rs+f*ell*es)+kr*es), -al*(f*ell*kp+kr)],
              [gam*ell,-gam,0.0],
              [th*(phiY-philH*ell),th*philH,-th]])
lam,V = eig(J); k_=np.argmax(lam.imag); omega=lam[k_].imag
q=V[:,k_]; q=q/q[0]*abs(q[0]); q=q/abs(q[0])
lamT,W=eig(J.T); kT=np.argmin(abs(lamT-(-1j*omega)))
p=W[:,kT]; p=p/np.conj(np.vdot(p,q))
rgrad = np.array([-es*ell, es, 1.0])
rq = rgrad@q
dC = -2*kr/w**2
dl1 = ( np.vdot(p, rgrad) * dC * (rq*rq*np.conj(rq)) ).real / (2*omega)
l1_eff = l1_base + dl1
print(f"w={w}: delta_l1 = {dl1:+.4f}, effective l1 = {l1_eff:+.4f}")
assert l1_eff > 0.15, "saturation too tight - increase w"

# --- two right-hand sides: saturated (far field) and base (local truth) ---
def rhs_sat(t,u,phil):
    Y,L,i = u
    lev=L/Y; r=i+sig0+es*(lev-ell); x=pib*Y-r*L
    s_ = (r-rs)/w_far
    kap = kmin+(kmax-kmin)/(1+np.exp(-m*np.clip(x-xstar,-60,60))) - kr*w_far*s_/(1+s_**4)**0.25
    return [al*(kap-s0*Y+G), gam*(ell*Y-L), th*(ist+phiY*(Y-1)+phil*(lev-ell)-i)]
def rhs_base(t,u,phil):
    Y,L,i = u
    lev=L/Y; r=i+sig0+es*(lev-ell); x=pib*Y-r*L
    kap = kmin+(kmax-kmin)/(1+np.exp(-m*np.clip(x-xstar,-60,60))) - kr*(r-rs)
    return [al*(kap-s0*Y+G), gam*(ell*Y-L), th*(ist+phiY*(Y-1)+phil*(lev-ell)-i)]

def esc(t,u,phil): return abs(u[0]-1.0)-1.5
esc.terminal=True
eq = np.array([1.0,1.7,0.02])

def tail_amp(rhs,phil,u0,T,frac=0.8):
    s=solve_ivp(rhs,[0,T],u0,args=(phil,),rtol=1e-8,atol=1e-10,
                t_eval=np.linspace(frac*T,T,2500),events=esc)
    if s.t_events[0].size or not s.success:
        return np.inf, None
    y = np.asarray(s.y)
    if y.ndim < 2 or y.shape[1] == 0:
        return np.inf, None
    return 0.5*(y[0].max()-y[0].min()), y[:,-1]

# --- crisis branch (saturated model), continuation down ---
print("\ncrisis branch (saturated model, continuation down):")
crisis_phi=[]; crisis_amp=[]; fold_dp=None
A,state = tail_amp(rhs_sat, philH+0.012, eq+np.array([0.15,0,0]), 5000)
if state is None:
    print("  seed escaped even in saturated model at w=0.5 -> far field unconfined at this w")
else:
    for dp in np.arange(0.012,-0.0301,-0.002):
        A,state2 = tail_amp(rhs_sat, philH+dp, state, 5000)
        if state2 is not None and 0.05 < A < np.inf:
            crisis_phi.append(dp); crisis_amp.append(A); state=state2
            print(f"  H{dp:+.4f}: amp={A:.4f} ALIVE")
        else:
            lo,hi = dp, dp+0.002
            for _ in range(5):
                mid=0.5*(lo+hi)
                Am,st = tail_amp(rhs_sat, philH+mid, state, 5000)
                if st is not None and 0.05 < Am < np.inf: hi=mid
                else: lo=mid
            fold_dp = 0.5*(lo+hi)
            print(f"  H{dp:+.4f}: DIED -> fold at H{fold_dp:+.5f}, hysteresis width {abs(fold_dp):.5f}")
            break
    else:
        print("  branch alive through sweep floor H-0.030")

# --- basin edge (BASE model), bisection in mode coordinate ---
print("\nbasin edge (base model, bisection):")
d_re = np.real(q); proj = abs(np.vdot(p,d_re))
edge_phi=[]; edge_amp=[]
for dphi in [0.001,0.002,0.004,0.006]:
    lo_r, hi_r = 0.005, 0.20
    for _ in range(7):
        mid=0.5*(lo_r+hi_r)
        du = mid/proj*d_re
        A,_ = tail_amp(rhs_base, philH-dphi, eq+du, 15000, frac=0.9)
        if A>0.05 or A==np.inf: hi_r=mid
        else: lo_r=mid
    rho_e=0.5*(lo_r+hi_r)
    edge_phi.append(-dphi); edge_amp.append(2*rho_e)
    print(f"  H-{dphi:.3f}: edge rho0 = {rho_e:.4f}  (Y-amp ~ {2*rho_e:.4f})")

# --- assemble ---
fig,ax=plt.subplots(figsize=(9,6))
xs=np.linspace(-0.032,0.014,10)
ax.plot(xs[xs<=0],0*xs[xs<=0],'b-',lw=2.5,label='equilibrium (stable)')
ax.plot(xs[xs>=0],0*xs[xs>=0],'b--',lw=2,label='equilibrium (unstable)')
if crisis_phi:
    ax.plot(crisis_phi,crisis_amp,'g-o',lw=2.5,ms=5,label=f'crisis cycle (saturated, w={w_far})')
ax.plot(edge_phi,edge_amp,'r--s',lw=2,ms=6,label='basin edge / unstable cycle (base model)')
ax.axvline(0,color='gray',ls=':',alpha=0.7)
if fold_dp is not None:
    ax.axvline(fold_dp,color='green',ls=':',alpha=0.7)
    ax.annotate('fold',xy=(fold_dp,0.02),xytext=(fold_dp-0.006,0.08),fontsize=10,
                color='green',arrowprops=dict(arrowstyle='->',color='green'))
ax.annotate('HARD JUMP',xy=(0.0005,0.10),xytext=(0.003,0.05),fontsize=11,weight='bold',
            arrowprops=dict(arrowstyle='->',lw=2))
ax.set_xlabel(r'$\phi_\ell-\phi_\ell^{H}$',fontsize=12)
ax.set_ylabel('output amplitude',fontsize=12)
tt = f'Measured bifurcation diagram (EM closure)\nsubcritical Hopf'
if fold_dp is not None: tt += f': hysteresis width {abs(fold_dp):.4f} (bounded variant)'
ax.set_title(tt,fontsize=12)
ax.legend(loc='upper left',fontsize=9)
plt.tight_layout(); plt.savefig('bifurcation_measured.png',dpi=150)
plt.show()
print("\nsaved bifurcation_measured.png")