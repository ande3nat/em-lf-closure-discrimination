import numpy as np
from numpy.linalg import eigvals
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
rng = np.random.default_rng(0)

al,pib,s0,rs,ell,gam,th,eta,psi0 = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.5,0.5
kp,kr,es,f = 0.15,1.0,0.05,1.0
mu = psi0*s0/ell; b_anchor = 0.875

def em_hopf(phiY): return 0.3631 + 0.2934*(phiY-0.5)
def em_unstable(phil,phiY): return phil > em_hopf(phiY)
def lf_maxre(phil,phiY,b):
    b11=al*(kp*(pib-rs*ell)-s0); b12=-al*(f*ell*kp+kr)
    b13=-al*(s0/mu)*(kp*(rs+f*ell*es)+kr*es)
    b21=th*phiY; b23=th*phil*s0/mu; b32=eta*b; b33=-eta+eta*b*es*s0/mu
    return eigvals(np.array([[b11,b12,b13],[b21,-th,b23],[0,b32,b33]])).real.max()
def lf_unstable(phil,phiY,b): return lf_maxre(phil,phiY,b) > 1e-9
def lf_hopf(phiY,b):
    lo,hi=0.0,3.0
    if lf_maxre(hi,phiY,b)<0: return np.inf
    if lf_maxre(lo,phiY,b)>0: return 0.0
    for _ in range(50):
        m=(lo+hi)/2
        if lf_maxre(m,phiY,b)<0: lo=m
        else: hi=m
    return 0.5*(lo+hi)
def classify(phil,phiY,b):
    em=em_unstable(phil,phiY); lf=lf_unstable(phil,phiY,b)
    return 'both' if em and lf else 'EMonly' if em else 'LFonly' if lf else 'neither'

# ---------- 1) LF-ONLY GUARANTEE + regime scan (exploration box) ----------
print("="*60)
print("EXPLORATION: phi_l[0,2], phi_Y[0.2,0.8], b[0,2.6]")
first_LFonly=None; first_collapse=None
for b in np.linspace(0,2.6,53):
    for phiY in np.linspace(0.2,0.8,25):
        emh=em_hopf(phiY)
        for p in np.linspace(0,2.0,300):
            if lf_unstable(p,phiY,b) and not em_unstable(p,phiY) and first_LFonly is None:
                first_LFonly=(round(p,3),round(phiY,3),round(b,3))
        if first_collapse is None and any(lf_unstable(p,phiY,b) for p in np.linspace(0,emh,120)):
            first_collapse=(round(phiY,3),round(b,3),round(emh,3))
print("first LF-only point (phi_l,phi_Y,b):", first_LFonly or "NONE — asymmetry guarantee HOLDS")
print("first wedge-collapse (phi_Y,b,EMhopf):", first_collapse or "NONE in box")

# ---------- 2) RAW shares (plausible box, uniform b) ----------
N=60000
print("\n"+"="*60); print("PLAUSIBLE box: phi_l[0.1,0.5], phi_Y[0.2,0.8], b[0,2.6]")
cnt={'both':0,'EMonly':0,'LFonly':0,'neither':0}
for _ in range(N):
    cnt[classify(rng.uniform(0.1,0.5),rng.uniform(0.2,0.8),rng.uniform(0,2.6))]+=1
print("RAW (uniform b):")
for k in ['neither','EMonly','both','LFonly']: print(f"   {k:8s}: {cnt[k]/N:6.1%}")

# ---------- 3) DATA-WEIGHTED (b~TruncNormal(0.875,0.15)) ----------
def draw_b():
    while True:
        x=rng.normal(0.875,0.15)
        if x>=0: return x
cnt2={'both':0,'EMonly':0,'LFonly':0,'neither':0}
for _ in range(N):
    cnt2[classify(rng.uniform(0.1,0.5),rng.uniform(0.2,0.8),draw_b())]+=1
print("DATA-WEIGHTED (b~N(0.875,0.15)):")
for k in ['neither','EMonly','both','LFonly']: print(f"   {k:8s}: {cnt2[k]/N:6.1%}")

# ---------- 4) directional ratio at anchored b ----------
emc=lfc=0
for _ in range(N):
    phil=rng.uniform(0.1,0.5); phiY=rng.uniform(0.2,0.8)
    if em_unstable(phil,phiY): emc+=1
    if lf_unstable(phil,phiY,b_anchor): lfc+=1
print(f"\nAt anchored b=0.875: EM-unstable {emc/N:.1%}, LF-unstable {lfc/N:.1%}, "
      + (f"ratio {emc/max(lfc,1):.1f}x" if lfc>0 else "LF NEVER unstable -> total discrimination"))

# ================= FIGURES (no plt.close, so they stay up) =================
phiY=np.linspace(0.2,0.8,200)

# FIG 1: anchored snapshot
fig1,ax=plt.subplots(figsize=(8,6))
emL=em_hopf(phiY); lfL=np.array([lf_hopf(p,b_anchor) for p in phiY])
ax.plot(emL,phiY,'r-',lw=2.5,label='EM Hopf'); ax.plot(np.clip(lfL,0,1.2),phiY,'b--',lw=2.5,label=f'LF Hopf (b={b_anchor})')
ax.fill_betweenx(phiY,emL,np.clip(np.maximum(lfL,emL),0,1.2),color='#d62728',alpha=0.15,label='pure discrimination')
ax.axvspan(0.1,0.5,color='gold',alpha=0.15,label='empirical band'); ax.plot(0.363,0.5,'ko',ms=8,mfc='white',mew=2)
ax.set_xlim(0,1.2);ax.set_ylim(0.2,0.8);ax.set_xlabel(r'$\phi_\ell$');ax.set_ylabel(r'$\phi_Y$')
ax.set_title('2a: anchored snapshot (b=0.875)');ax.legend(loc='lower right',fontsize=8);fig1.tight_layout()
fig1.savefig('plane_2a_anchored.png',dpi=140,bbox_inches='tight')
print(f"\nLF Hopf span at anchored b: [{lfL.min():.2f},{lfL.max():.2f}] (band edge 0.5)")

# FIG 2: 3D surfaces
fig2=plt.figure(figsize=(10,7)); ax=fig2.add_subplot(111,projection='3d')
PHIY=np.linspace(0.2,0.8,30); B=np.linspace(0,2.6,40); PY,BB=np.meshgrid(PHIY,B)
EM=em_hopf(PY); LF=np.clip(np.array([[lf_hopf(py,b) for py in PHIY] for b in B]),0,1.2)
ax.plot_surface(EM,PY,BB,alpha=0.5,color='red'); ax.plot_surface(LF,PY,BB,alpha=0.5,color='blue')
ax.set_xlabel(r'$\phi_\ell$');ax.set_ylabel(r'$\phi_Y$');ax.set_zlabel('b');ax.set_xlim(0,1.2)
ax.set_title('3D: EM (red) & LF (blue) Hopf surfaces');ax.view_init(elev=18,azim=-60);fig2.tight_layout()
fig2.savefig('plane_3d_surfaces.png',dpi=140,bbox_inches='tight')

# FIG 3: flipbook
fig3,axs=plt.subplots(2,3,figsize=(14,8))
for axk,bs in zip(axs.ravel(),[0.0,0.875,1.3,1.8,2.2,2.6]):
    emL=em_hopf(phiY); lfL=np.clip(np.array([lf_hopf(p,bs) for p in phiY]),0,1.2)
    axk.plot(emL,phiY,'r-',lw=2);axk.plot(lfL,phiY,'b--',lw=2)
    axk.fill_betweenx(phiY,emL,np.clip(np.maximum(lfL,emL),0,1.2),color='#d62728',alpha=0.15)
    axk.axvspan(0.1,0.5,color='gold',alpha=0.15);axk.set_xlim(0,1.2);axk.set_ylim(0.2,0.8)
    axk.set_title(f'b={bs}');axk.set_xlabel(r'$\phi_\ell$')
fig3.suptitle('b-flipbook: LF boundary marching in as b grows',fontsize=13);fig3.tight_layout()
fig3.savefig('plane_flipbook.png',dpi=130,bbox_inches='tight')

plt.show()   # <-- keeps all three windows open