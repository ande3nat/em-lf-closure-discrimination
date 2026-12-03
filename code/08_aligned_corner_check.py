import numpy as np
from numpy.linalg import eigvals
rng=np.random.default_rng(0)
al,rs,eta,psi0=1.0,0.03,0.5,0.5

def setup(kp,kr,es,f,s0,ell,gam,th,pib,phiY):
    mu=psi0*s0/ell
    return dict(kp=kp,kr=kr,es=es,f=f,s0=s0,ell=ell,gam=gam,th=th,pib=pib,phiY=phiY,mu=mu)

def J_EM(phil,P):
    a11=al*(P['kp']*(P['pib']+P['f']*P['es']*P['ell']**2)+P['kr']*P['es']*P['ell']-P['s0'])
    a12=-al*(P['kp']*(rs+P['f']*P['ell']*P['es'])+P['kr']*P['es']); a13=-al*(P['f']*P['ell']*P['kp']+P['kr'])
    return np.array([[a11,a12,a13],[P['gam']*P['ell'],-P['gam'],0.0],
                     [P['th']*(P['phiY']-phil*P['ell']),P['th']*phil,-P['th']]])
def J_LF(phil,b,P):
    mu=P['mu']; drdi,drdpsi=1.0,P['es']*P['s0']/mu; Lstar=psi0*P['s0']/mu
    dLdY=psi0*P['s0']/mu; dxdY=P['pib']-P['f']*rs*dLdY
    a11=al*(P['kp']*dxdY-P['s0']); a12=al*(P['kp']*(-P['f']*Lstar)-P['kr']*drdi)
    dLdpsi=P['s0']/mu; dxdpsi=-(P['f']*rs)*dLdpsi-P['f']*Lstar*drdpsi
    a13=al*(P['kp']*dxdpsi-P['kr']*drdpsi)
    a21=P['th']*P['phiY'];a22=-P['th'];a23=P['th']*phil*(P['s0']/mu)
    a32=eta*b*drdi;a33=-eta+eta*b*drdpsi
    return np.array([[a11,a12,a13],[a21,a22,a23],[0,a32,a33]])

def em_unstable(phil,P): return eigvals(J_EM(phil,P)).real.max()>1e-9
def lf_unstable(phil,b,P): return eigvals(J_LF(phil,b,P)).real.max()>1e-9

# discrimination margin at anchored b: fraction of the band [0.1,0.5] that is EM-unstable-but-LF-stable
def disc_margin(P,b=0.875):
    grid=np.linspace(0.1,0.5,40)
    pure=sum(1 for p in grid if em_unstable(p,P) and not lf_unstable(p,b,P))
    return pure/len(grid)

# search the defensible box for the MINIMUM discrimination margin (worst aligned corner)
print("searching defensible box for the worst-case aligned corner (min discrimination margin)...")
worst=1.0; worstP=None; anyLFonly=False
N=8000
for _ in range(N):
    P=setup(kp=rng.uniform(0.10,0.20),kr=rng.uniform(0.8,1.2),es=rng.uniform(0,0.10),
            f=rng.uniform(0.5,1.0),s0=0.20*rng.uniform(0.9,1.1),ell=1.7*rng.uniform(0.9,1.1),
            gam=0.3*rng.uniform(0.9,1.1),th=0.25*rng.uniform(0.9,1.1),pib=0.30*rng.uniform(0.9,1.1),
            phiY=rng.uniform(0.2,0.8))
    m=disc_margin(P)
    # also check: is there any in-band point where LF unstable but EM stable? (asymmetry violation)
    for p in np.linspace(0.1,0.5,40):
        if lf_unstable(p,0.875,P) and not em_unstable(p,P): anyLFonly=True; break
    if m<worst: worst=m; worstP=P
print(f"minimum discrimination margin over {N} draws: {worst:.3f}")
print(f"  (fraction of band that is pure-discrimination at the WORST defensible corner)")
print(f"  any in-band LF-only-unstable point found (asymmetry violation)? {anyLFonly}")
if worstP:
    print("  worst corner:", {k:round(v,3) for k,v in worstP.items() if k!='mu'})
    print(f"  at worst corner: EM Hopf and b* both stressed?")
    # report EM hopf and whether LF eroded at anchored b
    fn=lambda p: eigvals(J_EM(p,worstP)).real.max()
    lo,hi=0,3
    for _ in range(50):
        mm=(lo+hi)/2
        if fn(mm)<0: lo=mm
        else: hi=mm
    print(f"    EM Hopf = {0.5*(lo+hi):.3f}, LF unstable at b=0.875 anywhere in band? {any(lf_unstable(p,0.875,worstP) for p in np.linspace(0.1,0.5,40))}")