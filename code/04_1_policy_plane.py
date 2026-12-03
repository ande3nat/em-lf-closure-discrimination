import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import eigvals

# --- closed-form EM Hopf line (verified in Step 3) ---
def em_hopf_line(phiY):
    return 0.3631 + 0.2934*(phiY - 0.5)

# --- safety check: line vs true spectrum at 2 points ---
al,pib,s0,rs,ell,gam,th,kp,kr,es,f = 1.0,0.30,0.20,0.03,1.7,0.3,0.25,0.15,1.0,0.05,1.0
def J(phil,phiY):
    a11=al*(kp*(pib+f*es*ell**2)+kr*es*ell-s0)
    a12=-al*(kp*(rs+f*ell*es)+kr*es); a13=-al*(f*ell*kp+kr)
    return np.array([[a11,a12,a13],[gam*ell,-gam,0.0],[th*(phiY-phil*ell),th*phil,-th]])
for pY in [0.3,0.7]:
    ph=em_hopf_line(pY); mr=eigvals(J(ph,pY)).real.max()
    print(f"check phiY={pY}: line phi_l={ph:.4f}, maxRe there={mr:+.2e} (want ~0)")

# --- build the figure ---
phiY = np.linspace(0.2, 0.8, 200)
phil_line = em_hopf_line(phiY)

fig, ax = plt.subplots(figsize=(8,6))

# EM-unstable region: right of the line (shade to the plot's right edge)
ax.fill_betweenx(phiY, phil_line, 1.2, color='#d62728', alpha=0.18, label='EM unstable')
# EM Hopf boundary
ax.plot(phil_line, phiY, color='#d62728', lw=2.5, label='EM Hopf boundary')
# empirical phi_l band
ax.axvspan(0.1, 0.5, color='gold', alpha=0.15, label=r'empirical band $\phi_\ell\in[0.1,0.5]$')
ax.axvline(0.1, color='goldenrod', lw=1, ls=':'); ax.axvline(0.5, color='goldenrod', lw=1, ls=':')
# baseline point
ax.plot(0.363, 0.5, 'ko', ms=8, mfc='white', mew=2, zorder=6, label='baseline (0.363, 0.5)')

# annotation: LF stable everywhere (inside the band, clear of its edges)
ax.text(0.13, 0.72, 'LF stable everywhere\n(dead knob: spectrum\n'+r'$\phi_\ell$-invariant)',
        fontsize=10, style='italic', color='#1f77b4',
        bbox=dict(boxstyle='round', fc='white', ec='#1f77b4', alpha=0.9))
ax.text(0.85, 0.32, 'EM\nunstable', fontsize=11, color='#d62728', weight='bold', ha='center')
ax.text(0.20, 0.30, 'EM stable', fontsize=11, color='gray', ha='center')

ax.set_xlim(0, 1.2); ax.set_ylim(0.2, 0.8)
ax.set_xlabel(r'$\phi_\ell$  (leverage-leaning gain)', fontsize=12)
ax.set_ylabel(r'$\phi_Y$  (output-gap gain)', fontsize=12)
ax.set_title(r'Policy plane at $\Lambda=0$: the pure discrimination wedge', fontsize=13)
ax.legend(loc='upper right', fontsize=9, framealpha=0.95)
plt.tight_layout()
plt.savefig('policy_plane_lambda0.png', dpi=140, bbox_inches='tight')
print("saved policy_plane_lambda0.png")