import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

# measured data (phi_l - phi_l^H on x)
cris_dp  = np.array([ 0.012, 0.010, 0.008, 0.006, 0.004, 0.002, 0.000])
cris_amp = np.array([0.1453,0.1393,0.1325,0.1244,0.1142,0.0997,0.0668])
fold_dp, fold_amp = -0.00028, 0.062
un_dp   = np.array([-0.006,-0.004,-0.002,-0.001, 0.0])
un_amp  = np.array([0.1852,0.1517,0.1121,0.0786, 0.0])

o = np.argsort(un_dp)
mid_s = PchipInterpolator(un_dp[o], un_amp[o])
up_x  = np.concatenate([[fold_dp], cris_dp[::-1]])
up_y  = np.concatenate([[fold_amp], cris_amp[::-1]])
up_s  = PchipInterpolator(up_x, up_y)
xs_mid = np.linspace(un_dp.min(), 0.0, 300)
xs_up  = np.linspace(fold_dp, cris_dp.max(), 300)

fig, ax = plt.subplots(figsize=(10,6.5))
# equilibrium line
ax.plot([-0.010,0],[0,0],'b-',lw=2.8,label='stable equilibrium')
ax.plot([0,0.013],[0,0],'b--',lw=2.2,label='unstable equilibrium')
# unstable cycle: mirrored red dashed envelope
ax.plot(xs_mid, mid_s(xs_mid),'r--',lw=2.4,label='unstable cycle = basin boundary (measured)')
ax.plot(xs_mid,-mid_s(xs_mid),'r--',lw=2.4)
ax.plot(un_dp[:-1], un_amp[:-1],'rs',ms=6); ax.plot(un_dp[:-1],-un_amp[:-1],'rs',ms=6)
# crisis branch: mirrored green envelope
ax.plot(xs_up, up_s(xs_up),'g-',lw=2.8,label='crisis cycle (measured, quintic-saturated)')
ax.plot(xs_up,-up_s(xs_up),'g-',lw=2.8)
ax.plot(cris_dp, cris_amp,'go',ms=5); ax.plot(cris_dp,-cris_amp,'go',ms=5)
# the hard jump arrow at threshold
ax.annotate('',xy=(0.0006,0.064),xytext=(0.0006,0.004),
            arrowprops=dict(arrowstyle='-|>',lw=2.6,color='k',mutation_scale=20))
ax.text(0.0016,0.030,'HARD JUMP\nat threshold',fontsize=10,weight='bold')
# fold annotation
ax.annotate('fold\n(hysteresis)',xy=(fold_dp,fold_amp),xytext=(-0.0055,0.055),
            fontsize=10,color='green',arrowprops=dict(arrowstyle='->',color='green'))
ax.annotate('unstable cycle =\nbasin boundary\n(on stable side)',xy=(-0.003,0.132),
            xytext=(-0.0085,0.155),fontsize=9,color='red',
            arrowprops=dict(arrowstyle='->',color='red'))
ax.axvline(0,color='gray',ls=':',alpha=0.6)
ax.set_xlabel(r'$\phi_\ell-\phi_\ell^{H}$  (control parameter)',fontsize=11)
ax.set_ylabel('cycle amplitude',fontsize=11)
ax.set_title('SUBCRITICAL (hard onset) — measured, $\\ell_1=+0.27$\n'
             'abrupt, hysteretic: a catastrophe',fontsize=12)
ax.set_xlim(-0.0105,0.0135); ax.set_ylim(-0.21,0.21)
ax.legend(loc='lower right',fontsize=8)
plt.tight_layout(); plt.savefig('bifurcation_mirrored.png',dpi=150)
plt.show()
print("saved bifurcation_mirrored.png")