import sympy as sp
import numpy as np

Y, L, ii = sp.symbols('Y L i', real=True)
al,pib,s0,rs,ells,gam,th,phiY = 1.0,sp.Rational(3,10),sp.Rational(1,5),sp.Rational(3,100),sp.Rational(17,10),sp.Rational(3,10),sp.Rational(1,4),sp.Rational(1,2)
kmin,kmax = sp.Rational(12,100),sp.Rational(25,100)
m = sp.Rational(46154,10000); f = 1; es = sp.Rational(5,100); kr = 1
sig0 = sp.Rational(1,100); ist = sp.Rational(2,100); Gc = sp.Rational(15,1000)
phil = 0.36314601

ell = L/Y
r  = ii + sig0 + es*(ell - ells)
x  = pib*Y - (f*r + (1-f)*rs)*L
xstar = pib*1 - rs*sp.Rational(17,10)
kap = kmin + (kmax-kmin)/(1 + sp.exp(-m*(x - xstar)))
F1 = al*(kap - kr*(r - rs) - s0*Y + Gc)
F2 = gam*(ells*Y - L)
F3 = th*(ist + phiY*(Y-1) + phil*(ell - ells) - ii)
F = [F1, F2, F3]
vars_ = [Y, L, ii]
eq = {Y: 1, L: sp.Rational(17,10), ii: sp.Rational(1,50)}

B = np.zeros((3,3,3)); C = np.zeros((3,3,3,3))
for k in range(3):
    for a in range(3):
        for b in range(3):
            d2 = sp.diff(F[k], vars_[a], vars_[b])
            B[k,a,b] = float(d2.subs(eq))
            for c in range(3):
                C[k,a,b,c] = float(sp.diff(d2, vars_[c]).subs(eq))

names = ['Y','L','i']
print("=== B (second-derivative arrays), nonzero entries ===")
for k in range(3):
    for a in range(3):
        for b in range(a,3):
            if abs(B[k,a,b])>1e-12:
                print(f"  B_{k+1},{names[a]}{names[b]} = {B[k,a,b]:+.6f}")
print("\n=== C (third-derivative arrays), nonzero entries ===")
for k in range(3):
    for a in range(3):
        for b in range(a,3):
            for c in range(b,3):
                if abs(C[k,a,b,c])>1e-12:
                    print(f"  C_{k+1},{names[a]}{names[b]}{names[c]} = {C[k,a,b,c]:+.6f}")

print("\n=== prediction checks ===")
print(f"row-2 layers all zero?  B: {np.allclose(B[1],0)},  C: {np.allclose(C[1],0)}")
print(f"B_3YY = 0.3086?  -> {B[2,0,0]:+.4f}")
print(f"B_3YL = -0.0908? -> {B[2,0,1]:+.4f}")
print(f"B_3 any i-slot zero? -> {np.allclose(B[2,:,2],0) and np.allclose(B[2,2,:],0)}")
print(f"B_1iL = -0.15?   -> {B[0,2,1]:+.4f}")
print(f"B_1ii = 0?       -> {B[0,2,2]:+.4f}")
print(f"kappa'' at operating point = 0? (S-curve silent in B)")
kpp = sp.diff(kap, x if False else Y, 2)  # placeholder, real check below
xs = sp.symbols('xs'); kap_x = kmin + (kmax-kmin)/(1+sp.exp(-m*(xs-xstar)))
print(f"  kappa''(x*) = {float(sp.diff(kap_x,xs,2).subs(xs,xstar)):+.6f}")
print(f"  kappa'''(x*) = {float(sp.diff(kap_x,xs,3).subs(xs,xstar)):+.6f}  (predict -1.598)")

np.save('B_arrays.npy', B); np.save('C_arrays.npy', C)
print("\nsaved B_arrays.npy, C_arrays.npy for Part 5")