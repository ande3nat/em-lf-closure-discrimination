import sympy as sp

# symbols
al,pib,s0,rs,ell,gam,th,eta,mu,phiY,phil = sp.symbols(
    'alpha pi_b s_0 r^* ell gamma theta eta mu phi_Y phi_l', positive=True)
kp,kr,es,f,b,lam = sp.symbols("kappa'_* kappa_r eta_s f b lambda", positive=True)

# ---- EM Jacobian (state Y,L,i), Lambda=0, Y*=1 ----
a11 = al*(kp*(pib + f*es*ell**2) + kr*es*ell - s0)
a12 = -al*(kp*(rs + f*ell*es) + kr*es)
a13 = -al*(f*ell*kp + kr)
J_EM = sp.Matrix([[a11,a12,a13],[gam*ell,-gam,0],[th*(phiY-phil*ell),th*phil,-th]])

# ---- LF Jacobian (state Y,i,psi), b symbolic, zeta=0 ----
b11 = al*(kp*(pib - rs*ell) - s0)
b12 = -al*(f*ell*kp + kr)
b13 = -al*(s0/mu)*(kp*(rs + f*ell*es) + kr*es)
J_LF = sp.Matrix([[b11,b12,b13],
                  [th*phiY,-th,th*phil*s0/mu],
                  [0, eta*b, -eta + eta*b*es*s0/mu]])

# ---- 0) numerical cross-check vs verified Step-1 eigenvalues ----
base = {al:1,pib:sp.Rational(3,10),s0:sp.Rational(1,5),rs:sp.Rational(3,100),
        ell:sp.Rational(17,10),gam:sp.Rational(3,10),th:sp.Rational(1,4),
        eta:sp.Rational(1,2),mu:sp.Rational(1,17),phiY:sp.Rational(1,2),
        kp:sp.Rational(3,20),kr:1,es:sp.Rational(1,20),f:1}
# note mu = psi0*s0/ell = 0.5*0.2/1.7 = 1/17
print("EM eigs at phi_l=0:", [complex(v) for v in J_EM.subs(base).subs(phil,0).evalf().eigenvals()])
print("LF eigs at b=0    :", [complex(v) for v in J_LF.subs(base).subs({b:0,phil:0}).evalf().eigenvals()])

# ---- 1) EM: the factorization theorem ----
pEM = sp.Poly(sp.expand((lam*sp.eye(3)-J_EM).det()), lam)
c2,c1,c0 = pEM.nth(2), pEM.nth(1), pEM.nth(0)
print("\nEM: d c2/d phi_l =", sp.simplify(sp.diff(c2,phil)))
for nm,c in [('c1',c1),('c0',c0)]:
    d = sp.simplify(sp.diff(c,phil))
    q = sp.simplify(d/(f*ell*kp+kr))
    print(f"EM: d {nm}/d phi_l divided by conduit (f*ell*kp+kr):")
    sp.pprint(q)
    print("   quotient still contains the conduit pieces jointly?",
          (f*ell*kp+kr) in [sp.factor(q)], "| contains phi_Y?", phiY in d.free_symbols)

# ---- 2) LF dead knob at b=0, any (kr, es, f) ----
pLF0 = sp.Poly(sp.expand((lam*sp.eye(3)-J_LF.subs(b,0)).det()), lam)
print("\nLF at b=0: coefficients contain phi_l?",
      [phil in sp.simplify(pLF0.nth(k)).free_symbols for k in (2,1,0)])
print("LF at b=0 factors as:", sp.factor((lam*sp.eye(3)-J_LF.subs(b,0)).det()))

# ---- 3) LF loop at b>0: every phi_l term carries eta*b ----
pLF = sp.Poly(sp.expand((lam*sp.eye(3)-J_LF).det()), lam)
for k in (2,1,0):
    d = sp.simplify(sp.diff(pLF.nth(k),phil))
    print(f"LF: d c{k}/d phi_l =", sp.factor(d))