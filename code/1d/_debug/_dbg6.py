import numpy as np, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0,"/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady
prb=Problem(64,stretch=0.5); lim=Limiter("thr",r0=0.6,delta=1.0)
U,ok,_,_=solve_steady(prb,lim,0.0)
r=prb.r_ratio(U); phi=lim.phi(r); s=prb.source(0.0)
rng=np.random.default_rng(1); v=rng.normal(size=prb.N)
M=prb.jac_U(phi)
R0=prb.residual(U,phi,s)
for t in [1e-6,1e-8]:
    Rt=prb.residual(U+t*v,phi,s)      # phi held fixed
    print("M check t=%.0e relerr=%.2e"%(t,np.linalg.norm((Rt-R0)/t-M@v)/np.linalg.norm(M@v)))
# full A
prb._limiter=lim
A=prb.full_jac(U,phi,"+")
dphi=lim.dphi(r)
P=prb.dR_dphi(U)
term=P@(dphi*(np.array([prb.grad_r(U,i)@v for i in range(prb.N)])))
Av=A@v
print("A vs Mv+term:", np.linalg.norm(Av-(M@v+term))/np.linalg.norm(Av))
for t in [1e-6,1e-8]:
    Rt=prb.residual(U+t*v,lim.phi(prb.r_ratio(U+t*v)),s)
    d=(Rt-R0)/t
    err=np.abs(d-Av); i=err.argmax()
    print("full A t=%.0e relerr=%.2e worst row %d fd=%.6e asm=%.6e"%(
        t,np.linalg.norm(d-Av)/np.linalg.norm(Av),i,d[i],Av[i]))
print("values of r near kinks:", np.sort(r)[:3], np.sort(r)[-3:])
print("phi at r=1.5536:"
, lim.phi(np.array([1.553626192780113])))
