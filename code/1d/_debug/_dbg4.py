import numpy as np, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0,"/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady
prb=Problem(64,stretch=0.5); lim=Limiter("thr",r0=0.6,delta=1.0)
for th in [0.0, 0.37, -1.1]:
    U,ok,_,_=solve_steady(prb,lim,th)
    A=prb.assemble(U,th,lim)
    g_asm=-A["gradJ"] @ np.linalg.solve(A["A_minus"], A["b"])
    for s in [1e-6,1e-8]:
        Up,_,_,_=solve_steady(prb,lim,th+s,U0=U)
        Um,_,_,_=solve_steady(prb,lim,th-s,U0=U)
        gp=np.sum(prb.wgt*prb.h*Up); gm=np.sum(prb.wgt*prb.h*Um)
        print(f"th={th}: s={s:.0e} FD={((gp-gm)/(2*s)):+.8e} asm={g_asm:+.8e} relerr={abs((gp-gm)/(2*s)-g_asm)/abs(g_asm):.2e}")
    # directional-derivative check A

    rng=np.random.default_rng(1); v=rng.normal(size=prb.N)
    r0_=prb.r_ratio(U); phi=lim.phi(r0_)
    R0=prb.residual(U,phi,prb.source(th))
    Av=A["A_minus"]@v
    for t in [1e-6,1e-8]:
        Rt=prb.residual(U+t*v, lim.phi(prb.r_ratio(U+t*v)), prb.source(th))
        d=(Rt-R0)/t
        print(f"   dir-deriv t={t:.0e} relerr={np.linalg.norm(d-Av)/np.linalg.norm(Av):.2e}")
