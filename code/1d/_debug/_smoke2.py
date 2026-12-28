import numpy as np, sys
sys.path.insert(0,"/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady
# uniform-grid analytic check d = 1/(2(1+c h/a))
for N in [16,32,64]:
    prb=Problem(N,stretch=0.0); lim=Limiter("minmod")
    U,ok,it,nr=solve_steady(prb,lim,0.0)
    A=prb.assemble(U,0.0,lim)
    h=1.0/N; c,a=prb.c,prb.a
    print(f"N={N} conv={ok} it={it} |R|={nr:.2e} max|U|={np.abs(U).max():.3f} |S|={len(A['S'])} "
          f"analytic d={1/(2*(1+c*h/a)):.6f}")
    r=prb.r_ratio(U); print("   r:",np.round(r,2))
# non-uniform
for stretch in [0.35,0.6]:
    prb=Problem(32,stretch=stretch); lim=Limiter("minmod")
    U,ok,it,nr=solve_steady(prb,lim,0.0)
    print(f"stretch={stretch} conv={ok} it={it} |R|={nr:.2e} h range=[{prb.h.min():.4f},{prb.h.max():.4f}]")
    A=prb.assemble(U,0.0,lim)
    d=np.array([prb.assemble(U,0.0,lim)['d'].get(f,np.nan) for f in range(32)])
