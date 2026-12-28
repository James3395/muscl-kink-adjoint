import numpy as np, sys
sys.path.insert(0,"/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady
for N,st in [(17,0.0),(32,0.5),(64,0.5)]:
    prb=Problem(N,stretch=st); lim=Limiter("vanleer")
    U,ok,it,nr=solve_steady(prb,lim,0.3)
    prb._limiter=lim
    phi=lim.phi(prb.r_ratio(U))
    for side in "-+":
        A1=prb.full_jac(U,phi,side); A2=prb.full_jac_ref(U,phi,side)
        print(N,st,side,"vectorised vs per-face max relative difference:"
,np.max(np.abs(A1-A2))/np.max(np.abs(A2)))
