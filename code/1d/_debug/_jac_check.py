import numpy as np, sys
sys.path.insert(0,"/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady
for N,st in [(17,0.0),(32,0.5),(64,0.5)]:
    prb=Problem(N,stretch=st); lim=Limiter("vanleer")
    U,ok,it,nr=solve_steady(prb,lim,0.3)
    phi=lim.phi(prb.r_ratio(U))
    A1=prb.jac_U(phi); A2=prb.jac_U_slow(phi)
    print(N,st,"conv",ok,"analytic vs basis-vector max relative difference:"
,np.max(np.abs(A1-A2))/np.max(np.abs(A2)))
