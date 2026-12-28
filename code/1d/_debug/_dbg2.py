import os, sys, numpy as np, traceback
sys.path.insert(0, "/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady, first_order_state
from scipy.optimize import brentq

prb = Problem(32); lim = Limiter("minmod")
ts = np.linspace(-2.0, 2.0, 801)
states=[]; U=first_order_state(prb, ts[0])
for t in ts:
    U,ok,_,_ = solve_steady(prb, lim, t, U0=U); states.append(U.copy())
states=np.array(states)
R = np.array([prb.r_ratio(u) for u in states])
N=prb.N; kappa=0.0
def nearest(t):
    return states[int(np.argmin(np.abs(ts-t)))]
tot=0
for i in range(N):
    f=R[:,i]-kappa; sgn=np.sign(f)
    n=0
    for k in range(len(ts)-1):
        if sgn[k]*sgn[k+1] < 0:
            n+=1
    tot+=n
print("total sign changes:", tot)
# manually try a true zero

i=24; k=397
print("bracket", ts[k], ts[k+1], R[k,i], R[k+1,i])
def g(t):
    U,ok,_,_ = solve_steady(prb, lim, t, U0=nearest(t))
    return prb.r_ratio(U)[i]
print("g(a),g(b) =", g(ts[k]), g(ts[k+1]))
root = brentq(g, ts[k], ts[k+1], xtol=1e-15, rtol=1e-15, maxiter=200)
print("root", root, "g(root)", g(root))
