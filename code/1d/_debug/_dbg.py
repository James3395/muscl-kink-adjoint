import os, sys, numpy as np, traceback
sys.path.insert(0, "/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady, first_order_state
from scipy.optimize import brentq

prb = Problem(32)
lim = Limiter("minmod")
ts = np.linspace(-2.0, 2.0, 801)
states = []
U = first_order_state(prb, ts[0])
bad = 0
for t in ts:
    U, ok, it, nr = solve_steady(prb, lim, t, U0=U)
    if not ok: bad += 1
    states.append(U.copy())
print("count of non-converged runs:", bad)

R = np.array([prb.r_ratio(u) for u in states])
print("inf/nan in R:", np.sum(~np.isfinite(R)))
i = 24
f = R[:, i]
sgn = np.sign(f)
idx = [k for k in range(len(ts)-1) if np.isfinite(f[k]) and np.isfinite(f[k+1]) and sgn[k]*sgn[k+1] < 0]
print("cell", i, "sign changes:", len(idx), idx[:5])
if idx:
    k = idx[0]
    print("bracket", ts[k], ts[k+1], f[k], f[k+1])
    def g(t):
        U, ok, _, _ = solve_steady(prb, lim, t, U0=states[k])
        return prb.r_ratio(U)[i]
    try:
        root = brentq(g, ts[k], ts[k+1], xtol=1e-15, rtol=1e-15, maxiter=200)
        print("root", root, "f", g(root))
    except Exception as e:
        traceback.print_exc()
