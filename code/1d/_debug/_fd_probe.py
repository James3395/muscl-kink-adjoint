import numpy as np, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady, solve_frozen
from exp_core import make_cache, find_crossings, check_event

prb = Problem(64)
lim = Limiter("minmod")
ts = np.linspace(-2.0, 2.0, 801)
cache = make_cache(prb, lim, ts)

for kappa in [0.0, 1.0]:
    ev = find_crossings(prb, lim, ts, cache[1], kappa, cache)
    print(f"kappa={kappa}: {len(ev)} events")
    for (t, i, U) in ev[:3]:
        r = prb.r_ratio(U)
        A = prb.assemble(U, t, lim, tol=1e-8)
        if len(A["S"]) != 1:
            print("   |S|!=1", A["S"]); continue
        dl, dr, delta = 0, 0, 0
        for (k, a_, b_) in lim.kinks:
            if abs(k-kappa) < 1e-14: dl, dr, delta = a_, b_, b_-a_
        print(f" cell={i} d={A['d'][i]:+.5f} a={A['a'][i]:+.3e} rho={A['rho'][i]:+.3f} "
              f"asm: g-={A['g_minus']:+.6e} g+={A['g_plus']:+.6e} diff={A['g_plus']-A['g_minus']:+.6e}")
        # check of neighbour r values
        print(f"   neighbour r: r_[{i-1}]={r[(i-1)%64]:.3e}  r_[{i}]={r[i]:.2e}  r_[{i+1}]={r[(i+1)%64]:.3e}"
)
        for s in [1e-4, 1e-5, 1e-6, 1e-7]:
            gm = None; gp = None
            try:
                Um,okm,_,_ = solve_frozen(prb, lim, t - s, i, kappa, dl, U0=U)
                Um2,okm2,_,_ = solve_frozen(prb, lim, t + s, i, kappa, dl, U0=U)
                gmin_c = (np.sum(prb.wgt*prb.h*Um2)-np.sum(prb.wgt*prb.h*Um))/(2*s)
                Up,okp,_,_ = solve_frozen(prb, lim, t - s, i, kappa, dr, U0=U)
                Up2,okp2,_,_ = solve_frozen(prb, lim, t + s, i, kappa, dr, U0=U)
                gplus_c = (np.sum(prb.wgt*prb.h*Up2)-np.sum(prb.wgt*prb.h*Up))/(2*s)
                print(f"    s={s:.0e} FD: g-={gmin_c:+.6e} g+={gplus_c:+.6e} diff={gplus_c-gmin_c:+.6e}")
            except Exception as e:
                print("    s=",s,"fail",e)
