import numpy as np, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady, solve_frozen, first_order_state
from run_all import sweep_states, find_events, analyse, fd_g, TS

prb = Problem(64, stretch=0.5); prb.stretch_tag = 0.5
lim = Limiter("thr", r0=0.6, delta=1.0)
states = sweep_states(prb, lim, TS)
ev = find_events(prb, lim, TS, states, 0.6)
print("events", len(ev))
t, cell, U = ev[len(ev)//2]
ref = analyse(prb, lim, t, cell, U, 0.6)
print("d", ref["d"], "dJ", ref["dJ"], "lhs", ref["lhs"], "g-", ref["g_minus"], "g+", ref["g_plus"])
print("rho", ref["rho"], "a", ref["a"])
for s in [1e-5, 1e-6, 1e-7]:
    for dside, lab in [(0.0, "-"), (1.0, "+")]:
        Up, o1, it1, r1 = solve_frozen(prb, lim, t+s, cell, 0.6, dside, U0=U)
        Um, o2, it2, r2 = solve_frozen(prb, lim, t-s, cell, 0.6, dside, U0=U)
        gp = (np.sum(prb.wgt*prb.h*Up)-np.sum(prb.wgt*prb.h*Um))/(2*s)
        print(f"  s={s:.0e} side {lab}: ok={o1},{o2} it={it1},{it2} |R|={r1:.1e},{r2:.1e} g={gp:+.8e}")
# inspect the state on the '+' branch at theta+s and the limiter values
Up,_,_,_ = solve_frozen(prb, lim, t+1e-6, cell, 0.6, 1.0, U0=U)
r = prb.r_ratio(Up)
print("theta+s: r_cell", r[cell], "other min |r-r0|",
      np.min(np.abs(np.delete(r, cell) - 0.6)), "  any r≈1.6:", np.min(np.abs(r-1.6)))
print("phi_cell(frozen)", prb._limiter if False else lim.phi(r)[cell], "expected"
, 1.0*(r[cell]-0.6))
