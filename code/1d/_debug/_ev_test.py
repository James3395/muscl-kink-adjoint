import os, sys, numpy as np
sys.path.insert(0, "/workspace/d1p/code")
from d1p_fv import Problem, Limiter
from exp_core import make_cache, find_crossings, check_event

prb = Problem(32)
lim = Limiter("minmod")
ts = np.linspace(-2.0, 2.0, 801)
cache = make_cache(prb, lim, ts)
ev = find_crossings(prb, lim, ts, cache[1], 0.0, cache)
print("crossings:", len(ev))
errs, ds = [], []
for (t, i, U) in ev:
    r = check_event(prb, lim, t, i, U, 0.0)
    if r is None:
        print(f"  theta={t:.6f} cell={i}: skipped (|S|!=1)"
)
        continue
    errs.append(r["err_rel"]); ds.append(r["d"])
    print(f"  theta={t:+.6f} cell={i:2d} d={r['d']:+.5f} a={r['a']:+.4f} rho={r['rho']:+.4f} "
          f"err_rel={r['err_rel']:.2e} rank1={r['rank1_rel']:.1e} cond+={r['cond_plus']:.2e}")
print("max err_rel:", max(errs), " med|d|:", np.median(np.abs(ds)))
