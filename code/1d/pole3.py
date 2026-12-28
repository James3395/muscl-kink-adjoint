import json, csv, os, sys, re, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady, solve_frozen
from run_all import sweep_states, find_events, analyse, fd_g, TS
D = "/workspace/d1p/data"

fd = list(csv.DictReader(open(D + "/fd.csv")))
for r in fd:
    for k in list(r):
        if k != "limiter":
            try: r[k] = float(r[k])
            except: r[k] = None
def r0_of(tag):
    m = re.match(r"thr_r([\d.]+)_d", tag); return float(m.group(1)) if m else None
sub = [r for r in fd if r0_of(r["limiter"]) is not None and abs(r["kappa"] - r0_of(r["limiter"])) < 1e-6
       and r["R_meas"] is not None]
e1 = np.array([abs(r["R_meas"] - r["R_pred"]) / abs(r["R_pred"]) for r in sub])
print(f"(C.1) lower kink n={len(sub)}: med={np.median(e1):.2e} p75={np.percentile(e1,75):.2e} "
      f"p90={np.percentile(e1,90):.2e} frac<1e-2={np.mean(e1<1e-2):.2f} frac<5e-2={np.mean(e1<5e-2):.2f}")
dabs = np.array([abs(r["d_asm"]) for r in sub])
e2 = np.array([abs(r["R_meas"] - 2.0) / 2.0 for r in sub])
ep = np.array([abs(r["R_pred"] - 2.0) / 2.0 for r in sub])
print(f"   (C.1) misread as a naive 2:1 ratio, relative deviation: measured med={np.median(e2):.3f} predicted med={np.median(ep):.3f}")
# at small |d| the two are indistinguishable
for lo, hi in [(0, 0.05), (0.05, 0.1), (0.1, 0.2)]:
    s2 = [r for r in sub if lo <= abs(r["d_asm"]) < hi]
    print(f"   |d|∈[{lo},{hi}) n={len(s2)}")

print("\n== pole: same state with the branch slope delta set to -1 (1+delta*d = 1-d), d -> 1 ==")
res = []
for r0 in [1.25, 1.30, 1.33, 1.35, 1.36, 1.37, 1.38, 1.40, 1.42, 1.45, 1.50, 1.60]:
    prb = Problem(64, stretch=0.5); prb.stretch_tag = 0.5
    lim = Limiter("thr", r0=float(r0), delta=1.0)
    states = sweep_states(prb, lim, TS)
    ev = find_events(prb, lim, TS, states, float(r0))
    best = None
    for (t, cell, U) in ev:
        r = analyse(prb, lim, t, cell, U, float(r0))
        if r is None: continue
        op = 1.0 + (-1.0) * r["d"]
        if best is None or abs(op) < abs(best[0]):
            best = (op, r, t, cell, U)
    if best is None:
        print(f"  r0={r0:.2f}: no events"); continue
    op, r, t, cell, U = best
    # analytic: A+ = A- + delta Phi w^T with delta=-1
    A = prb.assemble(U, t, lim, tol=1e-7)
    Ap = A["A_minus"] - np.outer(A["Phi"][cell], A["w"][cell])
    cond = float(np.linalg.cond(Ap))
    # FD: dside = dl + delta = -1
    gm = fd_g(prb, lim, t, cell, float(r0), 0.0, 1e-7, U)
    gp = fd_g(prb, lim, t, cell, float(r0), -1.0, 1e-7, U)
    dfd = None if (gm is None or gp is None) else abs(gp - gm)
    dasm = abs(r["lhs"].replace(0, 0)) if False else None
    # compute g+ directly with A+

    gJ = prb.gradJ(); b = A["b"]
    gpa = -gJ @ np.linalg.solve(Ap, b); gma = -gJ @ A["z"]
    print(f"  r0={r0:.2f} d={r['d']:+.5f} 1-d={op:+.3e} cond(A+)={cond:.2e} "
          f"|Δg|_asm={abs(gpa-gma):.3e} |Δg|_fd={None if dfd is None else round(dfd,9)} "
          f"|Δg|*|1-d|={abs(gpa-gma)*abs(op):.3e}")
    res.append(dict(r0=r0, d=r["d"], one_plus=op, cond=cond, dg_asm=abs(gpa - gma),
                    dg_fd=dfd, amp=abs(gpa - gma) * abs(op)))
json.dump(res, open(D + "/pole_delta_minus.json", "w"), indent=1)
