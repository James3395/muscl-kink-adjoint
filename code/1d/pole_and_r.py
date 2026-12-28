import json, csv, os, sys, re, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "/workspace/d1p/code")
D = "/workspace/d1p/data"
fd = list(csv.DictReader(open(D + "/fd.csv")))
def num(x):
    try: return float(x)
    except: return None
for r in fd:
    for k in list(r):
        if k != "limiter": r[k] = num(r[k])

def r0_of(tag):
    m = re.match(r"thr_r([\d.]+)_d", tag)
    return float(m.group(1)) if m else None

print("== R_meas vs R_pred: lower kinks only (dl=0, delta=+1) ==")
sub = []
for r in fd:
    r0 = r0_of(r["limiter"])
    if r0 is None or abs(r["kappa"] - r0) > 1e-6: continue
    if r["R_meas"] is None: continue
    sub.append(r)
print("n =", len(sub))
for lo, hi in [(0, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.0), (1.0, 2.0)]:
    s2 = [r for r in sub if lo <= abs(r["d_asm"]) < hi]
    if not s2: continue
    e1 = np.array([abs(r["R_meas"] - r["R_pred"]) / abs(r["R_pred"]) for r in s2])
    print(f"  |d|∈[{lo},{hi}) n={len(s2):3d}  |Rmeas-Rpred|/Rpred: med={np.median(e1):.2e} max={e1.max():.2e}"
          f"   (R-2)/2: meas={np.median([abs(r['R_meas']-2)/2 for r in s2]):.3f}"
          f" pred={np.median([abs(r['R_pred']-2)/2 for r in s2]):.3f}")

# ============ pole: upper kink (dl=delta, dr=0) with delta=-1, pole at d=+1 ============
from d1p_fv import Problem, Limiter, solve_steady, solve_frozen
from run_all import sweep_states, find_events, analyse, fd_g, TS
print("\n== pole approach: upper kink with delta=-1, d -> +1 ==")
out = []
for r0 in np.linspace(1.20, 1.46, 14):
    prb = Problem(64, stretch=0.5); prb.stretch_tag = 0.5
    lim = Limiter("thr", r0=float(r0), delta=1.0)
    states = sweep_states(prb, lim, TS)
    ev = find_events(prb, lim, TS, states, float(r0) + 1.0)
    best = None
    for (t, cell, U) in ev:
        r = analyse(prb, lim, t, cell, U, float(r0) + 1.0)
        if r is None: continue
        if best is None or abs(r["one_plus"]) < abs(best[0]["one_plus"]):
            best = (r, t, cell, U)
    if best is None:
        out.append(dict(r0=float(r0), n=len(ev))); continue
    r, t, cell, U = best
    # FD measurement of |g+ - g-| (dl=1, dr=0)

    gm = fd_g(prb, lim, t, cell, float(r0) + 1.0, 1.0, 1e-7, U)
    gp = fd_g(prb, lim, t, cell, float(r0) + 1.0, 0.0, 1e-7, U)
    rec = dict(r0=float(r0), n=len(ev), d=r["d"], one_plus=r["one_plus"],
               cond=float(np.linalg.cond(__import__("numpy").linalg.matrix_power(
                   np.eye(64) + 0, 1) * 0 + 0)) if False else r["cond_plus"],
               diff_asm=abs(r["lhs"]), dJ=abs(r["dJ"]),
               diff_fd=None if (gm is None or gp is None) else abs(gp - gm),
               amp=None)
    if rec["diff_fd"] is not None and abs(r["one_plus"]) > 0:
        rec["amp"] = rec["diff_fd"] * abs(r["one_plus"])
    out.append(rec)
    print(f"  r0={r0:.3f} n={len(ev):2d} d={r['d']:+.5f} 1+δd={r['one_plus']:+.3e} "
          f"cond={r['cond_plus']:.2e} |Δg|_asm={abs(r['lhs']):.3e} "
          f"|Δg|_fd={rec['diff_fd'] if rec['diff_fd'] is None else round(rec['diff_fd'], 8)} "
          f"|Δg|*|1+δd|={None if rec['amp'] is None else round(rec['amp'],6)}", flush=True)
json.dump(out, open(D + "/pole2.json", "w"), indent=1)
