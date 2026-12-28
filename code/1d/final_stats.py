import json, csv, os, numpy as np
D = "/workspace/d1p/data"
ev = list(csv.DictReader(open(D + "/events.csv")))
fd = list(csv.DictReader(open(D + "/fd.csv")))
def num(x):
    try: return float(x)
    except: return None
for r in ev:
    for k in list(r):
        if k not in ("limiter",): r[k] = num(r[k])
for r in fd:
    for k in list(r):
        if k not in ("limiter",): r[k] = num(r[k])

print("== d distribution (aggregated) ==")
print(f"{'grid':>10s} {'limiter':>16s} {'k':>5s} {'n':>3s} {'med|d|':>7s} {'q10':>6s} {'q90':>6s} {'min':>7s} {'max':>7s}")
for r in sorted(ev, key=lambda z: (z["N"], z["stretch"], z["limiter"], z["kappa"])):
    pass
grp = {}
for r in ev:
    grp.setdefault((int(r["N"]), r["stretch"], r["limiter"], r["kappa"]), []).append(abs(r["d"]))
for k, v in sorted(grp.items()):
    v = np.array(v)
    print(f"{k[0]:>5d}/{k[1]:<4.1f} {k[2]:>16s} {k[3]:>5.2f} {len(v):>3d} {np.median(v):>7.4f} "
          f"{np.percentile(v,10):>6.4f} {np.percentile(v,90):>6.4f} {v.min():>7.4f} {v.max():>7.3f}")

print("\n== |d| aggregation over all events (deduplicating limiter aliases: keep only one of minmod/vanleer/thr_r0.00) ==")
seen = set(); pool = []
for r in ev:
    tag = r["limiter"]
    if tag == "thr_r0.00_d1":   # equivalent to minmod, avoid double counting
        continue
    pool.append(abs(r["d"]))
pool = np.array(pool)
print(f"n={len(pool)} med={np.median(pool):.4f} q10={np.percentile(pool,10):.4f} "
      f"q90={np.percentile(pool,90):.4f} min={pool.min():.4f} max={pool.max():.3f}")
print(f"frac(|d|<0.05)={np.mean(pool<0.05):.3f}  frac(|d|<0.1)={np.mean(pool<0.1):.3f}")

print("\n== med|d| per grid (thr isolated kinks, aggregated by r0) ==")
for N in [32, 64, 128]:
    v = np.array([abs(r["d"]) for r in ev if int(r["N"]) == N and r["limiter"].startswith("thr")
                  and r["kappa"] > 0.01])
    print(f"  N={N:3d}: n={len(v):3d} med={np.median(v):.4f} q10={np.percentile(v,10):.4f} q90={np.percentile(v,90):.4f}")

print("\n== (C.1) R_meas vs R_pred: isolated kinks only (thr, kappa>0) ==")
iso = [r for r in fd if r["limiter"].startswith("thr") and r["R_meas"] is not None]
print("n =", len(iso))
for lo, hi in [(0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 2.0)]:
    sub = [r for r in iso if lo <= abs(r["d_asm"]) < hi]
    if not sub: continue
    e1 = np.array([abs(r["R_meas"] - r["R_pred"]) / abs(r["R_pred"]) for r in sub])
    e2 = np.array([abs(r["R_meas"] - 2.0) / 2.0 for r in sub])
    ep = np.array([abs(r["R_pred"] - 2.0) / 2.0 for r in sub])
    print(f"  |d|∈[{lo},{hi}) n={len(sub):3d} |R_meas-R_pred|/R_pred med={np.median(e1):.2e} max={e1.max():.2e}"
          f" | (R-2)/2: meas={np.median(e2):.3f} pred={np.median(ep):.3f}")
print("\n== contamination control: minmod/vanleer at r=0 ==")
for lname in ["minmod", "vanleer"]:
    sub = [r for r in fd if r["limiter"] == lname and r["kappa"] == 0.0]
    if not sub: continue
    e1 = np.array([abs(r["R_meas"] - r["R_pred"]) / abs(r["R_pred"]) for r in sub if r["R_meas"]])
    print(f"  {lname:8s} n={len(e1):2d} |R_meas-R_pred|/R_pred med={np.median(e1):.2e}")

print("\n== multi-face (B.2) ==")
for r in json.load(open(D + "/multi.json")):
    if r.get("failed"):
        print("  failed", r); continue
    print(f"  N={r['N']} s={r['stretch']} m={r['m']} err_rel={r['err_rel']:.2e} eta={r['eta']:.3e}"
          f" kappa_nc={r['kappa_nc']:.3f} lead={r['lead']:.3e} |rhs-lead|={abs(r['wood_minus_lead']):.2e}"
          f" bound={r['bound']:.2e} ok={r['bound_ok']} d={['%.3f'%x for x in r['d_each']]}")

print("\n== pole ==")
for r in json.load(open(D + "/pole.json")):
    c = r["closest"]
    print(f"  r0={r['r0']:.2f} n={r['n']:3d} med_d={r['d_median']:+.4f} min|1+d|={abs(c['one_plus']):.3e}"
          f" d={c['d']:+.4f} cond(A+)={c['cond_plus']:.3e} |g+-g-|={c['diff']:.3e}")

print("\n== classification ==")
C = json.load(open(D + "/classify.json"))
print("  d_eff<=m-1:", C["deff_ok"], "  B2@m<=N:", len(C["b2_needs_m_gt_N"]))
for r in C["random"]:
    if r["m"] in (2, 3, 4, 6):
        print(f"  N={r['N']} m={r['m']:2d} B1={r['counts']['B1']:3d}/{r['rep']} Wendel={r['wendel']:.4f}"
              f"  nu_med={r['nu_median']:.3f}")
print(" structured:")

for r in C["structured"]:
    if r["kind"] in ("plusminus_basis", "edge_pair"):
        print("  ", r)
