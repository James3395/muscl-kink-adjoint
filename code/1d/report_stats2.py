import json, csv, os, numpy as np
D = "/workspace/d1p/data"
fd = list(csv.DictReader(open(os.path.join(D, "fd.csv"))))
def f(x):
    try: return float(x)
    except: return None
rows = []
for r in fd:
    d = {k: f(v) for k, v in r.items() if k != "limiter"}
    d["limiter"] = r["limiter"]
    rows.append(d)
print("FD events", len(rows), "with R:", sum(1 for r in rows if r.get("R_meas") is not None))

# --- factor consistency
print("\n--- four factors: FD vs assembly (relative difference) ---")
for key in ["d", "a", "rho"]:
    diffs = [abs(r[f"{key}_fd"] - r[f"{key}_asm"]) / max(abs(r[f"{key}_asm"]), 1e-30)
             for r in rows if r.get(f"{key}_fd") is not None]
    diffs = np.array(diffs)
    print(f"  {key:4s}: n={len(diffs):4d} median={np.median(diffs):.2e} p90={np.percentile(diffs,90):.2e} max={diffs.max():.2e}")

# --- g+/- consistency (by kink type)
print("\n--- g+/- FD vs assembly (relative difference, by limiter/kappa) ---")
grp = {}
for r in rows:
    grp.setdefault((r["limiter"], r["kappa"]), []).append(r)
for (l, k), rs in sorted(grp.items()):
    e = []
    for r in rs:
        if r.get("gmin_fd") is None: continue
        sc = max(abs(r["gmin_asm"]), 1e-30)
        e.append(abs(r["gmin_fd"] - r["gmin_asm"]) / sc)
    if e:
        print(f"  {l:16s} k={k:5.2f} n={len(e):3d} max={max(e):.2e} median={np.median(e):.2e}")

# --- comparison of R
print("\n--- (C.1) ratio: R_meas vs R_pred ---")
rr = [r for r in rows if r.get("R_meas") is not None and r.get("R_pred") is not None]
print(f"n={len(rr)}")
bins = [(-1,0.02),(0.02,0.05),(0.05,0.1),(0.1,0.3),(0.3,1.0)]
for lo,hi in bins:
    sub = [r for r in rr if lo <= abs(r["d_asm"]) < hi]
    if not sub: continue
    eR = [abs(r["R_meas"] - r["R_pred"]) / abs(r["R_pred"]) for r in sub]
    e2 = [abs(r["R_meas"] - 2.0) / 2.0 for r in sub]
    print(f"  |d| in [{lo},{hi}): n={len(sub):3d}  |R_meas-R_pred|/R_pred med={np.median(eR):.2e} max={max(eR):.2e}"
          f"   |R_meas-2|/2 med={np.median(e2):.2e}")
print("\n  individual samples (5 largest |d|):")
for r in sorted(rr, key=lambda z: -abs(z["d_asm"]))[:5]:
    print(f"   N={int(r['N'])} s={r['stretch']} {r['limiter']:16s} d={r['d_asm']:+.4f} "
          f"R_meas={r['R_meas']:.5f} R_pred={r['R_pred']:.5f}  difference from 2.0 {abs(r['R_meas']-2)/2:.3f} vs pred {abs(r['R_pred']-2)/2:.3f}")

print("\n  individual samples (5 smallest |d|):")
for r in sorted(rr, key=lambda z: abs(z["d_asm"]))[:5]:
    print(f"   N={int(r['N'])} s={r['stretch']} {r['limiter']:16s} d={r['d_asm']:+.4f} "
          f"R_meas={r['R_meas']:.5f} R_pred={r['R_pred']:.5f}")

# --- step-size ladder
L = json.load(open(os.path.join(D,"ladder.json")))
print("\n--- FD step-size ladder (d=%.4f, assembly diff=%.6e) ---" % (L["d"], L["asm_diff"]))
for r in L["rows"]:
    print(f"   s={r['s']:.0e} diff={r['diff']:.8e} err_vs_asm={r['err_vs_asm']:.2e}")

# --- pole
P = json.load(open(os.path.join(D,"pole.json")))
print("\n--- pole sweep ---")
for r in P:
    c = r["closest"]
    print(f"  r0={r['r0']:.2f} n={r['n']:3d} d_med={r['d_median']:+.4f} closest: d={c['d']:+.4f} "
          f"1+d={c['one_plus']:+.3e} cond(A+)={c['cond_plus']:.3e} |g+-g-|={c['diff']:.3e}")

# --- classification
C = json.load(open(os.path.join(D,"classify.json")))
print("\n--- classification sweep ---")
print("d_eff<=m-1 holds in all cases:", C["deff_ok"], " B2 appearing at m<=N:", C["b2_needs_m_gt_N"][:5], "total", len(C["b2_needs_m_gt_N"]))
for r in C["random"]:
    if r["m"] in (3,4,6,12):
        print(f"  N={r['N']} m={r['m']:2d} B1={r['counts']['B1']:3d}/{r['rep']} Wendel={r['wendel']:.4f} "
              f"nu_med={r['nu_median']:.3f} nu_min={r['nu_min']:.2e}")
print(" structured:")

for r in C["structured"]:
    print("  ", r)
