import json, csv, os, numpy as np
D = "/workspace/d1p/data"
ev = list(csv.DictReader(open(os.path.join(D, "events.csv"))))
fd = list(csv.DictReader(open(os.path.join(D, "fd.csv"))))
for r in ev:
    for k in ["theta","delta","d","a","rho","lhs","rhs","err_rel","rank1_rel","one_plus","cond_plus","dJ","dJ_pred"]:
        r[k] = float(r[k])
    for k in ["N","cell"]:
        r[k] = int(r[k])
    r["kappa"] = float(r["kappa"]); r["stretch"] = float(r["stretch"])
for r in fd:
    for k in list(r.keys()):
        if k not in ("limiter",):
            r[k] = float(r[k]) if r[k] not in ("", "None") else None
print("total events", len(ev), "  FD events", len(fd))

# ---- L0 identity error
E = np.array([abs(r["err_rel"]) for r in ev])
R1 = np.array([abs(r["rank1_rel"]) for r in ev])
print(f"(B.1) relative error: max={E.max():.3e}  median={np.median(E):.3e}  p99={np.percentile(E,99):.3e}")
print(f"rank-one relative error: max={R1.max():.3e}")
print(f"min |1+delta d| = {min(abs(r['one_plus']) for r in ev):.3e}")

# by limiter/grid
print("\n--- grouped: identity error (max / median) ---")
groups = {}
for r in ev:
    groups.setdefault((r["limiter"], r["kappa"]), []).append(r)
for (lim, kap), rs in sorted(groups.items()):
    e = np.array([abs(x["err_rel"]) for x in rs])
    print(f"  {lim:18s} kappa={kap:5.2f} n={len(rs):4d}  max_err={e.max():.2e}  med={np.median(e):.2e}")

# ---- d distribution
print("\n--- d distribution (by grid/limiter/kink) ---")

dist = json.load(open(os.path.join(D, "dist.json")))
hdr = f"{'grid':>12s} {'limiter':>18s} {'kappa':>6s} {'n':>4s} {'med|d|':>8s} {'q10':>7s} {'q90':>7s} {'min d':>8s} {'max d':>7s}"
print(hdr)
for k, v in sorted(dist.items()):
    print(f"{v['N']:>6d}/{v['stretch']:<5.1f} {v['limiter']:>18s} {v['kappa']:>6.2f} {v['count']:>4d} "
          f"{v['med_abs']:>8.4f} {v['q10']:>7.4f} {v['q90']:>7.4f} {v['dmin']:>8.3f} {v['dmax']:>7.3f}")
