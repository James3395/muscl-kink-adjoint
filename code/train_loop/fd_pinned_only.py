"""The step-0 certification block of kink_pinned.py, runnable on its own.

Fixes the event-free descent direction d, takes one-sided finite differences of
J along d, and compares the three tangents projected on d.  Also records the
branch-set spread (same direction, three step sizes, both sides) and the failure
of the branch-set fixed point.
"""
import json

import numpy as np
import scipy.sparse as sp

import kink_pinned as K

P = K.build()
S = K.Solver(P)
gam, wobj = 1e-4, np.ones(P["N"])
thr = np.zeros(4)
ref = S.solve(thr)
Uref, phi, r = ref["U"], ref["phi"], ref["r"]
xc = K.TARGET_XC[K.SEEDS[0]]
Uobs = Uref + 0.05 * np.exp(-((P["x"] - xc) / 0.40) ** 2)
print(f"reference |R|={ref['res']:.2e} nit={ref['nit']}")

A0, AP = S.resid_jac(Uref, phi, thr)
Dd = K.drdU(Uref, P)
Gd = S.dR_dth(Uref, phi, thr)
base = K.kink_sets(r, Uref, P)
print(f"census: k1={int(base['k1'].sum())} k0={int(base['k0'].sum())} "
      f"interior={int(base['interior'].sum())} plateau={int(base['plateau'].sum())} "
      f"floor={int(base['floor'].sum())}")
rr = np.where(np.isfinite(r), r, 1e30)
print(f"|r-1| on k1: median {np.median(np.abs(rr[base['k1']]-1)):.2e} "
      f"max {np.abs(rr[base['k1']]-1).max():.2e}")

_, g_no = K.tangent_w(S, thr, Uref, phi, base["interior"].astype(float), P,
                      Uobs, gam, wobj, A0, AP, Dd, Gd)
_, g_fr = K.tangent_w(S, thr, Uref, phi, np.zeros(P["N"]), P, Uobs, gam,
                      wobj, A0, AP, Dd, Gd)
et = K.exact_tangent(S, thr, Uref, phi, r, P, Uobs, gam, wobj)
d = -g_no / np.linalg.norm(g_no)
J0 = K.objective(Uref, thr, P, Uobs, gam, wobj)
fd = {}
for s in (1e-5, 1e-6, 1e-7, 1e-8):
    for sg in (1, -1):
        Us = S.solve(thr + sg * s * d, Uref)["U"]
        v = sg * (K.objective(Us, thr + sg * s * d, P, Uobs, gam, wobj) - J0) / s
        fd[f"{sg * s:+.0e}"] = float(v)
        print(f"FD s={sg * s:+.0e}: {v:.8e}")

v_fd = fd["+1e-06"]
proj = {}
for name, gg in (("exact", np.array(et["g"])), ("noevt", g_no), ("frozen", g_fr)):
    proj[name] = dict(gd=float(gg @ d),
                      rel=float(abs(gg @ d - v_fd) / abs(v_fd)),
                      cos=float(K.cos(gg, np.array(et["g"]))))
spread = []
for s in (1e-5, 1e-6, 1e-7, 1e-8):
    for sg in (1, -1):
        w, _, _, _ = K.step_branch_set(S, thr, Uref, phi, r, P, sg * d, s)
        _, gg = K.tangent_w(S, thr, Uref, phi, w, P, Uobs, gam, wobj, A0, AP,
                            Dd, Gd)
        spread.append(dict(s=sg * s, n_ratio=int(w.sum()), gd=float(gg @ d),
                           rel=float(abs(gg @ d - v_fd) / abs(v_fd))))
        print(f"  set s={sg * s:+.0e} n={int(w.sum())} g.d={gg @ d:.6e} "
              f"rel={spread[-1]['rel']:.2e}")
fp = K.branch_fixed_point(S, thr, Uref, phi, r, P, Uobs, gam, wobj)
print(f"fixed point converged={fp['converged']} sweeps={fp['sweeps']} "
      f"n_ratio={fp['n_ratio']} rel_g="
      f"{np.linalg.norm(np.asarray(fp['g']) - np.array(et['g'])) / np.linalg.norm(et['g']):.2e}")
out = dict(reference=dict(res=ref["res"], nit=ref["nit"]),
           census=dict(k1=int(base["k1"].sum()), k0=int(base["k0"].sum()),
                       interior=int(base["interior"].sum()),
                       plateau=int(base["plateau"].sum()),
                       floor=int(base["floor"].sum()),
                       med_abs_r1=float(np.median(np.abs(rr[base["k1"]] - 1))),
                       max_abs_r1=float(np.abs(rr[base["k1"]] - 1).max())),
           xc=xc, fd=fd, v_fd=v_fd, proj=proj, spread=spread,
           spread_gd=[float(min(v["gd"] for v in spread)),
                      float(max(v["gd"] for v in spread))],
           fixed_point=dict(converged=fp["converged"], sweeps=fp["sweeps"],
                            n_ratio=fp["n_ratio"],
                            rel_g=float(np.linalg.norm(np.asarray(fp["g"])
                                                       - np.array(et["g"]))
                                        / np.linalg.norm(et["g"]))),
           g=dict(exact=et["g"].tolist(), noevt=g_no.tolist(),
                  frozen=g_fr.tolist(), minus=et["g_minus"].tolist()),
           d=d.tolist())
with open(K.RES + "/fd_pinned.json", "w") as f:
    json.dump(out, f, indent=1)
print("wrote", K.RES + "/fd_pinned.json")
