"""Receipt for four questions: metric definitions, per-mode rejections, FD
provenance, wall-row components.  Writes results/jcp_basis3_receipt.json."""
import json
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import jax.numpy as jnp

import jcp_basis3 as B          # patches M.delta_j to the sin(3 pi y) basis
import jcp_exp6_64 as M
import jcp_final64 as G

F, DX, NX, lam, GAM = B.F, B.DX, B.NX, B.lam, B.GAM
RES = M.RES
out = {}

# ---- 4. wall-row components ---------------------------------------------
d3 = json.load(open(os.path.join(RES, "jcp_basis3.json")))
rec = [s for s in d3["seeds"] if s["frac"] == 0.12][0]
th_end = np.array(rec["theta_end"])
Ustar = jnp.asarray(np.load(os.path.join(
    M.D2, "e1out/e1_64_minmod_state.npz"))["U"])
U, rr = G.solve2(np.asarray(Ustar), th_end, verbose=False)
U = np.asarray(U)
rf = F.r_fields_np(jnp.asarray(U), M.bc_of(th_end))
ry = np.asarray(rf["y"]["r"])
rows = []
for c in range(4):
    col = np.abs(ry[:, 0, c])
    rows.append(dict(comp=c, n_lt1e8=int((col < 1e-8).sum()),
                     max_abs=float(col.max()), med=float(np.median(col))))
out["wall_row"] = dict(comps=rows, j=0, note="state order (rho, rho u, rho v, rho E)")
print("wall row:", rows, flush=True)

# ---- 3. FD certification under the NEW basis ----------------------------
_x = (np.arange(NX) + 0.5) / NX
bump = np.exp(-((_x - 0.45) ** 2) / 0.40 ** 2)[:, None] * np.ones((1, NX))
Uobs = np.asarray(Ustar) + 0.05 * bump[:, :, None] * 1.0
w = DX * DX
cen = {}
for s in (1e-4, 1e-5, 1e-6, 1e-7):
    c = G.cert(U, th_end, Uobs, w, s=s)
    cen[f"{s:.0e}"] = dict(rel=c["rel"], rel_max=c["rel_max"],
                           rel_dir=c["rel_dir"])
    print(f"  cert s={s:.0e} rel_max={c['rel_max']:.3e} rel_dir={c['rel_dir']:.3e}",
          flush=True)
out["cert_new_basis"] = cen

# ---- 1. two metrics on the same state -----------------------------------
_, _, _, Gt, A, Af = B.tangents(U, th_end)
v0 = -Gt[:, 0]
dUe = spla.spsolve(A, v0)
dUf = spla.spsolve(Af, v0)
out["metric_demo"] = dict(
    v_norm=float(np.linalg.norm(v0)), Ainv_v=float(np.linalg.norm(dUe)),
    residual_fraction=float(np.linalg.norm((A - Af) @ dUe)
                            / np.linalg.norm(A @ dUe)),
    state_sens=float(np.linalg.norm(dUf - dUe) / np.linalg.norm(dUe)))
print("metric demo:", out["metric_demo"], flush=True)

sens_p, sens_r, frac_p, frac_r = [], [], [], []
for k in range(4):
    v = -Gt[:, k]
    a, b = spla.spsolve(A, v), spla.spsolve(Af, v)
    sens_p.append(float(np.linalg.norm(b - a) / np.linalg.norm(a)))
    frac_p.append(float(np.linalg.norm((A - Af) @ a) / np.linalg.norm(A @ a)))
rng = np.random.default_rng(20261219)
for _ in range(8):
    v = rng.standard_normal(Gt.shape[0])
    a, b = spla.spsolve(A, v), spla.spsolve(Af, v)
    sens_r.append(float(np.linalg.norm(b - a) / np.linalg.norm(a)))
    frac_r.append(float(np.linalg.norm((A - Af) @ a) / np.linalg.norm(A @ a)))
out["metrics"] = dict(param_sens=sens_p, param_sens_med=float(np.median(sens_p)),
                      rand_sens=sens_r, rand_sens_med=float(np.median(sens_r)),
                      param_frac=frac_p, rand_frac=frac_r)
print(f"  state sensitivity: param {100*min(sens_p):.2f}-{100*max(sens_p):.2f}% "
      f"med {100*np.median(sens_p):.2f}% | rand "
      f"{100*min(sens_r):.2f}-{100*max(sens_r):.2f}% med "
      f"{100*np.median(sens_r):.2f}%", flush=True)

# ---- 2. per-mode rejections --------------------------------------------
rej = {}
for s in d3["seeds"]:
    rej[str(s["frac"])] = {m: int(sum(1 for x in s["modes"][m]["hist"][1:]
                                      if x["a"] == 0))
                           for m in ("exact", "frozen")}
out["rej_per_mode"] = rej
print("rej per mode:", rej, flush=True)

json.dump(out, open(os.path.join(RES, "jcp_basis3_receipt.json"), "w"), indent=1)
print("wrote results/jcp_basis3_receipt.json", flush=True)
