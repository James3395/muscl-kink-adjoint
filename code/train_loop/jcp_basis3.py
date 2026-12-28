"""Fixing the inlet-deflection basis: sin(2*pi*y)*cos(2*pi*y) == 0.5*sin(4*pi*y),
so the old 3rd column of dR/dtheta was proportional to the 2nd.  The 3rd basis
function is replaced by sin(3*pi*y) (zero at y=0,1; orthogonal to sin(2,4,6 pi y)).

theta* = (-0.45, 0, 0, 0) is kept; the training protocol is unchanged (18 damped
Adam steps, lr from |g0|, backtracking on J, three initial offsets 12/18/24%).

  python3 jcp_basis3.py            # rank check + training + excitation
"""
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import jax
import jax.numpy as jnp

import jcp_exp6_64 as M
import jcp_final64 as G

F, DX, NX, lam = M.F, M.DX, M.NX, G.lam
GAM, STEPS, THSTAR = M.GAM, 18, M.THSTAR
RES = M.RES


def basis_old(y):
    return [np.sin(2 * np.pi * y), np.sin(4 * np.pi * y),
            np.sin(2 * np.pi * y) * np.cos(2 * np.pi * y),
            np.sin(6 * np.pi * y)]


def basis_new(y):
    return [np.sin(2 * np.pi * y), np.sin(4 * np.pi * y),
            np.sin(3 * np.pi * y), np.sin(6 * np.pi * y)]


def delta_new(th, y):
    return (th[0] * jnp.sin(2 * jnp.pi * y) + th[1] * jnp.sin(4 * jnp.pi * y)
            + th[2] * jnp.sin(3 * jnp.pi * y) + th[3] * jnp.sin(6 * jnp.pi * y))


M.delta_j = delta_new            # inlet_j() looks delta_j up at trace time


def tangents(U, th):
    A = G.assemble(U, th)
    _, sx, sy = F.slopes_np(jnp.asarray(U), M.LIM, M.bc_of(th))
    Af = jac_frozen(jnp.asarray(U), DX, DX, lam, M.LIM, M.bc_of(th),
                    sx, sy).tocsc()
    Gt = np.asarray(M.DT(jnp.asarray(U), jnp.asarray(th, dtype=jnp.float64),
                         lam)).reshape(-1, 4)
    gJU = (w * (np.asarray(U) - Uobs)).ravel()
    dUe = spla.splu(A).solve(-Gt)
    dUf = spla.splu(Af).solve(-Gt)
    return dUe.T @ gJU + GAM * th, dUf.T @ gJU + GAM * th, dUe, Gt, A, Af


from jcp_exp4_woodbury import jac_frozen  # noqa: E402

_prev = os.path.join(RES, "jcp_basis3.json")
out = json.load(open(_prev)) if os.path.exists(_prev) else {}
_done = {s["frac"]: s for s in out.get("seeds", []) if "excite" in s}
t00 = time.perf_counter()
Ustar = jnp.asarray(np.load(os.path.join(
    M.D2, "e1out/e1_64_minmod_state.npz"))["U"])
Ustar, rs, ns = M.newton(Ustar, THSTAR, lam, tol=1e-11, maxit=10)
print(f"theta*: |R|={rs:.3e} nit={ns}", flush=True)

# ---------------- 1. rank of dR/dtheta ------------------------------------
Gm = np.asarray(M.DT(jnp.asarray(Ustar),
                     jnp.asarray(THSTAR, dtype=jnp.float64), lam)).reshape(-1, 4)
sv = np.linalg.svd(Gm, compute_uv=False)
Gold = np.column_stack([Gm[:, 0], Gm[:, 1], 0.5 * Gm[:, 1], Gm[:, 3]])
svo = np.linalg.svd(Gold, compute_uv=False)
print(f"rank(new basis): sigma={np.array2string(sv, precision=3)} "
      f"cond={sv[0]/sv[-1]:.3e}", flush=True)
print(f"rank(old basis, exact identity): sigma_min={svo[-1]:.3e} "
      f"cond={svo[0]/max(svo[-1],1e-300):.3e}", flush=True)
out["rank"] = dict(sigma_new=sv.tolist(), cond_new=float(sv[0] / sv[-1]),
                   sigma_old=svo.tolist(),
                   cond_old=float(svo[0] / max(svo[-1], 1e-300)),
                   note="old 3rd basis == 0.5 * 2nd identically")

_x = (np.arange(NX) + 0.5) / NX
bump = np.exp(-((_x - 0.45) ** 2) / 0.40 ** 2)[:, None] * np.ones((1, NX))
Uobs = np.asarray(Ustar) + 0.05 * bump[:, :, None] * 1.0
w = DX * DX

# ---------------- 2. training ---------------------------------------------
th0 = THSTAR + 0.12 * np.linalg.norm(THSTAR) * np.array([0.0, 0.7, 0.5, -0.5]) / 0.995
U0, _ = G.solve2(np.asarray(Ustar), th0, verbose=False)
lr = 0.01 * np.linalg.norm(THSTAR) / max(np.linalg.norm(tangents(U0, th0)[0]), 1e-300)
print(f"lr={lr:.3e}", flush=True)
out["lr"] = lr
seeds = [ _done[f] for f in (0.12, 0.18, 0.24) if f in _done ]
for frac in [f for f in (0.12, 0.18, 0.24) if f not in _done]:
    sd = int(20261215 + round(frac * 100))
    rng = np.random.default_rng(sd)
    d = rng.standard_normal(4)
    d[0] = 0.0
    d /= np.linalg.norm(d)
    th_init = THSTAR + frac * np.linalg.norm(THSTAR) * d
    rec = dict(frac=frac, seed=sd, dir=d.tolist(), modes={}, nrej=0)
    for mode in ("exact", "frozen"):
        th = np.array(th_init, float)
        U, rr = G.solve2(np.asarray(Ustar), th, verbose=False)
        U = np.asarray(U)
        m_ = np.zeros(4)
        v_ = np.zeros(4)
        Jcur = G.Jfun(U, th, Uobs, w)
        J0 = Jcur
        hist = [dict(step=0, J=J0, res=rr["res"], a=1.0)]
        for k in range(1, STEPS + 1):
            ge, gf, dUe, _, _, _ = tangents(U, th)
            g = ge if mode == "exact" else gf
            m_ = 0.9 * m_ + 0.1 * g
            v_ = 0.999 * v_ + 0.001 * g * g
            step = lr * (m_ / (1 - 0.9 ** k)) / (np.sqrt(v_ / (1 - 0.999 ** k))
                                                 + 1e-12)
            a = 1.0
            Jn, Un, rn, cand = Jcur, U, rr, th
            for _ in range(8):
                thn = th - a * step
                Ut, rt = G.solve2(U, thn, verbose=False)
                Jt = G.Jfun(Ut, thn, Uobs, w)
                if Jt < Jcur:
                    Jn, Un, rn, cand = Jt, Ut, rt, thn
                    break
                a *= 0.5
            acc = Jn < Jcur
            if acc:
                th, U, Jcur, rr = cand, Un, Jn, rn
            else:
                rec["nrej"] += 1
            hist.append(dict(step=k, J=Jcur, res=rr["res"], a=a if acc else 0.0,
                             cos=float(ge @ gf / (np.linalg.norm(ge)
                                                  * np.linalg.norm(gf))),
                             rel=float(np.linalg.norm(ge - gf)
                                       / max(np.linalg.norm(ge), 1e-300))))
            if k % 3 == 0:
                print(f"  {frac:.2f} {mode} {k:2d} J={Jcur:.4e} |R|={rr['res']:.1e} "
                      f"cos={hist[-1]['cos']:.6f} rel={hist[-1]['rel']:.3f} "
                      f"a={hist[-1]['a']:.3g}", flush=True)
        rec["modes"][mode] = dict(hist=hist, J_end=Jcur, dJ=Jcur - J0,
                                  res_end=hist[-1]["res"])
        if mode == "exact":
            rec["census"] = M.census(U, th)
            rec["U"] = np.asarray(U).tolist()
            rec["theta_end"] = th.tolist()
    seeds.append(rec)
    seeds.sort(key=lambda z: z["frac"])
    out["seeds"] = seeds
    json.dump(out, open(os.path.join(RES, "jcp_basis3.json"), "w"), indent=1)
    e, f = rec["modes"]["exact"], rec["modes"]["frozen"]
    print(f"  seed {sd}: |dJ|/drop={abs(f['J_end']-e['J_end'])/abs(e['dJ']):.3e} "
          f"nrej={rec['nrej']} census={rec['census']}", flush=True)

# ---------------- 3. excitation of the limiter block -----------------------
rng = np.random.default_rng(20261219)
for rec in seeds:
    if "excite" in rec or "U" not in rec:
        continue
    U = np.asarray(rec["U"])
    th = np.array(rec["theta_end"])
    _, _, _, Gt, A, Af = tangents(U, th)
    nA = float(abs(A).sum(axis=1).max())
    res_ = []
    for k in range(4):
        v = -Gt[:, k]
        dU = spla.spsolve(A, v)
        res_.append(float(np.linalg.norm((A - Af) @ dU) / np.linalg.norm(A @ dU)))
    rr_ = []
    for _ in range(8):
        v = rng.standard_normal(Gt.shape[0])
        dU = spla.spsolve(A, v)
        rr_.append(float(np.linalg.norm((A - Af) @ dU) / np.linalg.norm(A @ dU)))
    rec["excite"] = dict(param=res_, param_med=float(np.median(res_)),
                         rand=rr_, rand_med=float(np.median(rr_)),
                         anorm=nA)
    print(f"  seed {rec['seed']} excite param {100*min(res_):.2f}-{100*max(res_):.1f}% "
          f"med {100*np.median(res_):.1f}% | rand med {100*np.median(rr_):.1f}%",
          flush=True)
for rec in seeds:
    rec.pop("U", None)
out["t"] = time.perf_counter() - t00
json.dump(out, open(os.path.join(RES, "jcp_basis3.json"), "w"), indent=1)
print(f"wrote results/jcp_basis3.json ({out['t']:.0f}s)", flush=True)
