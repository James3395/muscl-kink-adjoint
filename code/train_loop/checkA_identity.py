"""Check A: is the archived rank-m identity (4.82e-14) reproducible, and where
does the 0.36 come from?

Re-implements e1.py's analyse chain line by line (select_events -> snap_events ->
Phi -> Wd -> jac_pair) and prints, for the same dA:

  nD          = ||dA||_F                       (e1's denominator, e1.py:666)
  relD_delta  = ||dA - sum_e Phi_e (x) W_e|| / nD   (e1.py:667)
  scale       = max|dA|                        (e1's *reported* scale, e1.py:683)
  rel_scale   = same numerator / scale         (the reading I used in jcp_supp.md)

and the same three numbers with the event table taken from the JSON instead of
re-selected.  Also prints the 2x2 comparison of the two Phi/W reconstructions.
"""
import json
import os
import sys

import numpy as np
import scipy.sparse as sp

import jax
import jax.numpy as jnp

D2 = "/workspace/d1p_2d"
sys.path.insert(0, D2)
import fvm2d as F                                             # noqa: E402
import e1                                                     # noqa: E402


def rank_sum_s(W, dA, Phi_):
    Sr, Sc, Sv = [], [], []
    for k in range(Phi_.shape[1]):
        nz = np.nonzero(Phi_[:, k])[0]
        cnz = np.nonzero(W[k])[0]
        if nz.size == 0 or cnz.size == 0:
            continue
        Sr.append(np.repeat(nz, cnz.size))
        Sc.append(np.tile(cnz, nz.size))
        Sv.append((Phi_[nz, k][:, None] * W[k][cnz][None, :]).ravel())
    return sp.csr_matrix((np.concatenate(Sv), (np.concatenate(Sr),
                                               np.concatenate(Sc))),
                         shape=dA.shape)


def build(nx, lim, evmode):
    an = json.load(open(os.path.join(D2, f"e1out/e1_{nx}_{lim}_analysis.json")))
    U0 = np.load(os.path.join(D2, f"e1out/e1_{nx}_{lim}_state.npz"))["U"]
    dx = dy = 1.0 / nx
    Uin = e1.inlet_state(nx, d0=0.45)
    bc = dict(left=jnp.asarray(Uin), right=None)
    e1.BCREF["left"] = Uin
    lam = an["lam"]
    if evmode == "json":
        ev_sel = an["events"]
    else:
        rf = e1.F.r_fields_np(jnp.asarray(U0), bc)
        pool = e1.event_list(rf, lim, 1e-2, True, nx, nx)
        ev_sel = e1.select_events(pool, 96)
    Us, pert, dmax = e1.snap_events(jnp.asarray(U0), ev_sel, nx, nx, niter=20)
    rf2 = F.r_fields_np(Us, bc)
    for e in ev_sel:
        d, i, j, c = e["dir"], e["i"], e["j"], e["comp"]
        e["a"] = float(rf2[d]["a"][i, j, c])
        e["b"] = float(rf2[d]["b"][i, j, c])
        e["r"] = float(rf2[d]["r"][i, j, c])
    U = jnp.asarray(Us)
    m = len(ev_sel)
    _, sxp, syp = F.slopes_np(U, lim, bc)
    Phi = np.zeros((4 * nx * nx, m))
    for k, e in enumerate(ev_sel):
        one = jnp.zeros_like(sxp).at[e["i"] + 1, e["j"] + 1, e["comp"]].set(1.0)
        g = ((lambda t: F.residual_np(U, dx, dy, lam, lim, bc, sx=sxp + t * one, sy=syp))
             if e["dir"] == "x" else
             (lambda t: F.residual_np(U, dx, dy, lam, lim, bc, sx=sxp, sy=syp + t * one)))
        Phi[:, k] = np.asarray(jax.jvp(g, (0.0,), (1.0,))[1]).reshape(-1)
    dlt = np.array([F.KINK_DELTA[(lim, e["type"])] for e in ev_sel])
    Wd = np.zeros((m, 4 * nx * nx))
    for k, e in enumerate(ev_sel):
        i, j, c, d = e["i"], e["j"], e["comp"], e["dir"]
        r = e["r"]
        sl = (((i, j), 1.0 + r), ((i - 1, j) if d == "x" else (i, j - 1), -1.0),
              ((i + 1, j) if d == "x" else (i, j + 1), -r)) if np.isfinite(r) else \
             (((i, j), 1.0), ((i - 1, j) if d == "x" else (i, j - 1), -1.0),
              ((i + 1, j) if d == "x" else (i, j + 1), 0.0))
        for (ci, cj), val in sl:
            Wd[k, 4 * (ci * nx + cj) + c] += dlt[k] * val
    keep = [k for k in range(m) if dlt[k] != 0.0]
    evD = [ev_sel[k] for k in keep]
    ovp = e1.build_ov(evD, nx, nx, "+", lim)
    ovm = e1.build_ov(evD, nx, nx, "-", lim)
    Ap = F.blocks_to_csr_np(F.jac_blocks_np(U, dx, dy, lam, lim, bc, ovp[0], ovp[1]),
                            nx, nx).tocsr()
    Am = F.blocks_to_csr_np(F.jac_blocks_np(U, dx, dy, lam, lim, bc, ovm[0], ovm[1]),
                            nx, nx).tocsr()
    return an, (Ap - Am).tocsr(), Phi[:, keep], Wd[keep], len(evD), len(keep), U


for evmode in ("select", "json"):
    for nx in (64,):
        an, dA, Phi, Wd, nD_, m, U = build(nx, "minmod", evmode)
        nD = np.linalg.norm(dA.data)
        Rk = rank_sum_s(Wd, dA, Phi)
        num = np.linalg.norm((dA - Rk).data)
        scale = float(np.abs(dA).max())
        prod = sp.csr_matrix(Phi) @ sp.csr_matrix(Wd)
        num2 = np.linalg.norm((dA - prod).data)
        print(f"[{evmode}] nx={nx} n_ev={nD_} m={m} ||dA||={nD:.4g} max|dA|={scale:.4g}")
        print(f"   rank_sum_s: num={num:.3e}  rel_to_||dA||={num / nD:.2e}  rel_to_scale={num / scale:.2e}")
        print(f"   sparse prod: num={num2:.3e}  rel_to_||dA||={num2 / nD:.2e}  rel_to_scale={num2 / scale:.2e}")
        print(f"   archived: fro_rel_delta={an['identity']['fro_rel_delta']:.2e} "
              f"general={an['identity']['fro_rel_general']:.2e} scale={an['identity']['scale']:.4g} "
              f"m={an['identity']['m']}")
