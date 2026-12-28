"""JCP supp, experiment 4 (P1): naive vs Woodbury for the event-gradient solves.

A = A0 + Phi W   (rank m, the event decomposition verified in experiments 2/3
and in the archived identity check).  Both paths produce X = A^{-1} Phi.

  naive    : assemble A (full Jacobian, limiter included), LU(A), solve m RHS;
             assemble A0 (frozen slopes), LU(A0), solve m RHS.
  Woodbury : one LU(A0); Z = A0^{-1} Phi (m solves); X = Z - Z (I + W Z)^{-1} W Z,
             with an m x m dense solve.  No LU of A.

Staged wall clock, speedup, and the relative difference of the two X (and of
the predicted decrease) as the consistency check.

  python3 jcp_exp4_woodbury.py --nx 64
  python3 jcp_exp4_woodbury.py --nx 256
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import jax
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
D2 = "/workspace/d1p_2d"
sys.path.insert(0, D2)
import fvm2d as F                                             # noqa: E402
import e1                                                     # noqa: E402


def jac_frozen(U, dx, dy, lam, lim, bc, sx, sy):
    """dR/dU at frozen slopes (no dphi/dU): the smooth part A0."""
    nx, ny, _ = U.shape
    seeds, K, ncol = F.seeds_for_np(nx, ny)

    def jv(Uj):
        f = lambda q: F.residual_np(q, dx, dy, lam, lim, bc, sx=sx, sy=sy)
        return jax.vmap(lambda v: jax.jvp(f, (Uj,), (v,))[1])(seeds)

    out = np.asarray(jax.jit(jv)(jnp.asarray(U))).reshape(ncol, 4, nx, ny, 4)
    blocks = {}
    for comp in range(4):
        A = np.ascontiguousarray(np.transpose(out[:, comp], (1, 2, 0, 3)))
        for dxo in range(-2, 3):
            si = slice(max(0, -dxo), nx - max(0, dxo))
            ri = slice(max(0, dxo), nx + min(0, dxo))
            for dyo in range(-2, 3):
                sj = slice(max(0, -dyo), ny - max(0, dyo))
                rj = slice(max(0, dyo), ny + min(0, dyo))
                sub = np.take_along_axis(A[ri, rj], K[si, sj][..., None, None],
                                         axis=2)[..., 0, :]
                b = np.zeros((nx, ny, 4))
                b[si, sj, :] = sub
                blocks[(dxo, dyo, comp)] = b
    return F.blocks_to_csr_np(blocks, nx, ny)


def build_case(nx, lim="minmod", lam=None, mmax=96):
    """Archived state -> (Phi, W, events) with the archived event list."""
    an = json.load(open(os.path.join(D2, f"e1out/e1_{nx}_{lim}_analysis.json")))
    lam = an["lam"] if lam is None else lam
    U0 = np.load(os.path.join(D2, f"e1out/e1_{nx}_{lim}_state.npz"))["U"]
    dy = dx = 1.0 / nx
    Uin = e1.inlet_state(nx, d0=0.45)
    bc = dict(left=jnp.asarray(Uin), right=None)
    bcrf = dict(left=jnp.asarray(Uin), right=None)
    e1.BCREF["left"] = Uin
    ev = an["events"]
    U = jnp.asarray(U0)
    Us, pert, dmax = e1.snap_events(U, ev, nx, nx, niter=20)
    rf2 = F.r_fields_np(Us, bcrf)
    for e in ev:
        d, i, j, c = e["dir"], e["i"], e["j"], e["comp"]
        e["a"] = float(rf2[d]["a"][i, j, c])
        e["b"] = float(rf2[d]["b"][i, j, c])
        e["r"] = float(rf2[d]["r"][i, j, c])
    U = jnp.asarray(Us)
    m = len(ev)
    _, sxp, syp = F.slopes_np(U, lim, bc)
    Phi = np.zeros((4 * nx * nx, m))
    for k, e in enumerate(ev):
        one = jnp.zeros_like(sxp).at[e["i"] + 1, e["j"] + 1, e["comp"]].set(1.0)
        if e["dir"] == "x":
            g = lambda t: F.residual_np(U, dx, dy, lam, lim, bc,
                                        sx=sxp + t * one, sy=syp)
        else:
            g = lambda t: F.residual_np(U, dx, dy, lam, lim, bc,
                                        sx=sxp, sy=syp + t * one)
        Phi[:, k] = np.asarray(jax.jvp(g, (0.0,), (1.0,))[1]).reshape(-1)
    dlt = np.array([F.KINK_DELTA[(lim, e["type"])] for e in ev])
    W = np.zeros((m, 4 * nx * nx))
    for k, e in enumerate(ev):
        i, j, c, d = e["i"], e["j"], e["comp"], e["dir"]
        r = e["r"]
        if np.isfinite(r):
            sl = (((i, j), 1.0 + r),
                  ((i - 1, j) if d == "x" else (i, j - 1), -1.0),
                  ((i + 1, j) if d == "x" else (i, j + 1), -r))
        else:
            sl = (((i, j), 1.0),
                  ((i - 1, j) if d == "x" else (i, j - 1), -1.0),
                  ((i + 1, j) if d == "x" else (i, j + 1), 0.0))
        for (ci, cj), val in sl:
            W[k, 4 * (ci * nx + cj) + c] += dlt[k] * val
    keep = [k for k in range(m) if dlt[k] != 0.0]
    return (U, Phi[:, keep], W[keep], sxp, syp, dx, dy, bc, lim, an, pert,
            [ev[k] for k in keep])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=64)
    ap.add_argument("--lim", default="minmod")
    args = ap.parse_args()
    nx = args.nx
    an0 = json.load(open(os.path.join(D2, f"e1out/e1_{nx}_{args.lim}_analysis.json")))
    lam = an0["lam"]
    U, Phi, W, sxp, syp, dx, dy, bc, lim, an, pert, ev = build_case(nx, args.lim, lam=lam)
    n, m = Phi.shape[0], Phi.shape[1]
    print(f"{nx}^2: n={n} m={m} snap_pert={pert:.1e}", flush=True)
    ovp = e1.build_ov(ev, nx, nx, "+", lim)
    ovm = e1.build_ov(ev, nx, nx, "-", lim)

    out = dict(case=f"structured {nx}^2 {lim}", n=int(n), m=int(m),
               lam=lam, snap_pert=float(pert))

    # ---------------- naive: assemble Ap (plus branch), LU, m solves --------
    st = {}
    t = time.perf_counter()
    A = F.blocks_to_csr_np(F.jac_blocks_np(U, dx, dy, lam, lim, bc,
                                           ovp[0], ovp[1]), nx, nx).tocsc()
    st["assemble_A"] = time.perf_counter() - t
    t = time.perf_counter()
    luA = spla.splu(A)
    st["lu_A"] = time.perf_counter() - t
    t = time.perf_counter()
    Xn = luA.solve(Phi)
    st["solve_A"] = time.perf_counter() - t
    del luA

    # ---------------- Woodbury: assemble Am, one LU, m solves --------------
    stw = {}
    t = time.perf_counter()
    Am = F.blocks_to_csr_np(F.jac_blocks_np(U, dx, dy, lam, lim, bc,
                                            ovm[0], ovm[1]), nx, nx).tocsc()
    stw["assemble_Am"] = time.perf_counter() - t
    t = time.perf_counter()
    lu = spla.splu(Am)
    stw["lu_Am"] = time.perf_counter() - t
    t = time.perf_counter()
    Z = lu.solve(Phi)
    stw["solve_m_rhs"] = time.perf_counter() - t
    t = time.perf_counter()
    M = np.eye(m) + W @ Z
    C = np.linalg.solve(M, W @ Z)
    Xw = Z - Z @ C
    stw["dense_mxm"] = time.perf_counter() - t

    # identity: A = Am + Phi W  (the archived fro_rel_delta check)
    A_fact = (Am.tocsr() + sp.csr_matrix(Phi) @ sp.csr_matrix(W)).tocsc()
    dA_rel = float(np.linalg.norm((A - A_fact).data)
                   / np.linalg.norm(A.data))
    t_naive, t_wood = sum(st.values()), sum(stw.values())
    dX = float(np.linalg.norm(Xw - Xn) / np.linalg.norm(Xn))
    g_n = Phi.T @ Xn
    g_w = Phi.T @ Xw
    dJ_rel = float(np.linalg.norm(g_w - g_n) / np.linalg.norm(g_n))
    out.update(naive=st, naive_total=t_naive, woodbury=stw,
               woodbury_total=t_wood, speedup=t_naive / t_wood,
               identity_rel=dA_rel, X_rel_diff=dX, dJ_rel_diff=dJ_rel,
               nnz_A=int(A.nnz), nnz_Am=int(Am.nnz),
               nnz_phiw=int(A_fact.nnz - Am.nnz))
    try:
        out["rss_mb"] = float(open("/proc/self/status").read().split("VmHWM:")[1]
                              .split("\n")[0].strip().split()[0]) / 1024.0
    except Exception:
        out["rss_mb"] = float("nan")
    print(json.dumps(out, indent=1, default=float), flush=True)
    with open(os.path.join(HERE, "results", f"jcp_exp4_{nx}.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"speedup {t_naive / t_wood:.2f}x  |dX|/|X|={dX:.2e}  dJ_rel={dJ_rel:.2e} "
          f"identity={dA_rel:.1e}", flush=True)


if __name__ == "__main__":
    main()
