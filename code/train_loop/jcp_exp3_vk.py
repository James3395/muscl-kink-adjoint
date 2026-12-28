"""JCP supp, experiment 3 (P1): Venkatakrishnan vs Barth-Jespersen on the
unstructured annulus (good mesh).

There is no unstructured exact/frozen gradient path in this code base, so this
is a forward-only diagnostic, as allowed by the protocol: steady state,
residual reduction, kappa_2(A), shock overshoot, fraction of faces with a
negative reconstruction weight.

Venkatakrishnan is implemented as a K-smoothing of the minmod-type limiter in
ratio form,

    phi_K(r) = [ (1+K) r + 2 r^2 ] / [ (1+K) + 2 r^2 ],   clipped to [0,1],

which is the ratio form of Venkatakrishnan (1993) with eps^2 = K (the paper
writes eps^2 = (K h)^3 in the Delta-variable form).  K -> 0 gives the smooth
van Albada-type limiter, K -> infinity the unlimited scheme; K = 0.3 is close
to the BJ behaviour, K = 5 is nearly unlimited.  `_pick_phi` and `phis` are
patched at run time; the archived module is not modified.

  python3 jcp_exp3_vk.py
"""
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
sys.path.insert(0, HERE)

import fvm2d_unstr as F                                       # noqa: E402
import eta_sensitivity as ES                                  # noqa: E402

F.ghosts = ES._GHOSTS0

_ORIG_PICK = F._pick_phi
_ORIG_PHIS = F.phis


def _vk(x, K):
    """phi_K from the van Leer-type phi (invert r, re-limit)."""
    # phi_vl = 2r/(1+r)  ->  r = phi/(2-phi)
    r = x / jnp.maximum(2.0 - x, 1e-300)
    num = (1.0 + K) * r + 2.0 * r * r
    den = (1.0 + K) + 2.0 * r * r
    return jnp.clip(num / den, 0.0, 1.0)


def _pick_phi(lim, phi_bj, phi_g, phi_sm, phi_vl, ncmp):
    if isinstance(lim, str) and lim.startswith("vk"):
        return _vk(phi_vl, float(lim[2:]))
    return _ORIG_PICK(lim, phi_bj, phi_g, phi_sm, phi_vl, ncmp)


def _phis(L, lim):
    if isinstance(lim, str) and lim.startswith("vk"):
        gm = L["gm"]
        rmin = np.nanmin(np.where(gm[..., None], L["r"], np.inf), axis=1)
        rp = np.where(np.isfinite(rmin), np.maximum(rmin, 0.0), 0.0)
        x = 2.0 * rp / (1.0 + rp)
        K = float(lim[2:])
        r = x / np.maximum(2.0 - x, 1e-300)
        phi = np.clip(((1.0 + K) * r + 2 * r * r) / ((1.0 + K) + 2 * r * r), 0.0, 1.0)
        return np.repeat(phi[:, None], L["r"].shape[-1], axis=1)
    return _ORIG_PHIS(L, lim)


F._pick_phi = _pick_phi
F.phis = _phis


def newton(U, J, lam, lim, tol=1e-10, maxit=40, verbose=True):
    U = jnp.asarray(U, dtype=jnp.float64)
    hist = []
    for it in range(maxit):
        R = np.asarray(F.residual(U, J, lam, lim)).ravel()
        nr = float(np.linalg.norm(R))
        hist.append(nr)
        if verbose:
            print(f"    it {it:2d}  |R|={nr:.4e}", flush=True)
        if nr < tol:
            break
        A = F.jacobian(U, J, lam, lim)
        A = sp.csc_matrix(A) if not sp.issparse(A) else A.tocsc()
        dU = spla.spsolve(A, -R)
        a = 1.0
        for _ in range(20):
            Ut = U + a * jnp.asarray(dU.reshape(U.shape))
            if np.all(np.isfinite(np.asarray(Ut))) and \
                    float(np.linalg.norm(np.asarray(F.residual(Ut, J, lam, lim)))) < nr:
                break
            a *= 0.5
        U = U + a * jnp.asarray(dU.reshape(U.shape))
    return U, hist


def metrics(U, J, M, lam, lim, R0):
    R = np.asarray(F.residual(U, J, lam, lim)).ravel()
    A = F.jacobian(U, J, lam, lim)
    A = sp.csr_matrix(A) if not sp.issparse(A) else A.tocsr()
    # sigma_max and sigma_min by A^T A power / inverse iteration (e1 method)
    n = A.shape[0]
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n)
    x /= np.linalg.norm(x)
    for _ in range(60):
        y = A.T @ (A @ x)
        ny = np.linalg.norm(y)
        x = y / max(ny, 1e-300)
    smax = float(np.sqrt(ny))
    lu = spla.splu(A.tocsc())
    luT = spla.splu(A.T.tocsc())
    y = rng.standard_normal(n)
    y /= np.linalg.norm(y)
    ny = 1.0
    for _ in range(60):
        z = luT.solve(lu.solve(y))
        ny = np.linalg.norm(z)
        if not np.isfinite(ny) or ny == 0:
            break
        y = z / ny
    smin = float(1.0 / np.sqrt(ny)) if ny > 0 else 0.0
    rho = np.asarray(F.prim(U)[0])
    p = np.asarray(F.prim(U)[3])
    W = F.face_weights(U, J, M, lim)
    neg = np.concatenate([np.asarray(W["L"]["wneg"]).ravel(),
                          np.asarray(W["R"]["wneg"]).ravel()])
    wmin = float(min(np.asarray(W["L"]["wmin"]).min(),
                     np.asarray(W["R"]["wmin"]).min()))
    return dict(R=float(np.linalg.norm(R)), R_rel=float(np.linalg.norm(R) / R0),
                nnz=int(A.nnz), smax=smax, smin=smin,
                cond2=smax / smin if smin > 0 else float("inf"),
                rho_max=float(rho.max()), rho_min=float(rho.min()),
                rho_med=float(np.median(rho)),
                p_min=float(p.min()), p_max=float(p.max()),
                rho_overshoot=float(rho.max() / np.median(rho) - 1.0),
                neg_w_frac=float(neg.mean()), w_min=wmin)


def main():
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    M, J, U, lam, an = ES.load_e2("orth_bj")[:5]
    U = jnp.asarray(U)
    R0 = float(np.linalg.norm(np.asarray(F.residual(U, J, lam, "bj"))))
    out = dict(case="annulus orth_bj", nc=int(M["nc"]), lam=lam, R0=R0,
               baseline=dict(lim="bj", R_rel=float(an["identity"].get("R_rel", np.nan))
                             if isinstance(an["identity"], dict) else np.nan),
               notes="forward only: no unstructured exact/frozen IFT path exists",
               runs=[])
    base = metrics(U, J, M, lam, "bj", R0)
    base["lim"] = "bj"
    out["runs"].append(base)
    print("bj", json.dumps(base, default=float), flush=True)
    for K in (0.3, 5.0):
        lim = f"vk{K:g}"
        t0 = time.perf_counter()
        print(f"  solving {lim}", flush=True)
        Us, hist = newton(U, J, lam, lim)
        m = metrics(Us, J, M, lam, lim, R0)
        m["lim"] = lim
        m["newton_hist"] = hist
        m["t"] = time.perf_counter() - t0
        out["runs"].append(m)
        print(lim, json.dumps(m, default=float), flush=True)
        np.savez_compressed(os.path.join(HERE, "results", f"e3_annulus_{lim}.npz"),
                            U=np.asarray(Us))
    with open(os.path.join(HERE, "results", "jcp_exp3.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("wrote results/jcp_exp3.json")


if __name__ == "__main__":
    main()
