"""JCP experiment 3 (forward-only): Venkatakrishnan vs BJ on the annulus.

The archived unstructured Jacobian fails a directional finite-difference check
(relative error 0.99) and there is no unstructured exact/frozen gradient path,
so this is forward-only, as the protocol allows.  Steady state by SSP-RK4 with a
single global pseudo-time step (no Jacobian, no linear solve), started from the
archived BJ state.

Venkatakrishnan is the ratio-form K-smoothing used in jcp_exp3_vk.py:
    phi_K(r) = [(1+K) r + 2 r^2] / [(1+K) + 2 r^2],  clipped to [0,1].
"""
import json
import os
import sys
import time

import numpy as np
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
D2 = "/workspace/d1p_2d"
sys.path.insert(0, D2)
sys.path.insert(0, HERE)
import fvm2d_unstr as F                                        # noqa: E402
import eta_sensitivity as ES                                   # noqa: E402

F.ghosts = ES._GHOSTS0


def vk_phi(phi_vl, K):
    r = phi_vl / jnp.maximum(2.0 - phi_vl, 1e-300)
    return jnp.clip(((1.0 + K) * r + 2 * r * r) / ((1.0 + K) + 2 * r * r), 0.0, 1.0)


_ORIG = F._pick_phi


def _pick(lim, a, b, c, d, n):
    if isinstance(lim, str) and lim.startswith("vk"):
        return vk_phi(d, float(lim[2:]))
    return _ORIG(lim, a, b, c, d, n)


F._pick_phi = _pick

_OP = F.phis


def _phis(L, lim):
    if isinstance(lim, str) and lim.startswith("vk"):
        K = float(lim[2:])
        gm = L["gm"]
        rmin = np.nanmin(np.where(gm[..., None], L["r"], np.inf), axis=1)
        rp = np.where(np.isfinite(rmin), np.maximum(rmin, 0.0), 0.0)
        x = 2 * rp / (1 + rp)
        r = x / np.maximum(2 - x, 1e-300)
        phi = np.clip(((1 + K) * r + 2 * r * r) / ((1 + K) + 2 * r * r), 0, 1)
        return phi
    return _OP(L, lim)


F.phis = _phis

M, J, U0, lam, an = ES.load_e2("orth_bj")[:5]
U0 = jnp.asarray(U0, dtype=jnp.float64)


def R(U, lim):
    return np.asarray(F.residual(U, J, lam, lim))


def metrics(U, lim, R0):
    rho = np.asarray(F.prim(U)[0])
    p = np.asarray(F.prim(U)[3])
    W = F.face_weights(U, J, M, lim)
    neg = np.concatenate([np.asarray(W["L"]["wneg"]).ravel(),
                          np.asarray(W["R"]["wneg"]).ravel()])
    r = float(np.linalg.norm(R(U, lim)))
    return dict(lim=lim, R=r, R_rel=r / R0, rho_max=float(rho.max()),
                rho_min=float(rho.min()), p_min=float(p.min()), p_max=float(p.max()),
                rho_over_med=float(rho.max() / np.median(rho) - 1),
                neg_w_frac=float(neg.mean()),
                w_min=float(min(np.asarray(W["L"]["wmin"]).min(),
                                np.asarray(W["R"]["wmin"]).min())))


def lts(U, lim, tol, nmax=700, cfl=1.0):
    vol = np.asarray(J["vol"])
    fa = np.asarray(J["fa"])
    u, v, c = (np.asarray(z) for z in (F.prim(U)[1], F.prim(U)[2],
                                       np.sqrt(1.4 * np.asarray(F.prim(U)[3])
                                               / np.asarray(F.prim(U)[0]))))
    dt = cfl * vol.min() / (2.0 * fa.max() * float((np.abs(u) + np.abs(v) + c).max()))
    R0 = float(np.linalg.norm(R(U, lim)))
    hist = []
    for n in range(nmax):
        k1 = R(U, lim)
        k2 = R(U + 0.5 * dt * jnp.asarray(k1), lim)
        k3 = R(U + 0.5 * dt * jnp.asarray(k2), lim)
        k4 = R(U + dt * jnp.asarray(k3), lim)
        U = U + dt / 6.0 * jnp.asarray(k1 + 2 * k2 + 2 * k3 + k4)
        if n % 100 == 0:
            rn = float(np.linalg.norm(R(U, lim)) / R0)
            hist.append([n, rn])
            if rn < tol:
                break
    return U, hist, dt


def main():
    out = dict(case="annulus orth_bj", lts="SSP-RK4, one global dt, no Jacobian",
               note=("forward only: the archived unstructured Jacobian fails a "
                     "directional FD check (rel 0.99) and there is no "
                     "exact/frozen gradient path"),
               runs=[])
    R0 = float(np.linalg.norm(R(U0, "bj")))
    out["R0"] = R0
    print("R0", R0, flush=True)
    out["runs"].append(metrics(U0, "bj", R0))
    print("bj", out["runs"][-1], flush=True)
    for K in (0.3, 5.0):
        lim = f"vk{K:g}"
        t0 = time.perf_counter()
        U, hist, dt = lts(U0, lim, 1e-6)
        m = metrics(U, lim, R0)
        m["lts_hist"] = hist[::max(1, len(hist) // 8)] + [hist[-1]]
        m["dt"] = dt
        m["t"] = time.perf_counter() - t0
        out["runs"].append(m)
        print(lim, {k: v for k, v in m.items() if k != "lts_hist"}, flush=True)
        np.savez_compressed(os.path.join(HERE, "results", f"e3_annulus_{lim}.npz"),
                            U=np.asarray(U))
    with open(os.path.join(HERE, "results", "jcp_exp3.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print("wrote results/jcp_exp3.json")


if __name__ == "__main__":
    main()
