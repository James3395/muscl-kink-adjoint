"""Step 1: is the group-2 theta0 hard because the discrete steady state does
not exist, or because plain Newton is not globalised?

SER-PTC:  (I/dt_k + A(U^k)) dU = -R(U^k),  dt_{k+1} = dt_k |R^{k-1}|/|R^k|,
dt_0 = a small CFL.  Two outcomes:
  PTC reaches 1e-12  -> a solution exists; Newton lacked globalisation.
  PTC stalls in a    -> no discrete steady state at that theta.
  jitter ring

Applies A = A0 + A_phi diag(mask) D, i.e. the same generalised Jacobian the
Newton uses, and the same residual.
"""
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import jax
import jax.numpy as jnp

import closure_train2d as C
import jcp_exp5_group2 as G2

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def ptc(S, th, U0=None, dt0=None, tol=1e-12, kmax=400, P=None):
    P = S.P if P is None else P
    n = P["n"]
    U = np.ones(n) if U0 is None else np.array(U0, float)
    if dt0 is None:
        dt0 = 0.1 * P["h"] / (2.0 * 1.5)
    dt = dt0
    hist, dts, nprev = [], [], None
    t0 = time.perf_counter()
    for k in range(kmax):
        phi = S.phi(U)
        Rv = S.res(U, phi, th)
        nr = float(np.abs(Rv).max())
        hist.append(nr)
        dts.append(dt)
        if nr < tol:
            break
        if nprev is not None and nr > 0:
            dt = float(np.clip(dt * nprev / nr, 1e-2 * dt0, 50.0 * dt0))
        nprev = nr
        _, A0, AP, D, _ = S.mats(U, th)
        w = C.mask_exact(D, U, P)
        A = A0 + AP @ w
        M = sp.csc_matrix(A + sp.identity(n, format="csr") / dt)
        dU = spla.spsolve(M, -Rv)
        if not np.all(np.isfinite(dU)):
            hist.append(np.inf)
            break
        U = U + dU
    return dict(U=U, hist=hist, dts=dts, k=len(hist) - 1,
                res=hist[-1], t=time.perf_counter() - t0)


def main():
    P = G2.build6()
    S = C.Solver2(P)
    out = dict(case="24x12, 6-parameter closure, localised objective",
               note="PTC verdict only; 24x12 is retired as a quantitative case",
               runs=[])
    for sd in (20261217, 20261218):
        rng = np.random.default_rng(sd)
        th0 = G2.THR + 0.3 * rng.standard_normal(6)
        print(f"seed {sd} theta0={np.round(th0, 3)}", flush=True)
        # what plain Newton does from the all-ones start
        s = S.solve(th0, maxit=60)
        print(f"  plain Newton: |R|={s['res']:.3e} nit={s['nit']}", flush=True)
        r = ptc(S, th0, P=P)
        print(f"  PTC: |R|={r['res']:.3e} in {r['k']} iterations, "
              f"dt {r['dts'][0]:.2e}->{r['dts'][-1]:.2e}, {r['t']:.1f}s", flush=True)
        # also from the state plain Newton stalls at (a different basin)
        r2 = ptc(S, th0, U0=s["U"], P=P)
        print(f"  PTC from the stalled state: |R|={r2['res']:.3e} in {r2['k']} it, {r2['t']:.1f}s",
              flush=True)
        out["runs"].append(dict(seed=sd, theta0=th0.tolist(),
                                newton=dict(res=s["res"], nit=s["nit"]),
                                ptc=dict(res=r["res"], k=r["k"], t=r["t"],
                                         dt0=r["dts"][0], dt_last=r["dts"][-1],
                                         hist=r["hist"][:400]),
                                ptc_from_stalled=dict(res=r2["res"], k=r2["k"], t=r2["t"],
                                                      hist=r2["hist"][:400])))
    with open(os.path.join(RES, "jcp_ptc.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote results/jcp_ptc.json")


if __name__ == "__main__":
    main()
