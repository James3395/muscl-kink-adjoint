"""Step 2/3: the 2D training loop on the 64^2 structured Euler channel.

Operator: the same one analysed in Sec. 4.2 (supersonic inlet, zero-gradient
outlet, slip walls, minmod, Rusanov with the global constant lambda frozen at
its theta* value, so R(U,theta) depends on theta only through the inlet ghost).

Closure (scheme A): delta(y;theta) = th1 sin(2pi y) + th2 sin(4pi y)
                                  + th3 sin(2pi y)cos(2pi y) + th4 sin(6pi y),
theta* = (-0.45, 0, 0, 0).

Step 2: three theta0 at 12/18/24% of |theta*| must reach |R|_inf <= 1e-12 in
<= 10 s from a warm start at the theta* state.
Step 3: 15 Adam steps, exact one-sided IFT vs frozen limiter, with the metrics.

Usage: python3 jcp_exp6_64.py            # both steps
       python3 jcp_exp6_64.py --step2    # convergence test only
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

D2 = "/workspace/d1p_2d"
sys.path.insert(0, D2)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fvm2d as F                                             # noqa: E402
import e1                                                     # noqa: E402
import jcp_exp4_woodbury as W4                                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
GAMMA = F.GAMMA
NX = 64
DX = 1.0 / NX
LIM = "minmod"
THSTAR = np.array([-0.45, 0.0, 0.0, 0.0])
GAM = 1e-8
STEPS = 15


def delta_j(th, y):
    return (th[0] * jnp.sin(2 * jnp.pi * y) + th[1] * jnp.sin(4 * jnp.pi * y)
            + th[2] * jnp.sin(2 * jnp.pi * y) * jnp.cos(2 * jnp.pi * y)
            + th[3] * jnp.sin(6 * jnp.pi * y))


def inlet_j(th, ny=NX, M=2.0, p0=1.0):
    y = (jnp.arange(ny) + 0.5) / ny
    d = delta_j(th, y)
    rho = 1.4 * p0
    out = jnp.stack([jnp.full(ny, rho), rho * M * jnp.cos(d),
                     rho * M * jnp.sin(d),
                     jnp.full(ny, p0 / (GAMMA - 1.0) + 0.5 * rho * M * M)], axis=1)
    return out


def bc_of(th):
    return dict(left=inlet_j(jnp.asarray(th, dtype=jnp.float64)), right=None)


def lam_of(th):
    """The archived constant of this operator at theta*, frozen for every
    theta: lambda is a numerical dissipation parameter, not part of the
    closure, so it must not vary with theta (that would put dlambda/dtheta into
    the residual for no physical reason)."""
    p = os.path.join(D2, f"e1out/e1_{NX}_minmod_analysis.json")
    if os.path.exists(p):
        return float(json.load(open(p))["lam"])
    return 1.5 * 3.0


def R_of(U, th, lam):
    return F.residual_np(U, DX, DX, lam, LIM, bc_of(th))


DT = jax.jit(jax.jacfwd(R_of, 1))


def newton(U, th, lam, tol=1e-12, maxit=40, verbose=False):
    U = jnp.asarray(U, dtype=jnp.float64)
    for it in range(maxit):
        Rv = np.asarray(R_of(U, th, lam)).ravel()
        nr = float(np.abs(Rv).max())
        if nr < tol:
            break
        blk = F.jac_blocks_np(U, DX, DX, lam, LIM, bc_of(th))
        A = F.blocks_to_csr_np(blk, NX, NX).tocsc()
        del blk
        dU = spla.splu(A).solve(-Rv)
        a = 1.0
        for _ in range(16):
            Un = U + a * jnp.asarray(dU.reshape(U.shape))
            if np.all(np.isfinite(np.asarray(Un))) and \
                    float(np.abs(np.asarray(R_of(Un, th, lam))).max()) < nr:
                break
            a *= 0.5
        U = U + a * jnp.asarray(dU.reshape(U.shape))
        if verbose:
            print(f"    it {it} |R|={nr:.2e} a={a:g}", flush=True)
    return U, float(np.abs(np.asarray(R_of(U, th, lam))).max()), it + 1


def lts(U, th, lam, tol=1e-6, nmax=20000, cfl=0.4):
    """e1's explicit LTS, used only for the very first solve."""
    x = (np.arange(NX) + 0.5) / NX
    rho, u, v, p = (np.asarray(z) for z in e1.prim_np(np.asarray(U)))
    spd = np.sqrt(u * u + v * v) + np.sqrt(GAMMA * p / rho)
    dt = jnp.asarray(cfl * DX / (2.0 * spd))[..., None]
    R0 = float(jnp.linalg.norm(R_of(U, th, lam)))
    for n in range(nmax):
        k1 = R_of(U, th, lam)
        k2 = R_of(U + dt * k1, th, lam)
        k3 = R_of(U + 0.25 * dt * (k1 + k2), th, lam)
        U = U + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3)
        if n % 50 == 0 and float(jnp.linalg.norm(R_of(U, th, lam))) / R0 < tol:
            break
    return U


def census(U, th):
    rf = F.r_fields_np(U, bc_of(th))
    r = np.concatenate([np.asarray(rf[d]["r"]).ravel() for d in ("x", "y")])
    r = r[np.isfinite(r)]
    return dict(n_gt1_1e3=int((np.abs(r - 1) < 1e-3).sum()),
                n_gt1_1e8=int((np.abs(r - 1) < 1e-8).sum()),
                n_f0_1e3=int((np.abs(r) < 1e-3).sum()),
                n_f0_1e8=int((np.abs(r) < 1e-8).sum()),
                n_tot=int(r.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step2", action="store_true")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    t00 = time.perf_counter()
    lam = lam_of(THSTAR)
    # reference state at theta*
    t = time.perf_counter()
    fst = os.path.join(D2, "e1out/e1_64_minmod_state.npz")
    if os.path.exists(fst):
        U = jnp.asarray(np.load(fst)["U"])          # archived theta* state
    else:
        U = jnp.asarray(np.repeat(inlet_j(jnp.asarray(THSTAR))[None, :, :], NX, axis=0))
        U = lts(U, THSTAR, lam)
    U, res, nit = newton(U, THSTAR, lam, verbose=False)
    print(f"theta*: |R|={res:.2e} nit={nit} ({time.perf_counter() - t:.1f}s) "
          f"lam={lam:.3f}", flush=True)
    Ustar = U
    _x = (np.arange(NX) + 0.5) / NX
    bump = np.exp(-((_x - 0.45) ** 2) / 0.40 ** 2)[:, None] * np.ones((1, NX))
    Uobs = Ustar + 0.05 * jnp.asarray(bump)[:, :, None] * 1.0
    w = DX * DX

    out = dict(setup=dict(nx=NX, lim=LIM, lam=lam, theta_star=THSTAR.tolist(),
                          steps=STEPS, gam=GAM), ref=dict(res=res, nit=nit),
               step2=[], step3=[])
    # ---------------- step 2: convergence at three theta0 ------------------
    for frac in (0.12, 0.18, 0.24):
        sd = int(20261215 + round(frac * 100))
        rng = np.random.default_rng(sd)
        d = rng.standard_normal(4)
        d[0] = 0.0            # keep the sign of theta1 (the deflection)
        d /= np.linalg.norm(d)
        th0 = THSTAR + frac * np.linalg.norm(THSTAR) * d
        t = time.perf_counter()
        U0 = Ustar
        Us, r2, nit2 = newton(U0, th0, lam, maxit=40)
        wall = time.perf_counter() - t
        ok = r2 <= 1e-12 and wall <= 10.0
        print(f"  theta0 frac={frac}: |R|={r2:.2e} nit={nit2} wall={wall:.2f}s ok={ok}",
              flush=True)
        out["step2"].append(dict(frac=frac, seed=sd, theta0=th0.tolist(), res=r2,
                                 nit=nit2, wall=wall, ok=bool(ok)))

    if args.step2:
        out["t"] = time.perf_counter() - t00
        with open(os.path.join(RES, "jcp_exp6_64.json"), "w") as f:
            json.dump(out, f, indent=1)
        print("step2 only; wrote results/jcp_exp6_64.json")
        return

    # ---------------- step 3: 15 Adam steps, exact vs frozen ---------------
    def Jfun(U, th):
        return 0.5 * w * float(np.sum((np.asarray(U) - np.asarray(Uobs)) ** 2)) \
            + 0.5 * GAM * float(th @ th)

    def tangents(U, th):
        blk = F.jac_blocks_np(U, DX, DX, lam, LIM, bc_of(th))
        A = F.blocks_to_csr_np(blk, NX, NX).tocsc()
        del blk
        _, sx, sy = F.slopes_np(U, LIM, bc_of(th))
        Af = W4.jac_frozen(U, DX, DX, lam, LIM, bc_of(th), sx, sy).tocsc()
        G = np.asarray(DT(U, jnp.asarray(th, dtype=jnp.float64))).reshape(-1, 4)
        gJU = (w * (np.asarray(U) - np.asarray(Uobs))).ravel()
        lu = spla.splu(A)
        luf = spla.splu(Af)
        dUe = lu.solve(-G)
        dUf = luf.solve(-G)
        ge = dUe.T @ gJU + GAM * th
        gf = dUf.T @ gJU + GAM * th
        return ge, gf, dUe, dUf

    global LR0
    _th = THSTAR + 0.12 * np.linalg.norm(THSTAR) * np.array([0.0, 0.7, 0.5, -0.5]) / 0.995
    _U = newton(Ustar, _th, lam)[0]
    _g = tangents(_U, _th)[0]
    LR0 = 0.01 * np.linalg.norm(THSTAR) / max(np.linalg.norm(_g), 1e-300)
    print(f"  lr set from |g0|={np.linalg.norm(_g):.3e}: lr={LR0:.3e}", flush=True)
    for frac in (0.12, 0.18, 0.24):
        sd = int(20261215 + round(frac * 100))
        rng = np.random.default_rng(sd)
        d = rng.standard_normal(4)
        d[0] = 0.0
        d /= np.linalg.norm(d)
        th = THSTAR + frac * np.linalg.norm(THSTAR) * d
        rec = dict(frac=frac, seed=sd, theta0=th.tolist(), hist=[], modes={})
        for mode in ("exact", "frozen"):
            thm = np.array(th, float)
            m = np.zeros(4)
            v = np.zeros(4)
            Un = newton(Ustar, thm, lam)[0]
            hist = []
            for k in range(STEPS + 1):
                ge, gf, dUe, dUf = tangents(Un, thm)
                Rv = float(np.abs(np.asarray(R_of(Un, thm, lam))).max())
                hist.append(dict(step=k, theta=thm.tolist(), J=Jfun(Un, thm), res=Rv,
                                 cos=float(ge @ gf / max(np.linalg.norm(ge)
                                                         * np.linalg.norm(gf), 1e-300)),
                                 rel=float(np.linalg.norm(gf - ge)
                                           / max(np.linalg.norm(ge), 1e-300)),
                                 census=census(Un, thm)))
                if k == STEPS:
                    break
                g = ge if mode == "exact" else gf
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                thm = thm - LR0 * (m / (1 - 0.9 ** (k + 1))) / \
                    (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-30)
                Un, rr, nitn = newton(Un, thm, lam)
            rec["modes"][mode] = dict(theta=thm.tolist(), J0=hist[0]["J"],
                                      J=hist[-1]["J"],
                                      cos=[h["cos"] for h in hist],
                                      rel=[h["rel"] for h in hist],
                                      res=[h["res"] for h in hist],
                                      census=[h["census"] for h in hist])
            mm = rec["modes"][mode]
            print(f"  frac={frac} {mode:6s} J {mm['J0']:.3e}->{mm['J']:.3e} "
                  f"|R|max={max(mm['res']):.1e} cos_min={min(mm['cos']):.8f} "
                  f"rel=[{min(mm['rel']):.2e},{max(mm['rel']):.2e}]", flush=True)
        e, f = rec["modes"]["exact"], rec["modes"]["frozen"]
        rec["dJ"] = f["J"] - e["J"]
        rec["dJ_rel"] = rec["dJ"] / max(abs(e["J0"] - e["J"]), 1e-300)
        rec["cos_min"] = float(min(min(e["cos"]), min(f["cos"])))
        rec["rel_range"] = [float(min(min(e["rel"]), min(f["rel"]))),
                            float(max(max(e["rel"]), max(f["rel"])))]
        out["step3"].append(rec)

    out["t"] = time.perf_counter() - t00
    with open(os.path.join(RES, "jcp_exp6_64.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote results/jcp_exp6_64.json  ({out['t']:.1f}s)", flush=True)


LR0 = 1.0e-3        # overwritten from |g0| below

if __name__ == "__main__":
    main()
