"""P1 (2D): the same closure-and-differentiate test on a small 2D FVM case.

Steady scalar advection-diffusion with a limited MUSCL reconstruction:

    d/dx[ a(x;th) U ] - nu lap U = S(x,y,U;th)

on nx x ny cells over [0,1] x [0,0.5], y periodic, inflow U=1 on x=0 and a
zero-gradient outflow face at x=1.  Face values are reconstructed from the
cell-centred central gradient,

    U_f = U_P + phi_P grad_P . (x_f - x_P),

with the 2D Barth-Jespersen limiter

    phi_P = clip( min_{k in E,W,N,S} r_{Pk}, 0, 1 ),
    r_{Pk} = (U_k - U_P) / (grad_P . d_{Pk}).

theta in R^4 as in the 1D script: two face-flux basis functions and two
source basis functions (the source varies in x and y, so the solution is
genuinely two dimensional).

Gradients: exact (one-sided IFT), frozen (limiter frozen), and a central
finite difference for certification.  See closure_train.py for the 1D
counterpart and for the definition of the three tangents.

  python3 closure_train2d.py run --nx 32 --ny 16
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TAU = 1e-8


def build(nx=32, ny=16, pe=3.0, a=1.0, Uin=1.0, Ly=0.5, lim="bj"):
    h = 1.0 / nx
    hy = Ly / ny
    x = (np.arange(nx) + 0.5) * h
    y = (np.arange(ny) + 0.5) * hy
    nu = a * h / pe
    X, Y = np.meshgrid(x, y, indexing="ij")
    P = dict(nx=nx, ny=ny, h=h, hy=hy, a=a, Uin=Uin, nu=nu, Ly=Ly,
             x=X.ravel(), y=Y.ravel(), n=nx * ny, lim=lim)
    P["b1f"] = np.exp(-((X - 0.30) ** 2 / 0.15 ** 2 + (Y - 0.25) ** 2 / 0.18 ** 2)).ravel()
    P["b2f"] = np.exp(-((X - 0.70) ** 2 / 0.15 ** 2 + (Y - 0.25) ** 2 / 0.18 ** 2)).ravel()
    P["b3"] = np.exp(-((X - 0.50) ** 2 / 0.14 ** 2 + (Y - 0.25) ** 2 / 0.10 ** 2)).ravel()
    P["b4"] = np.exp(-((X - 0.85) ** 2 / 0.10 ** 2 + (Y - 0.25) ** 2 / 0.12 ** 2)).ravel()
    P["c"] = {k: jnp.asarray(P[k]) for k in ("b1f", "b2f", "b3", "b4")}
    return P


def make_fns(P):
    nx, ny, h, hy = P["nx"], P["ny"], P["h"], P["hy"]
    a, Uin, nu = P["a"], P["Uin"], P["nu"]
    c = P["c"]

    def pad(U):
        """(nx,ny) -> (nx+2,ny): inflow ghost below, zero-gradient ghost above."""
        return jnp.concatenate([jnp.full((1, ny), Uin), U,
                                U[-1:, :]], axis=0)

    def grads(U):
        Up = pad(U)
        gx = (Up[2:, :] - Up[:-2, :]) / (2.0 * h)
        gy = (jnp.roll(U, -1, axis=1) - jnp.roll(U, 1, axis=1)) / (2.0 * hy)
        return gx, gy

    def phi_fn(U):
        U = U.reshape(nx, ny)
        gx, gy = grads(U)
        dE = U[jnp.minimum(jnp.arange(nx) + 1, nx - 1), :]
        dW = U[jnp.maximum(jnp.arange(nx) - 1, 0), :]
        dN = jnp.roll(U, -1, axis=1)
        dS = jnp.roll(U, 1, axis=1)
        eps = 1e-10 * jnp.maximum(1.0, jnp.abs(U).max())

        def rat(dU, den):
            # a direction whose gradient projection vanishes carries no
            # information about the slope: it must not bind the limiter (the
            # sign of a round-off level denominator would otherwise select the
            # 0-floor on a transverse-invariant solution)
            ok = jnp.abs(den) > eps
            return jnp.where(ok, jnp.clip(jnp.where(ok, dU, 1.0) /
                                         jnp.where(ok, den, 1.0), -1e12, 1e12),
                             1e30)

        xf = jnp.arange(nx)[:, None]
        rE = jnp.where(xf < nx - 1, rat(dE - U, gx * h), 1e30)
        rW = jnp.where(xf > 0, rat(dW - U, -gx * h), 1e30)
        rN = rat(dN - U, gy * hy)
        rS = rat(dS - U, -gy * hy)
        r = jnp.stack([rE, rW, rN, rS])
        if P["lim"] == "vl":
            # van Leer  f(r) = 2r/(1+r): C1 at r=1 (no plateau), kink only at
            # r=0; f is increasing, so f(min_k r_k) = min_k f(r_k)
            rp = jnp.maximum(jnp.min(r, axis=0), 0.0)
            phi = 2.0 * rp / (1.0 + rp)
        else:
            phi = jnp.clip(jnp.min(r, axis=0), 0.0, 1.0)
        phi = phi.at[-1, :].set(1.0)
        return phi.ravel()
        return phi.ravel()

    def resid(U, phi, th):
        U = U.reshape(nx, ny)
        phi = phi.reshape(nx, ny)
        gx, gy = grads(U)
        af = a * (1.0 + th[0] * c["b1f"].reshape(nx, ny)
                  + th[1] * c["b2f"].reshape(nx, ny))
        # convective flux on the x faces: reconstructed from the owner, first
        # order on the outflow face
        Ue = U + 0.5 * phi * gx * h
        Fe = jnp.where((jnp.arange(nx) < nx - 1)[:, None], af * Ue, a * U)
        Fw = jnp.concatenate([jnp.full((1, ny), a * Uin), Fe[:-1, :]], axis=0)
        dFx = (Fe - Fw) / h
        lap = ((jnp.concatenate([U[1:, :], U[-1:, :]], 0)
                + jnp.concatenate([U[:1, :], U[:-1, :]], 0)
                + jnp.roll(U, -1, axis=1) + jnp.roll(U, 1, axis=1)
                - 4.0 * U) / h ** 2)
        S = (th[2] * c["b3"].reshape(nx, ny) + th[3] * c["b4"].reshape(nx, ny)) * U * U
        return (dFx - nu * lap + S).ravel()

    return phi_fn, resid


class Solver2:
    def __init__(self, P):
        self.P = P
        self.phi_fn, self.R = make_fns(P)
        self.jU = jax.jit(jax.jacfwd(self.R, 0))
        self.jP = jax.jit(jax.jacfwd(self.R, 1))
        self.jT = jax.jit(jax.jacfwd(self.R, 2))
        self.jF = jax.jit(jax.jacfwd(self.phi_fn, 0))
        self.rf = jax.jit(self.R)
        self.pf = jax.jit(self.phi_fn)

    def res(self, U, phi, th):
        return np.asarray(self.rf(jnp.asarray(U), jnp.asarray(phi),
                                  jnp.asarray(th)))

    def phi(self, U):
        return np.asarray(self.pf(jnp.asarray(U)))

    def mats(self, U, th):
        Uj = jnp.asarray(U)
        phi = self.pf(Uj)
        A0 = np.asarray(self.jU(Uj, phi, jnp.asarray(th)))
        AP = np.asarray(self.jP(Uj, phi, jnp.asarray(th)))
        D = np.asarray(self.jF(Uj))
        G = np.asarray(self.jT(Uj, phi, jnp.asarray(th)))
        return phi, A0, AP, D, G

    def newton(self, U, th, tol=1e-12, maxit=20):
        U = np.array(U, float)
        phi = self.phi(U)
        for it in range(maxit):
            phi = self.phi(U)
            Rv = self.res(U, phi, th)
            nr = float(np.abs(Rv).max())
            if nr < tol:
                break
            _, A0, AP, D, _ = self.mats(U, th)
            A = A0 + AP @ D
            dU = spla.spsolve(sp.csc_matrix(A), -Rv)
            lam = 1.0
            for _ in range(30):
                Un = U + lam * dU
                if np.all(np.isfinite(Un)) and \
                        np.abs(self.res(Un, self.phi(Un), th)).max() < nr:
                    break
                lam *= 0.5
            U = U + lam * dU
        phi = self.phi(U)
        return dict(U=U, phi=phi, res=float(np.abs(self.res(U, phi, th)).max()),
                    nit=it)

    def solve(self, th, U0=None, maxit=20):
        U = np.ones(self.P["n"]) if U0 is None else np.array(U0, float)
        sol = self.newton(U, th, maxit=maxit)
        if sol["res"] > 1e-4:            # warm start left the basin: restart
            alt = self.newton(np.ones(self.P["n"]), th, maxit=maxit)
            if alt["res"] < sol["res"]:
                sol = alt
        return sol


def objective(U, th, P, Uobs, gam):
    w = P["h"] * P["hy"]
    return 0.5 * w * float(np.sum((U - Uobs) ** 2)) + 0.5 * gam * float(th @ th)


def mask_exact(D, U, P):
    """Zero the rows of dphi/dU whose derivative is unbounded (a reconstruction
    denominator near zero); their dR/dphi is correspondingly negligible."""
    D = np.array(D)
    rm = np.abs(D).max(axis=1)
    D[rm > 1e6, :] = 0.0
    return D


def grads(S, th, U, Uobs, P, gam):
    phi, A0, AP, D, G = S.mats(U, th)
    w = mask_exact(D, U, P)
    A = A0 + AP @ w
    gJU = P["h"] * P["hy"] * (U - Uobs)
    dUe = spla.spsolve(sp.csc_matrix(A), -G)
    dUf = spla.spsolve(sp.csc_matrix(A0), -G)
    return (gJU @ dUe + gam * th, gJU @ dUf + gam * th, dUe, dUf,
            float(np.linalg.norm(AP @ w) / np.linalg.norm(A0)))


def fd_grad(S, th, Uobs, P, gam, h=1e-5, U0=None):
    g = np.zeros(4)
    for j in range(4):
        e = np.zeros(4)
        e[j] = h
        Up = S.solve(th + e, U0)["U"]
        Um = S.solve(th - e, U0)["U"]
        g[j] = (objective(Up, th + e, P, Uobs, gam)
                - objective(Um, th - e, P, Uobs, gam)) / (2 * h)
    return g


def adam(S, th0, Uobs, P, gam, mode, steps, lr, Uinit=None):
    th = np.array(th0, float)
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    Uprev = None if Uinit is None else np.array(Uinit, float)
    hist = []
    for k in range(steps + 1):
        sol = S.solve(th, Uprev)
        U = sol["U"]
        Uprev = U
        ge, gf, dUe, dUf, relK = grads(S, th, U, Uobs, P, gam)
        r = sol["phi"]
        hist.append(dict(step=k, theta=th.tolist(),
                         J=objective(U, th, P, Uobs, gam), res=sol["res"],
                         g_exact=ge.tolist(), g_frozen=gf.tolist(),
                         active=(r < 0.5).astype(int).tolist(),
                         dU_rel=float(np.linalg.norm(dUf - dUe)
                                      / max(np.linalg.norm(dUe), 1e-300)),
                         rel_K=relK))
        if k == steps:
            break
        gk = ge if mode == "exact" else gf
        m = 0.9 * m + 0.1 * gk
        v = 0.999 * v + 0.001 * gk * gk
        th = th - lr * (m / (1 - 0.9 ** (k + 1))) / \
            (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-8)
    return th, Uprev, hist


def cos(a, b):
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300))


def run(args):
    P = build(nx=args.nx, ny=args.ny, pe=args.pe, lim=args.lim)
    S = Solver2(P)
    thr = np.array(args.theta_ref)
    t0 = time.time()
    ref = S.solve(thr)
    Uobs = ref["U"]
    print(f"reference: |R|={ref['res']:.2e} nit={ref['nit']} "
          f"({time.time() - t0:.1f}s)  U in [{Uobs.min():.4f},{Uobs.max():.4f}]  "
          f"cells limited {int((ref['phi'] < 1 - 1e-6).sum())}/{P['n']}")
    out = dict(setup=dict(nx=args.nx, ny=args.ny, pe=args.pe, cells=P["n"],
                          steps=args.steps, lr=args.lr, gam=args.gam,
                          theta_ref=thr.tolist(), seeds=[20261215, 20261216,
                                                         20261217]),
               seeds=[])
    for sd in (20261215, 20261216, 20261217):
        rng = np.random.default_rng(sd)
        th0 = thr + 0.4 * rng.standard_normal(4)
        rec = dict(seed=sd, theta0=th0.tolist())
        for mode in ("exact", "frozen"):
            th_f, U_f, hist = adam(S, th0, Uobs, P, args.gam, mode,
                                   args.steps, args.lr, Uinit=ref["U"])
            cs = [cos(np.array(h["g_exact"]), np.array(h["g_frozen"]))
                  for h in hist]
            rl = [float(np.linalg.norm(np.array(h["g_frozen"])
                                       - np.array(h["g_exact"]))
                        / max(np.linalg.norm(np.array(h["g_exact"])), 1e-300))
                  for h in hist]
            sw = [0] + [int((np.array(hist[i]["active"], bool)
                             != np.array(hist[i - 1]["active"], bool)).sum())
                        for i in range(1, len(hist))]
            rec[mode] = dict(theta=th_f.tolist(), J=hist[-1]["J"],
                             J0=hist[0]["J"], cos=cs, rel=rl, switch=sw,
                             active=[int(np.sum(h["active"])) for h in hist],
                             rel_K=[h["rel_K"] for h in hist],
                             dU_rel=[h["dU_rel"] for h in hist],
                             J_hist=[h["J"] for h in hist],
                             g_exact=[h["g_exact"] for h in hist],
                             g_frozen=[h["g_frozen"] for h in hist])
            print(f"  seed {sd} {mode:6s} J0={hist[0]['J']:.3e} "
                  f"J={hist[-1]['J']:.3e} cos_min={min(cs):.7f} "
                  f"max_rel={max(rl):.2e} sw={sum(sw)}")
        rec["dJ"] = rec["frozen"]["J"] - rec["exact"]["J"]
        rec["dJ_rel"] = rec["dJ"] / max(abs(rec["exact"]["J0"]
                                            - rec["exact"]["J"]), 1e-300)
        rec["dtheta"] = float(np.linalg.norm(np.subtract(
            rec["frozen"]["theta"], rec["exact"]["theta"])))
        # per-seed certification: is the tangent valid at the final theta?
        th1 = np.array(rec["exact"]["theta"])
        s1 = S.solve(th1)
        ge1, gf1, _, _, _ = grads(S, th1, s1["U"], Uobs, P, args.gam)
        gfd1 = fd_grad(S, th1, Uobs, P, args.gam, U0=s1["U"])
        rec["fd_final"] = dict(
            res=s1["res"], phi_min=float(s1["phi"].min()),
            n_floor=int((s1["phi"] < 1e-6).sum()),
            rel_exact=float(np.linalg.norm(ge1 - gfd1) / np.linalg.norm(gfd1)),
            rel_frozen=float(np.linalg.norm(gf1 - gfd1) / np.linalg.norm(gfd1)))
        print(f"  seed {sd} FD at final theta: exact "
              f"{rec['fd_final']['rel_exact']:.2e} frozen "
              f"{rec['fd_final']['rel_frozen']:.2e} cells at phi=0 "
              f"{rec['fd_final']['n_floor']}")
        out["seeds"].append(rec)
    rng = np.random.default_rng(20261215)
    th0 = thr + 0.4 * rng.standard_normal(4)
    s0 = S.solve(th0, ref["U"])
    ge, gf, _, _, _ = grads(S, th0, s0["U"], Uobs, P, args.gam)
    gfd = fd_grad(S, th0, Uobs, P, args.gam, U0=s0["U"])
    th1 = np.array(out["seeds"][0]["exact"]["theta"])
    s1 = S.solve(th1)
    ge1, gf1, _, _, _ = grads(S, th1, s1["U"], Uobs, P, args.gam)
    gfd1 = fd_grad(S, th1, Uobs, P, args.gam, U0=s1["U"])
    out["fd"] = dict(rel0=dict(exact=float(np.linalg.norm(ge - gfd)
                                           / np.linalg.norm(gfd)),
                               frozen=float(np.linalg.norm(gf - gfd)
                                            / np.linalg.norm(gfd))),
                     rel1=dict(exact=float(np.linalg.norm(ge1 - gfd1)
                                           / np.linalg.norm(gfd1)),
                               frozen=float(np.linalg.norm(gf1 - gfd1)
                                            / np.linalg.norm(gfd1))),
                     gfd0=gfd.tolist(), g0=dict(exact=ge.tolist(),
                                                frozen=gf.tolist()))
    print("  FD rel.err theta0:", out["fd"]["rel0"], " theta1:",
          out["fd"]["rel1"])
    np.savez(os.path.join(RES, "solutions2d.npz"), x=P["x"], y=P["y"],
             Uref=Uobs, phi=ref["phi"].reshape(args.nx, args.ny))
    with open(os.path.join(RES, "summary2d.json"), "w") as f:
        json.dump(out, f)
    print(f"wall {time.time() - t0:.1f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run"])
    ap.add_argument("--nx", type=int, default=32)
    ap.add_argument("--ny", type=int, default=16)
    ap.add_argument("--pe", type=float, default=3.0)
    ap.add_argument("--lim", default="vl")
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--gam", type=float, default=1e-4)
    ap.add_argument("--theta-ref", type=float, nargs=4,
                    default=[0.5, 0.4, 0.8, 0.4])
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
