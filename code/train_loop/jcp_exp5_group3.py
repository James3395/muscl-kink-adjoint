"""Group-3 2D configuration: group 2 with displacement 0.15 and a theta homotopy.

Protocol is frozen in prereg_2d_group2.json before this script is run.  The
solver, the three tangents, the limiter handling and the Newton iteration are
closure_train2d.py's, unchanged; only

  * the closure parameterisation (4 interface-flux + 2 source terms instead of
    2+2), installed by replacing C.make_fns before Solver2 is constructed;
  * the objective (support = the 8 cells nearest the lower kink r=0, weight
    1/(dx*8));
  * the driver (25 steps, Adam + backtracking, three seeds),

differ from group 1.  If any seed fails c1/c2/c3 the group is discarded as a
whole; nothing is tuned afterwards.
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

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SEEDS = (20261215, 20261217, 20261218)
THR = np.array([0.5, 0.4, 0.8, 0.4, 0.3, 0.2])
NX, NY, PE, LIM = 24, 12, 3.0, "vl"
GAM = 1e-4
LR = 0.005
STEPS = 25


def build6(nx=NX, ny=NY, pe=PE, a=1.0, Uin=1.0, Ly=0.5, lim=LIM):
    P = C.build(nx=nx, ny=ny, pe=pe, a=a, Uin=Uin, Ly=Ly, lim=lim)
    X, Y = P["x"], P["y"]
    f = lambda xc: np.exp(-((X - xc) ** 2 / 0.15 ** 2 + (Y - 0.25) ** 2 / 0.18 ** 2))
    s = lambda xc: np.exp(-((X - xc) ** 2 / 0.14 ** 2 + (Y - 0.25) ** 2 / 0.10 ** 2))
    P["f1"], P["f2"], P["f3"], P["f4"] = f(0.25), f(0.45), f(0.65), f(0.85)
    P["s5"], P["s6"] = s(0.35), s(0.75)
    P["c"] = {k: jnp.asarray(P[k]) for k in ("f1", "f2", "f3", "f4", "s5", "s6")}
    return P


def make_fns6(P):
    """closure_train2d.make_fns with a 6-parameter closure."""
    nx, ny, h, hy = P["nx"], P["ny"], P["h"], P["hy"]
    a, Uin, nu = P["a"], P["Uin"], P["nu"]
    c = P["c"]

    def pad(U):
        return jnp.concatenate([jnp.full((1, ny), Uin), U, U[-1:, :]], axis=0)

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
            rp = jnp.maximum(jnp.min(r, axis=0), 0.0)
            phi = 2.0 * rp / (1.0 + rp)
        else:
            phi = jnp.clip(jnp.min(r, axis=0), 0.0, 1.0)
        phi = phi.at[-1, :].set(1.0)
        return phi.ravel()

    def resid(U, phi, th):
        U = U.reshape(nx, ny)
        phi = phi.reshape(nx, ny)
        gx, gy = grads(U)
        sh = lambda k: c[k].reshape(nx, ny)
        af = a * (1.0 + th[0] * sh("f1") + th[1] * sh("f2")
                  + th[2] * sh("f3") + th[3] * sh("f4"))
        Ue = U + 0.5 * phi * gx * h
        Fe = jnp.where((jnp.arange(nx) < nx - 1)[:, None], af * Ue, a * U)
        Fw = jnp.concatenate([jnp.full((1, ny), a * Uin), Fe[:-1, :]], axis=0)
        dFx = (Fe - Fw) / h
        lap = ((jnp.concatenate([U[1:, :], U[-1:, :]], 0)
                + jnp.concatenate([U[:1, :], U[:-1, :]], 0)
                + jnp.roll(U, -1, axis=1) + jnp.roll(U, 1, axis=1)
                - 4.0 * U) / h ** 2)
        S = (th[4] * sh("s5") + th[5] * sh("s6")) * U * U
        return (dFx - nu * lap + S).ravel()

    return phi_fn, resid


C.make_fns = make_fns6          # installed before Solver2 is built


def make_r_fn(P):
    nx, ny, h, hy = P["nx"], P["ny"], P["h"], P["hy"]

    @jax.jit
    def rmin(U):
        U = U.reshape(nx, ny)
        Up = jnp.concatenate([jnp.full((1, ny), P["Uin"]), U, U[-1:, :]], axis=0)
        gx = (Up[2:, :] - Up[:-2, :]) / (2.0 * h)
        gy = (jnp.roll(U, -1, axis=1) - jnp.roll(U, 1, axis=1)) / (2.0 * hy)
        dE = U[jnp.minimum(jnp.arange(nx) + 1, nx - 1), :]
        dW = U[jnp.maximum(jnp.arange(nx) - 1, 0), :]
        dN = jnp.roll(U, -1, axis=1)
        dS = jnp.roll(U, 1, axis=1)
        eps = 1e-10 * jnp.maximum(1.0, jnp.abs(U).max())

        def rat(dU, den):
            ok = jnp.abs(den) > eps
            return jnp.where(ok, jnp.where(ok, dU, 1.0) / jnp.where(ok, den, 1.0),
                             1e30)

        xf = jnp.arange(nx)[:, None]
        rE = jnp.where(xf < nx - 1, rat(dE - U, gx * h), 1e30)
        rW = jnp.where(xf > 0, rat(dW - U, -gx * h), 1e30)
        rN = rat(dN - U, gy * hy)
        rS = rat(dS - U, -gy * hy)
        return jnp.min(jnp.stack([rE, rW, rN, rS]), axis=0).ravel()

    return rmin


def census(r):
    r = np.asarray(r)
    return dict(n_gt1_1e3=int((np.abs(r - 1) < 1e-3).sum()),
                n_gt1_1e8=int((np.abs(r - 1) < 1e-8).sum()),
                n_f0_1e3=int((np.abs(r) < 1e-3).sum()),
                n_f0_1e8=int((np.abs(r) < 1e-8).sum()),
                n_active=int((r < 0.999999).sum()), rmed=float(np.median(r)))


def main():
    os.makedirs(RES, exist_ok=True)
    P = build6()
    S = C.Solver2(P)
    rmin = make_r_fn(P)
    t0 = time.perf_counter()
    ref = S.solve(THR, maxit=60)
    Uobs = ref["U"]
    assert ref["res"] <= 1e-10, f"reference |R|={ref['res']:.2e}"
    r_ref = np.asarray(rmin(jnp.asarray(Uobs)))
    # support: the 8 cells nearest the lower kink, fixed at theta_ref
    E = np.argsort(np.abs(r_ref))[:8]
    w = np.zeros(P["n"])
    w[E] = 1.0 / (P["h"] * 8)
    print(f"ref |R|={ref['res']:.2e} nit={ref['nit']}  support {E.tolist()} "
          f"|r| in [{np.abs(r_ref[E]).min():.3e},{np.abs(r_ref[E]).max():.3e}]",
          flush=True)

    def Jfun(U, th):
        return 0.5 * float(np.sum(w * (U - Uobs) ** 2)) + 0.5 * GAM * float(th @ th)

    def fd_grad(th, U0, h=1e-5):
        g = np.zeros(6)
        for j in range(6):
            e = np.zeros(6)
            e[j] = h
            Up = S.solve(th + e, U0, maxit=60)["U"]
            Um = S.solve(th - e, U0, maxit=60)["U"]
            g[j] = (Jfun(Up, th + e) - Jfun(Um, th - e)) / (2 * h)
        return g

    out = dict(setup=dict(nx=NX, ny=NY, pe=PE, lim=LIM, n_theta=6, steps=STEPS,
                          lr=LR, gam=GAM, theta_ref=THR.tolist(),
                          seeds=list(SEEDS), objective="localised, 8 cells, "
                          "w=1/(dx*8)", support=E.tolist(),
                          optimizer="Adam + backtracking (convergence and J)"),
               ref=dict(res=ref["res"], nit=ref["nit"]), seeds=[])

    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        u0 = 0.3 * rng.standard_normal(6)
        th0 = THR + 0.15 * u0 / np.linalg.norm(u0)
        rec = dict(seed=sd, theta0=th0.tolist(), modes={})
        # theta homotopy, part of the pre-registered protocol
        U_h = S.solve(np.zeros(6), maxit=60)
        hom = [dict(t=0.0, res=U_h["res"], nit=U_h["nit"])]
        for t in (0.25, 0.5, 0.75, 1.0):
            st = S.solve(t * th0, U_h["U"], maxit=60)
            hom.append(dict(t=t, res=st["res"], nit=st["nit"]))
            if st["res"] > 1e-12:
                break
            U_h = st
        rec["homotopy"] = hom
        print("  seed", sd, "homotopy", [(h["t"], f"{h['res']:.1e}") for h in hom],
              flush=True)
        Ustart = np.array(U_h["U"])
        for mode in ("exact", "frozen"):
            th = th0.copy()
            m = np.zeros(6)
            v = np.zeros(6)
            Uprev = np.array(Ustart)
            hist, a_hist, n_rej, n_acc = [], [], 0, 0
            for k in range(STEPS + 1):
                sol = S.solve(th, Uprev, maxit=60)
                U = sol["U"]
                ok = sol["res"] <= 1e-12
                ge, gf, dUe, dUf, relK = C.grads(S, th, U, Uobs, P, GAM)
                # C.grads weights the state part with h*hy; only the theta part
                # of the gradient is used by the optimiser, so replace it with
                # the localised one:
                if mode == "exact":
                    dU = dUe
                else:
                    dU = dUf
                g = w @ dU + GAM * th
                hist.append(dict(step=k, theta=th.tolist(), J=Jfun(U, th),
                                 res=sol["res"], ok=bool(ok),
                                 g=g.tolist(), cos=float(
                                     (w @ dUe) @ (w @ dUf)
                                     / max(np.linalg.norm(w @ dUe)
                                           * np.linalg.norm(w @ dUf), 1e-300)),
                                 rel=float(np.linalg.norm(w @ dUf - w @ dUe)
                                           / max(np.linalg.norm(w @ dUe), 1e-300)),
                                 census=census(np.asarray(rmin(jnp.asarray(U))))))
                if not ok:
                    print(f"   [dirty] {mode} step {k} |R|={sol['res']:.2e}", flush=True)
                if k == STEPS:
                    break
                mk = 0.9 * m + 0.1 * g
                vk = 0.999 * v + 0.001 * g * g
                step = LR * (mk / (1 - 0.9 ** (k + 1))) / \
                    (np.sqrt(vk / (1 - 0.999 ** (k + 1))) + 1e-8)
                a, acc, Un = 1.0, False, None
                while a >= 1.0 / 32 - 1e-15:
                    th_t = th - a * step
                    st = S.solve(th_t, U, maxit=60)
                    if st["res"] <= 1e-12 and Jfun(st["U"], th_t) <= Jfun(U, th):
                        th, Un, acc = th_t, st["U"], True
                        break
                    a *= 0.5
                a_hist.append(a if acc else 0.0)
                m, v = mk, vk
                if acc:
                    n_acc += 1
                    Uprev = Un
                else:
                    n_rej += 1
            # endpoint certification
            s1 = S.newton(np.array(Uprev), th, tol=1e-14, maxit=100)
            dUe = C.grads(S, th, s1["U"], Uobs, P, GAM)[2]
            dUf = C.grads(S, th, s1["U"], Uobs, P, GAM)[3]
            ge = w @ dUe + GAM * th
            gf = w @ dUf + GAM * th
            gfd = fd_grad(th, s1["U"])
            rec["modes"][mode] = dict(
                theta=th.tolist(), J0=hist[0]["J"], J=hist[-1]["J"],
                cos=[h["cos"] for h in hist], rel=[h["rel"] for h in hist],
                J_hist=[h["J"] for h in hist], res=[h["res"] for h in hist],
                ok=[h["ok"] for h in hist], census=[h["census"] for h in hist],
                a_hist=a_hist, n_rej=n_rej, accepted=n_acc,
                res_max=float(max(h["res"] for h in hist)),
                end=dict(res=s1["res"],
                         rel_exact=float(np.linalg.norm(ge - gfd) / np.linalg.norm(gfd)),
                         rel_frozen=float(np.linalg.norm(gf - gfd) / np.linalg.norm(gfd))))
            mm = rec["modes"][mode]
            print(f"  seed {sd} {mode:6s} J {mm['J0']:.3e}->{mm['J']:.3e} "
                  f"|R|max={mm['res_max']:.1e} acc={mm['accepted']}/{STEPS} "
                  f"rej={n_rej} cos_min={min(mm['cos']):.8f} "
                  f"rel=[{min(mm['rel']):.2e},{max(mm['rel']):.2e}] "
                  f"FD={mm['end']['rel_exact']:.2e}", flush=True)
        e, f = rec["modes"]["exact"], rec["modes"]["frozen"]
        rec["dJ"] = f["J"] - e["J"]
        rec["dJ_rel"] = rec["dJ"] / max(abs(e["J0"] - e["J"]), 1e-300)
        rec["cos_min"] = float(min(min(e["cos"]), min(f["cos"])))
        rec["rel_range"] = [float(min(min(e["rel"]), min(f["rel"]))),
                            float(max(max(e["rel"]), max(f["rel"])))]
        rec["accepted"] = int(min(e["accepted"], f["accepted"]))
        rec["res_max"] = float(max(e["res_max"], f["res_max"]))
        rec["res_max_homotopy"] = float(max(h["res"] for h in rec["homotopy"]))
        rec["res_max"] = max(rec["res_max"], rec["res_max_homotopy"])
        rec["fd_exact"] = float(e["end"]["rel_exact"])
        rec["c1"] = bool(rec["res_max"] <= 1e-12)
        rec["c2"] = bool(rec["accepted"] >= 20)
        rec["c3"] = bool(rec["fd_exact"] <= 1e-8)
        out["seeds"].append(rec)
        out["partial"] = True
        with open(os.path.join(RES, "jcp_exp5_group3.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"  -> partial dump after seed {sd}", flush=True)

    # excitation at each seed's exact endpoint
    for rec in out["seeds"]:
        th = np.array(rec["modes"]["exact"]["theta"])
        s1 = S.newton(np.array(ref["U"]), th, tol=1e-14, maxit=100)
        phi, A0, AP, D, G = S.mats(s1["U"], th)
        Dm = C.mask_exact(D, s1["U"], P)
        A = A0 + AP @ Dm
        lu = spla.splu(sp.csc_matrix(A))
        dUe = C.grads(S, th, s1["U"], Uobs, P, GAM)[2]
        act = phi < 1.0 - 1e-9
        nact = int(act.sum())

        def rate(dU):
            dphi = np.abs(Dm @ dU)
            return float((dphi > 1e-8).sum()) / max(nact, 1), float(
                np.median(dphi[act])) if nact else 0.0

        rc, medc = rate(dUe)
        sc = np.linalg.norm(dUe)
        rr, medr = [], []
        rng = np.random.default_rng(rec["seed"] + 2)
        for _ in range(20):
            vv = rng.standard_normal(A.shape[0])
            vv *= sc / np.linalg.norm(vv)
            r_, m_ = rate(lu.solve(vv))
            rr.append(r_)
            medr.append(m_)
        rec["exc"] = dict(n_active=nact, closure_rate=rc, closure_med=medc,
                          random_mean=float(np.mean(rr)), random_min=float(np.min(rr)),
                          random_max=float(np.max(rr)),
                          random_med=float(np.mean(medr)))
        print(f"  seed {rec['seed']} exc closure={100 * rc:.1f}% random="
              f"{100 * np.mean(rr):.1f}% med|dphi| {medc:.2e} vs {np.mean(medr):.2e}",
              flush=True)

    out["partial"] = False
    out["pass"] = bool(all(r["c1"] and r["c2"] and r["c3"] for r in out["seeds"]))
    out["t"] = time.perf_counter() - t0
    with open(os.path.join(RES, "jcp_exp5_group3.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"pass={out['pass']}  c1={[r['c1'] for r in out['seeds']]} "
          f"c2={[r['c2'] for r in out['seeds']]} c3={[r['c3'] for r in out['seeds']]} "
          f"{out['t']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
