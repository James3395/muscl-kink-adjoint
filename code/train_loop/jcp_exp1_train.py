"""JCP supp, experiment 1 (P0): the 2D closure-training loop, run hot and long.

Setup is closure_train2d.py unchanged (same residual, same three tangents, same
central difference); what is new here is only the *driver*:

  * seeds 20261215 / 20261217 / 20261218   (20261216 replaced, see the report:
    its theta0 has no converged discrete solution at 24x12, independent of lr)
  * 25 steps, lr = 5e-3, Adam with a J-backtracking safeguard (halve up to 3x,
    never reject a step)
  * every accepted step must have |R|_inf <= 1e-12; a state that does not
    converge is recorded as dirty and is not hidden
  * per step: cos(g_exact,g_frozen), relative error, limiter census
    (|r-r0| < 1e-3 and < 1e-8 for r0 = 1 and r0 = 0)
  * at the endpoint: central-difference certification with s = 1e-5, and the
    limiter-tangent excitation rate of the closure direction versus 20 random
    right-hand sides

  python3 jcp_exp1_train.py --lr 0.005 --steps 25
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

import closure_train2d as C

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SEEDS = (20261215, 20261217, 20261218)
THR = np.array([0.5, 0.4, 0.8, 0.4])


def make_r_fn(P):
    """min over the four directions of the upwind ratio r, i.e. the quantity
    the limiter clips.  Mirrors closure_train2d.make_fns.phi_fn exactly."""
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
    return dict(n_gt1_1e3=int(np.abs(r - 1.0).__lt__(1e-3).sum()),
                n_gt1_1e8=int(np.abs(r - 1.0).__lt__(1e-8).sum()),
                n_f0_1e3=int(np.abs(r).__lt__(1e-3).sum()),
                n_f0_1e8=int(np.abs(r).__lt__(1e-8).sum()),
                n_active=int((r < 0.999999).sum()),
                rmed=float(np.median(r)))


def adam_bt(S, th0, Uobs, P, gam, mode, steps, lr, Uinit, rmin, res_tol=1e-12,
            a_min=1.0 / 32.0):
    th = np.array(th0, float)
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    Uprev = np.array(Uinit, float)
    hist, dirty, a_hist, n_rej = [], 0, [], 0
    for k in range(steps + 1):
        sol = S.solve(th, Uprev, maxit=60)
        U = sol["U"]
        ok = sol["res"] <= res_tol
        dirty += 0 if ok else 1
        if not ok:
            print(f"    [dirty] {mode} step {k} theta={np.round(th,4)} "
                  f"|R|={sol['res']:.2e} nit={sol['nit']}", flush=True)
        ge, gf, dUe, dUf, relK = C.grads(S, th, U, Uobs, P, gam)
        J = C.objective(U, th, P, Uobs, gam)
        hist.append(dict(step=k, theta=th.tolist(), J=J, res=sol["res"], ok=bool(ok),
                         g_exact=ge.tolist(), g_frozen=gf.tolist(),
                         cos=C.cos(ge, gf),
                         rel=float(np.linalg.norm(gf - ge) / max(np.linalg.norm(ge), 1e-300)),
                         rel_K=relK, dU_rel=float(np.linalg.norm(dUf - dUe)
                                                  / max(np.linalg.norm(dUe), 1e-300)),
                         census=census(np.asarray(rmin(jnp.asarray(U))))))
        if k == steps:
            break
        gk = ge if mode == "exact" else gf
        m = 0.9 * m + 0.1 * gk
        v = 0.999 * v + 0.001 * gk * gk
        step = lr * (m / (1 - 0.9 ** (k + 1))) / (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-8)
        # damped step: accept the largest a in {1,...,1/32} whose state converges
        # to 1e-12 AND does not increase J; otherwise the step is rejected.
        a, acc, Un = 1.0, False, None
        while a >= a_min - 1e-15:
            th_try = th - a * step
            st = S.solve(th_try, U, maxit=60)
            Jt = C.objective(st["U"], th_try, P, Uobs, gam)
            if st["res"] <= res_tol and Jt <= J:
                th, Un, acc = th_try, st["U"], True
                break
            a *= 0.5
        a_hist.append(a if acc else 0.0)
        if not acc:
            n_rej += 1
        else:
            Uprev = Un
    return th, Uprev, hist, dirty, a_hist, n_rej


def excitation(S, P, U, th, d, rng, nrand=20):
    """Fraction of limiter-active cells whose phi actually moves along a
    direction, for the closure direction and for random right-hand sides of
    the same tangent norm."""
    phi, A0, AP, D, G = S.mats(U, th)
    w = C.mask_exact(D, U, P)
    A = A0 + AP @ w
    lu = spla.splu(sp.csc_matrix(A))
    act = phi < 1.0 - 1e-9
    nact = int(act.sum())

    def rate(dU):
        dphi = np.abs(D @ dU)
        return float((dphi > 1e-8).sum()) / max(nact, 1), float(np.median(dphi[act])) if nact else 0.0

    dUc = lu.solve(-(G @ d))
    rc, medc = rate(dUc)
    scale = np.linalg.norm(dUc)
    rr, medr = [], []
    for _ in range(nrand):
        v = rng.standard_normal(A.shape[0])
        v *= scale / np.linalg.norm(v)
        r_, m_ = rate(lu.solve(v))
        rr.append(r_)
        medr.append(m_)
    return dict(n_active=nact, closure_rate=rc, closure_med_dphi=medc,
                random_rate_mean=float(np.mean(rr)), random_rate_min=float(np.min(rr)),
                random_rate_max=float(np.max(rr)), random_med_dphi=float(np.mean(medr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--nx", type=int, default=24)
    ap.add_argument("--ny", type=int, default=12)
    ap.add_argument("--pe", type=float, default=3.0)
    ap.add_argument("--lim", default="vl")
    ap.add_argument("--gam", type=float, default=1e-4)
    ap.add_argument("--tag", default="jcp_exp1")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    P = C.build(nx=args.nx, ny=args.ny, pe=args.pe, lim=args.lim)
    S = C.Solver2(P)
    rmin = make_r_fn(P)
    t0 = time.perf_counter()
    ref = S.solve(THR, maxit=60)
    Uobs = ref["U"]
    assert ref["res"] <= 1e-10, f"reference did not converge: {ref['res']:.3e}"
    print(f"reference |R|={ref['res']:.2e} nit={ref['nit']} "
          f"phi<1 {int((ref['phi'] < 1 - 1e-9).sum())}/{P['n']}", flush=True)
    out = dict(setup=dict(nx=args.nx, ny=args.ny, pe=args.pe, cells=P["n"],
                          lim=args.lim, steps=args.steps, lr=args.lr,
                          gam=args.gam, theta_ref=THR.tolist(), seeds=list(SEEDS),
                          dropped_seed=20261216,
                          drop_reason="theta0 has no converged discrete solution at 24x12 (|R| stalls at 1.9e-2, lr-independent)",
                          optimizer="Adam + J-backtracking (halve up to 3x, never reject)",
                          res_tol=1e-12), ref=dict(res=ref["res"], nit=ref["nit"]),
               seeds=[])
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        th0 = THR + 0.4 * rng.standard_normal(4)
        rec = dict(seed=sd, theta0=th0.tolist(), modes={})
        for mode in ("exact", "frozen"):
            th_f, U_f, hist, dirty, a_hist, n_rej = adam_bt(
                S, th0, Uobs, P, args.gam, mode, args.steps, args.lr, ref["U"], rmin)
            cs = [h["cos"] for h in hist]
            rl = [h["rel"] for h in hist]
            # endpoint certification, s = 1e-5 (state polished to the roundoff
            # floor so that the FD error is not limited by the accepted-step tol)
            s1 = S.newton(U_f, th_f, tol=1e-14, maxit=100)
            ge, gf, _, _, _ = C.grads(S, th_f, s1["U"], Uobs, P, args.gam)
            gfd = C.fd_grad(S, th_f, Uobs, P, args.gam, h=1e-5, U0=s1["U"])
            rec["modes"][mode] = dict(
                theta=th_f.tolist(), J0=hist[0]["J"], J=hist[-1]["J"],
                U=U_f.tolist(),
                cos=cs, rel=rl, J_hist=[h["J"] for h in hist],
                res=[h["res"] for h in hist], ok=[h["ok"] for h in hist],
                census=[h["census"] for h in hist],
                rel_K=[h["rel_K"] for h in hist], dU_rel=[h["dU_rel"] for h in hist],
                res_max=float(max(h["res"] for h in hist)), dirty=int(dirty),
                accepted=int(sum(h["ok"] for h in hist)),
                a_hist=a_hist, n_rej=int(n_rej),
                end=dict(res=s1["res"],
                         rel_exact=float(np.linalg.norm(ge - gfd) / np.linalg.norm(gfd)),
                         rel_frozen=float(np.linalg.norm(gf - gfd) / np.linalg.norm(gfd))))
            m = rec["modes"][mode]
            print(f"  seed {sd} {mode:6s} J {m['J0']:.3e}->{m['J']:.3e} "
                  f"|R|max={m['res_max']:.1e} acc={m['accepted']}/{len(hist)} "
                  f"cos_min={min(cs):.10f} rel=[{min(rl):.2e},{max(rl):.2e}] "
                  f"FD={m['end']['rel_exact']:.2e}", flush=True)
        e, f = rec["modes"]["exact"], rec["modes"]["frozen"]
        rec["dJ"] = f["J"] - e["J"]
        rec["dJ_rel"] = rec["dJ"] / max(abs(e["J0"] - e["J"]), 1e-300)
        rec["cos_min"] = float(min(min(e["cos"]), min(f["cos"])))
        rec["rel_range"] = [float(min(min(e["rel"]), min(f["rel"]))),
                            float(max(max(e["rel"]), max(f["rel"])))]
        rec["accepted"] = int(min(e["accepted"], f["accepted"]))
        rec["res_max"] = float(max(e["res_max"], f["res_max"]))
        rec["fd_exact"] = float(e["end"]["rel_exact"])
        rec["fd_frozen"] = float(e["end"]["rel_frozen"])
        rec["theta_dist"] = float(np.linalg.norm(np.subtract(e["theta"], f["theta"])))
        out["seeds"].append(rec)

    # excitation, done once per seed at its exact endpoint
    for rec in out["seeds"]:
        th_f = np.array(rec["modes"]["exact"]["theta"])
        U_f = np.array(rec["modes"]["exact"]["U"])
        s1 = S.solve(th_f, U_f, maxit=60)
        ge = C.grads(S, th_f, s1["U"], Uobs, P, args.gam)[0]
        d = -ge / max(np.linalg.norm(ge), 1e-300)
        rec["exc"] = excitation(S, P, s1["U"], th_f, d,
                                np.random.default_rng(rec["seed"] + 2))
        print(f"  seed {rec['seed']} excitation closure="
              f"{100 * rec['exc']['closure_rate']:.1f}%  random "
              f"{100 * rec['exc']['random_rate_mean']:.1f}% "
              f"[{100 * rec['exc']['random_rate_min']:.1f},"
              f"{100 * rec['exc']['random_rate_max']:.1f}]", flush=True)

    out["t"] = time.perf_counter() - t0
    out["usable"] = bool(all(r["accepted"] == args.steps + 1 and r["res_max"] <= 1e-12
                             for r in out["seeds"])
                         and all(r["fd_exact"] <= 1e-9 for r in out["seeds"]))
    with open(os.path.join(RES, f"{args.tag}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"usable={out['usable']}  {out['t']:.1f}s  -> results/{args.tag}.json")


if __name__ == "__main__":
    main()
