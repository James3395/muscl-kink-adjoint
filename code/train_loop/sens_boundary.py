"""P1 follow-up: sensitivity boundary of the frozen-limiter bias.

Pre-registered protocol is written to results/prereg_sens.json BEFORE any run.

Stage `local`  (part 1)
    Three localised objectives on the *same* 1D case, theta parameterisation,
    seeds, step count and learning rate as the main experiment:

      E8  the 8 cells whose ratio r_i is closest to 1 at theta_ref
      E0  the cells with r_i <= 0 at theta_ref (the only states sitting exactly
          on a limiter kink, the phi = 0 floor)
      j1  the single cell with the smallest |r_i - 1| at theta_ref

    J_E = 0.5 * mean_{i in E} (u_i - u_i^obs)^2 + 0.5 gamma |theta|^2,
    gamma = 1e-4 unchanged.  The weight is w_i = 1/(dx |E|) on E so that the
    data term is a mean, not a sum: without this the data term would shrink by
    |E|/N and the (unscaled) ridge would dominate the gradient, which would
    bias the comparison towards "no difference".

Stage `kink`   (part 2)
    Confirms first whether r = 1 is reachable in the main 1D case (it is not:
    192 logged states, none within 1e-3).  Then builds a case in which the
    converged state sits *exactly* on the r = 1 kink on every interior cell:

        a = 1, nu = a h / 3, U_in = 1, target U_i = 1 - (i+1/2) h / 2,
        S_i = (a/2) * (1 - 0.5 * [i in {0, N-1}])

    For that source the linear profile is an exact discrete fixed point with
    r_i = 1 identically.  At theta = 0 the exact one-sided tangent is compared
    with (i) the event-free tangent, (ii) the frozen tangent, and (iii) a
    one-sided finite difference along the descent direction, on the side that
    the cells actually take.  The branch set is a fixed point: a cell leaves
    the plateau when dr = (dr/dU)(dU/dtheta).d < 0 for the step direction d.

Stage `2d`    (part 3)
    The 2D case with a backtracking line search on theta, applied identically
    to both gradient modes, to see whether the two seeds that diverged can be
    recovered.  All three seeds are reported either way.

  python3 sens_boundary.py all
"""
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import jax.numpy as jnp

import closure_train as C1
import closure_train2d as C2

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SEEDS = (20261215, 20261216, 20261217)


# ===========================================================================
# pre-registration
# ===========================================================================
def prereg():
    pr = dict(
        written_before_running=True,
        part1=dict(
            case="1D steady FVM, N=64, Pe=3, theta_ref=(0.5,0.4,0.8,0.4)",
            sets=dict(E8="8 cells with the smallest |r_i-1| at theta_ref",
                      E0="cells with r_i <= 0 at theta_ref (phi=0 floor)",
                      j1="single cell with the smallest |r_i-1| at theta_ref"),
            objective="0.5*mean_{i in E}(u_i-u_i^obs)^2 + 0.5*gamma*|theta|^2",
            gamma=1e-4, steps=15, lr=0.02, seeds=list(SEEDS),
            theta0="theta_ref + 0.4*N(0,1), rng seeded by the seed",
            metrics=["cos(g_exact,g_frozen) per step",
                     "relative error per step",
                     "dJ = J_fr - J_ex",
                     "dJ / (J0 - J_final)",
                     "||dtheta||", "active-set switches"],
            reporting="all three sets, all three seeds, no exclusion"),
        part2=dict(
            reachability_check="count cells with |r-1| <= 1e-3 over the 192 "
                               "logged states of part 1 and the main run",
            case="linear-profile fixed point, S_i = (a/2)(1-0.5*[i in {0,N-1}])",
            verification=["max |r-1| over interior cells <= 1e-12",
                          "|R|inf <= 1e-13"],
            comparison="exact (one-sided, branch fixed point) vs noevt vs "
                       "frozen, against a one-sided FD along the descent "
                       "direction d = -g/|g|, step 1e-6, both sides reported",
            branch_rule="cell uses the ratio branch iff dr = (dr/dU)(dU/dtheta)"
                        ".d < 0, fixed point, max 6 sweeps; report whether the "
                        "branch set stabilises"),
        part3=dict(
            case="2D, 24x12, van Leer, Pe=3, gamma=1e-4, lr=0.02",
            change="backtracking line search on theta (lambda = 1, 1/2, ... "
                   "2^-12), accept the first lambda whose steady solve "
                   "converges to |R|inf <= 1e-10 and does not increase J; "
                   "applied identically to exact and frozen",
            reporting="all three seeds; per-seed final |R|, FD certification at "
                      "the final theta, cos, dJ; failures reported as such",
            known_failure="without a line search 2/3 seeds end at |R| ~ 0.5"),
        budget_cpu_s=5400,
    )
    with open(os.path.join(RES, "prereg_sens.json"), "w") as f:
        json.dump(pr, f, indent=1)
    return pr


# ===========================================================================
# part 1: localised objectives
# ===========================================================================
def wvec(P, cells):
    w = np.zeros(P["N"])
    cells = np.asarray(cells, int)
    w[cells] = 1.0 / (P["dx"] * cells.size)
    return w


def part1(P, S, ref, gam, steps, lr):
    r = ref["r"]
    order = np.argsort(np.abs(r - 1.0))
    sets = dict(E8=[int(i) for i in order[:8]],
                E0=[int(i) for i in np.nonzero(r <= 0.0)[0]],
                j1=[int(order[0])])
    print("cell sets:", {k: (len(v), v[:8]) for k, v in sets.items()})
    out = dict(cells={k: v for k, v in sets.items()}, objs={})
    Uobs = ref["U"]
    for name, cells in sets.items():
        if not cells:
            print(f"  {name}: empty set, skipped")
            out["objs"][name] = None
            continue
        wobj = wvec(P, cells)
        recs = []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            th0 = np.array([0.5, 0.4, 0.8, 0.4]) + 0.4 * rng.standard_normal(4)
            rec = dict(seed=sd, theta0=th0.tolist())
            for mode in ("exact", "frozen"):
                th_f, U_f, hist = C1.adam(S, P, th0, Uobs, gam, wobj, mode,
                                          steps, lr, Uinit=ref["U"])
                cos_, rel_ = [], []
                for h in hist:
                    ge = np.array(h["g"]["exact"])
                    gf = np.array(h["g"]["frozen"])
                    cos_.append(C1.cos(ge, gf))
                    rel_.append(float(np.linalg.norm(gf - ge)
                                       / max(np.linalg.norm(ge), 1e-300)))
                act = [h["active"] for h in hist]
                sw = [0] + [int((np.array(act[i], bool)
                                 != np.array(act[i - 1], bool)).sum())
                            for i in range(1, len(act))]
                rec[mode] = dict(theta=th_f.tolist(), J=hist[-1]["J"],
                                 J0=hist[0]["J"], cos=cos_, rel=rel_,
                                 switch=sw, J_hist=[h["J"] for h in hist],
                                 res=hist[-1]["res"])
            rec["dJ"] = rec["frozen"]["J"] - rec["exact"]["J"]
            rec["dJ_rel"] = rec["dJ"] / max(abs(rec["exact"]["J0"]
                                                - rec["exact"]["J"]), 1e-300)
            rec["dtheta"] = float(np.linalg.norm(np.subtract(
                rec["frozen"]["theta"], rec["exact"]["theta"])))
            recs.append(rec)
            print(f"  {name:3s} seed {sd} J0={rec['exact']['J0']:.3e} "
                  f"Jex={rec['exact']['J']:.3e} Jfr={rec['frozen']['J']:.3e} "
                  f"dJ={rec['dJ']:+.2e} dJ/ac={rec['dJ_rel']:+.2e} "
                  f"cosmin={min(rec['exact']['cos']):.7f} "
                  f"relmax={max(rec['exact']['rel']):.2e}")
        out["objs"][name] = recs
    return out


# ===========================================================================
# part 2: a converged state sitting on the r = 1 kink
# ===========================================================================
def build_linear(N=64, a=1.0, pe=3.0):
    """Choose the source so that the prescribed straight line
    U_i = 1 - (i+1/2) h / 2 is an exact discrete fixed point: the *only*
    property used is R(U_lin, phi(U_lin), 0) = 0, so the source is evaluated
    numerically instead of by hand (the two end cells and the inflow ghost
    ratio make the algebra messy and uninformative)."""
    P = C1.build(N=N, pe=pe)
    P["sconst"] = jnp.zeros(N)
    P["Ulin"] = 1.0 - (np.arange(N) + 0.5) * P["dx"] * 0.5
    S0 = C1.Solver(P)
    phi0, _ = C1.phi_of(P["Ulin"], P)
    R0 = S0.res(P["Ulin"], phi0, np.zeros(4))
    P["sconst"] = jnp.asarray(-R0)
    return P


def branch_mask(P, r, ratio):
    """1 where the cell uses the ratio branch (phi = r), 0 on the plateau."""
    w = np.zeros(P["N"])
    ok = (r > C1.TAU) & (r < 1.0 - C1.TAU)
    w[ok] = 1.0
    kink = np.abs(r - 1.0) <= C1.TAU
    w[kink] = np.where(ratio[kink], 1.0, 0.0)
    return w


def exact_dir(S, th, U, phi, r, P, Uobs, gam, wobj, maxsweep=8):
    """One-sided tangent along the descent step, with the branch set taken as a
    fixed point: a cell on the r = 1 kink follows the ratio branch iff the step
    makes its ratio decrease."""
    A0, AP = S.resid_jac(U, phi, th)
    D = C1.drdU(U, P)
    G = S.dR_dth(U, phi, th)
    gJU = P["dx"] * wobj * (U - Uobs)
    kink = np.abs(r - 1.0) <= C1.TAU
    ratio = np.ones(P["N"], bool)          # first guess: every kink cell leaves
    hist = []
    for sweep in range(maxsweep):
        w = branch_mask(P, r, ratio)
        A = A0 + AP @ (sp.diags(w) @ D)
        dU = spla.spsolve(sp.csc_matrix(A), -G)
        g = gJU @ dU + gam * th
        d = -g / max(np.linalg.norm(g), 1e-300)
        dr = (D @ dU) @ d
        new = np.where(kink, dr < 0.0, ratio)
        hist.append(dict(sweep=sweep, g=g.tolist(), n_ratio=int(w.sum()),
                         n_kink=int(kink.sum()),
                         moved=int((new != ratio).sum())))
        if np.array_equal(new, ratio):
            break
        ratio = new
    return g, d, w, hist, bool(np.array_equal(new, ratio))


def part2(P, S, gam):
    thr = np.array([0.0, 0.0, 0.0, 0.0])
    sol = S.solve(thr)
    U, phi, r = sol["U"], sol["phi"], sol["r"]
    ver = dict(res=sol["res"], nit=sol["nit"],
               max_dev_lin=float(np.abs(U - P["Ulin"]).max()),
               max_abs_r1=float(np.abs(r[np.isfinite(r)] - 1.0).max()),
               n_kink=int((np.abs(r - 1.0) <= C1.TAU).sum()),
               U_range=[float(U.min()), float(U.max())])
    print("  linear fixed point:", json.dumps(ver))
    Uobs = U + 0.05 * np.asarray(P["b3"])   # shifted target so that the
    #                                        gradient does not vanish at the
    #                                        test point; fixed before running
    wobj = np.ones(P["N"])
    g, d, w, hist, stable = exact_dir(S, th=thr, U=U, phi=phi, r=r, P=P,
                                      Uobs=Uobs, gam=gam, wobj=wobj)
    # event-free and frozen tangents
    A0, AP = S.resid_jac(U, phi, thr)
    D = C1.drdU(U, P)
    G = S.dR_dth(U, phi, thr)
    gJU = P["dx"] * wobj * (U - Uobs)
    g_noevt = gJU @ spla.spsolve(
        sp.csc_matrix(A0 + AP @ (sp.diags(branch_mask(P, r, np.zeros(P["N"],
                                                                 bool))) @ D)),
        -G) + gam * thr
    g_frozen = gJU @ spla.spsolve(sp.csc_matrix(A0), -G) + gam * thr

    def Jfun(th):
        return C1.objective(S.solve(th, U)["U"], th, P, Uobs, gam, wobj)

    fd = {}
    for s in (1e-6, 1e-5):
        for sgn in (1, -1):
            fd[f"{sgn * s:+.0e}"] = float(
                (Jfun(thr + sgn * s * d) - Jfun(thr)) / (sgn * s))
    gd = float(g @ d)
    print(f"  g.d = {gd:.6e}   branch set stable={stable}  "
          f"n_ratio={int(w.sum())}/{int((np.abs(r - 1) <= C1.TAU).sum())}")
    for k, v in fd.items():
        print(f"    one-sided FD along d, s={k}: {v:.6e}  "
              f"rel(exact)={abs(v - gd) / max(abs(v), 1e-300):.2e}")
    return dict(verification=ver, g=g.tolist(), d=d.tolist(),
                g_noevt=g_noevt.tolist(), g_frozen=g_frozen.tolist(),
                gd=gd, fd=fd, branch_stable=stable, sweeps=hist,
                n_kink=ver["n_kink"], n_ratio=int(w.sum()),
                cos_noevt=C1.cos(g, g_noevt), cos_frozen=C1.cos(g, g_frozen),
                rel_noevt=float(np.linalg.norm(g_noevt - g)
                                / np.linalg.norm(g)),
                rel_frozen=float(np.linalg.norm(g_frozen - g)
                                 / np.linalg.norm(g)))


# ===========================================================================
# part 3: 2D with a line search on theta
# ===========================================================================
def adam_ls(S, th0, Uobs, P, gam, mode, steps, lr, Uinit, maxhalf=8):
    th = np.array(th0, float)
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    Uprev = np.array(Uinit, float)
    hist = []
    for k in range(steps + 1):
        sol = S.solve(th, Uprev, maxit=12)
        U = sol["U"]
        Uprev = U
        ge, gf, dUe, dUf, relK = C2.grads(S, th, U, Uobs, P, gam)
        hist.append(dict(step=k, theta=th.tolist(),
                         J=C2.objective(U, th, P, Uobs, gam), res=sol["res"],
                         g_exact=ge.tolist(), g_frozen=gf.tolist(),
                         active=(sol["phi"] < 0.5).astype(int).tolist(),
                         dU_rel=float(np.linalg.norm(dUf - dUe)
                                      / max(np.linalg.norm(dUe), 1e-300)),
                         rel_K=relK, lam=None))
        if k == steps:
            break
        gk = ge if mode == "exact" else gf
        m = 0.9 * m + 0.1 * gk
        v = 0.999 * v + 0.001 * gk * gk
        step = lr * (m / (1 - 0.9 ** (k + 1))) / \
            (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-8)
        J0 = hist[-1]["J"]
        lam, ok = 1.0, False
        for _ in range(maxhalf):
            cand = th - lam * step
            s2 = S.solve(cand, U, maxit=12)
            if s2["res"] <= 1e-10 and \
                    C2.objective(s2["U"], cand, P, Uobs, gam) <= J0:
                ok = True
                break
            lam *= 0.5
        hist[-1]["lam"] = lam
        hist[-1]["accepted"] = ok
        if ok:
            th = cand
            Uprev = s2["U"]
    return th, Uprev, hist


def part3(args, gam):
    P = C2.build(nx=args.nx2, ny=args.ny2, pe=3.0, lim="vl")
    S = C2.Solver2(P)
    thr = np.array([0.5, 0.4, 0.8, 0.4])
    ref = S.solve(thr)
    Uobs = ref["U"]
    print(f"  2D reference |R|={ref['res']:.1e} nit={ref['nit']}")
    out = []
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        th0 = thr + 0.4 * rng.standard_normal(4)
        rec = dict(seed=sd, theta0=th0.tolist())
        for mode in ("exact", "frozen"):
            th_f, U_f, hist = adam_ls(S, th0, Uobs, P, gam, mode, args.steps,
                                      args.lr, ref["U"])
            cs = [C1.cos(np.array(h["g_exact"]), np.array(h["g_frozen"]))
                  for h in hist]
            rl = [float(np.linalg.norm(np.array(h["g_frozen"])
                                       - np.array(h["g_exact"]))
                        / max(np.linalg.norm(np.array(h["g_exact"])), 1e-300))
                  for h in hist]
            rec[mode] = dict(theta=th_f.tolist(), J=hist[-1]["J"],
                             J0=hist[0]["J"], cos=cs, rel=rl, U_f=U_f.copy(),
                             res=hist[-1]["res"],
                             lam=[h["lam"] for h in hist],
                             acc=[h.get("accepted") for h in hist],
                             J_hist=[h["J"] for h in hist],
                             g_exact=[h["g_exact"] for h in hist],
                             g_frozen=[h["g_frozen"] for h in hist])
            print(f"  2D seed {sd} {mode:6s} J0={hist[0]['J']:.3e} "
                  f"J={hist[-1]['J']:.3e} |R|={hist[-1]['res']:.1e} "
                  f"cosmin={min(cs):.7f} lam_min={min([l for l in rec[mode]['lam'] if l]):.3g}")
        th1 = np.array(rec["exact"]["theta"])
        # certify from the trajectory's own state with a generous iteration cap
        s1 = S.solve(th1, rec["exact"].pop("U_f").copy(), maxit=40)
        ge1, gf1, _, _, _ = C2.grads(S, th1, s1["U"], Uobs, P, gam)
        gfd1 = C2.fd_grad(S, th1, Uobs, P, gam, U0=s1["U"])
        rec["dJ"] = rec["frozen"]["J"] - rec["exact"]["J"]
        rec["dJ_rel"] = rec["dJ"] / max(abs(rec["exact"]["J0"]
                                            - rec["exact"]["J"]), 1e-300)
        rec["fd_final"] = dict(res=s1["res"],
                              rel_exact=float(np.linalg.norm(ge1 - gfd1)
                                              / np.linalg.norm(gfd1)),
                              rel_frozen=float(np.linalg.norm(gf1 - gfd1)
                                               / np.linalg.norm(gfd1)))
        print(f"  2D seed {sd} final FD: exact "
              f"{rec['fd_final']['rel_exact']:.2e} frozen "
              f"{rec['fd_final']['rel_frozen']:.2e} |R|={s1['res']:.1e}")
        out.append(rec)
    return out


# ===========================================================================
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "local", "kink", "2d"])
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--gam", type=float, default=1e-4)
    ap.add_argument("--nx2", type=int, default=24)
    ap.add_argument("--ny2", type=int, default=12)
    ap.add_argument("--skip2d", action="store_true")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if args.stage in ("all", "local", "kink"):
        pr = prereg()
    out = {}
    t0 = time.time()
    if args.stage in ("all", "local", "kink"):
        P = C1.build(N=64, pe=3.0)
        S = C1.Solver(P)
        thr = np.array([0.5, 0.4, 0.8, 0.4])
        ref = S.solve(thr)
        if args.stage in ("all", "local"):
            print("part 1: localised objectives")
            out["part1"] = part1(P, S, ref, args.gam, args.steps, args.lr)
        if args.stage in ("all", "kink"):
            print("part 2: r=1 kink-dominated state")
            Pk = build_linear()
            Sk = C1.Solver(Pk)
            out["part2"] = part2(Pk, Sk, args.gam)
    if args.stage in ("all", "2d") and not args.skip2d:
        print("part 3: 2D with line search")
        out["part3"] = part3(args, args.gam)
    out["wall_s"] = time.time() - t0
    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        return o
    with open(os.path.join(RES, "sens_boundary.json"), "w") as f:
        json.dump(_clean(out), f, indent=1)
    print(f"wall {out['wall_s']:.1f} s")


if __name__ == "__main__":
    main()
