"""P1: closure-and-differentiate training with a limited MUSCL reconstruction.

Minimal but real: a 1D steady FVM solve of

    d/dx[ a(x;th) U - nu dU/dx ] = S(x,U;th),      a(x;th) = a(1 + th0 b1 + th1 b2)

on N cells.  Inflow face first order (Dirichlet U=1), outflow face first order,
interior faces MUSCL reconstructed,

    U_{i+1/2}^- = U_i + 0.5 phi_i (U_{i+1} - U_i),

with the Barth-Jespersen limiter on the upwind ratio

    r_i = (U_i - U_{i-1})/(U_{i+1} - U_i),     phi_i = clip(r_i, 0, 1),
    phi_{N-1} = 1                                   (no downstream neighbour).

theta in R^4 parameterises the closure: two face-flux basis functions (a
modelled interface flux) and two cell-source basis functions (a modelled sink).
nu = a dx / pe with pe = 3, so a cell Peclet number above 2 drives the
reconstruction oscillatory and the limiter acts.

The converged state solves R(U, phi(U), th) = 0 and

    J(theta) = 0.5 dx sum_i w_i (U*_i - U^obs_i)^2 + 0.5 gamma |theta|^2 .

Gradients compared
------------------
exact  dJ/dtheta by the implicit function theorem with the *full* one-sided
       Jacobian  A = dR/dU + dR/dphi . dphi/dU, where dphi/dU is the ratio
       branch on cells with 0 < r < 1 and on a cell pinned to a kink
       (|r-1| <= TAU or |r| <= TAU); on the phi = 1/0 plateaus it is zero.
       The kink cells are the event terms, taken on the branch the step
       actually follows (same bookkeeping as `branch_ov` in fvm2d_unstr.py).
noevt  the same, but every kink cell is put on its plateau branch, i.e. the
       event terms are dropped and only the smooth limiter response remains.
frozen the limiter is frozen as a local constant: dphi/dU = 0 everywhere and
       A = dR/dU.  This is what a solver that freezes the limiter before
       differentiating produces.
fd     central difference of J(U*(theta)); used only to certify `exact`.

  python3 closure_train.py probe
  python3 closure_train.py run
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
TAU = 1e-8          # a cell sits on a limiter kink when |r-1| or |r| <= TAU
MODES = ("exact", "noevt", "frozen")


# ===========================================================================
# 1. problem definition
# ===========================================================================
def build(N=64, L=1.0, a=1.0, pe=3.0, Uin=1.0):
    dx = L / N
    x = (np.arange(N) + 0.5) * dx
    xf = 0.5 * (x[:-1] + x[1:])
    P = dict(N=N, L=L, dx=dx, a=a, pe=pe, nu0=a * dx / pe, Uin=Uin, x=x, xf=xf)
    P["b1f"] = np.exp(-((xf - 0.30) / 0.15) ** 2)
    P["b2f"] = np.exp(-((xf - 0.70) / 0.15) ** 2)
    P["b3"] = np.exp(-((x - 0.50) / 0.12) ** 2)
    P["b4"] = np.exp(-((x - 0.85) / 0.10) ** 2)
    P["c"] = {k: jnp.asarray(P[k]) for k in ("b1f", "b2f", "b3", "b4")}
    return P


def make_resid(P):
    c = P["c"]
    dx, a, Uin, nu0 = P["dx"], P["a"], P["Uin"], P["nu0"]

    def R(U, phi, th):
        af = a * (1.0 + th[0] * c["b1f"] + th[1] * c["b2f"])
        dU = U[1:] - U[:-1]
        Um = U[:-1] + 0.5 * phi[:-1] * dU
        Fi = af * Um - nu0 * dU / dx
        F = jnp.concatenate([jnp.array([a * Uin]), Fi,
                             jnp.array([a * U[-1]])])
        S = (th[2] * c["b3"] + th[3] * c["b4"]) * U * U
        if "sconst" in P:                 # optional constant source (part 2)
            S = S + P["sconst"]
        return (F[1:] - F[:-1]) / dx + S

    return R


def phi_of(U, P):
    """Barth-Jespersen limiter field and the upwind ratio behind it."""
    N = P["N"]
    num = np.zeros(N)
    den = np.zeros(N)
    num[0] = U[0] - P["Uin"]
    den[0] = U[1] - U[0]
    num[1:N - 1] = U[1:N - 1] - U[0:N - 2]
    den[1:N - 1] = U[2:N] - U[1:N - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den != 0.0, num / den,
                     np.where(num > 0.0, np.inf, -np.inf))
    phi = np.clip(r, 0.0, 1.0)
    phi[N - 1] = 1.0
    r[N - 1] = np.inf
    return phi, r


def drdU(U, P):
    """Sparse derivative of the ratio field r w.r.t. U (last row dropped)."""
    N = P["N"]
    rows, cols, vals = [], [], []
    for i in range(N - 1):
        if i == 0:
            num, den = U[0] - P["Uin"], U[1] - U[0]
        else:
            num, den = U[i] - U[i - 1], U[i + 1] - U[i]
        if den == 0.0:
            continue
        inv = 1.0 / den
        q = num * inv * inv
        rows.append(i); cols.append(i); vals.append(inv + q)
        rows.append(i); cols.append(i + 1); vals.append(-q)
        if i > 0:
            rows.append(i); cols.append(i - 1); vals.append(-inv)
    return sp.csr_matrix((vals, (rows, cols)), shape=(N, N))


# ===========================================================================
# 2. steady solve: semismooth Newton on R(U, phi(U), th)
# ===========================================================================
class Solver:
    def __init__(self, P):
        self.P = P
        self.R = make_resid(P)
        self.jU = jax.jit(jax.jacfwd(self.R, 0))
        self.jP = jax.jit(jax.jacfwd(self.R, 1))
        self.jT = jax.jit(jax.jacfwd(self.R, 2))

    def res(self, U, phi, th):
        return np.asarray(self.R(jnp.asarray(U), jnp.asarray(phi),
                                 jnp.asarray(th)))

    def resid_jac(self, U, phi, th):
        return (np.asarray(self.jU(jnp.asarray(U), jnp.asarray(phi),
                                   jnp.asarray(th))),
                np.asarray(self.jP(jnp.asarray(U), jnp.asarray(phi),
                                   jnp.asarray(th))))

    def dR_dth(self, U, phi, th):
        """dR/dtheta at fixed (U, phi).  R is affine in theta."""
        return np.asarray(self.jT(jnp.asarray(U), jnp.asarray(phi),
                                  jnp.asarray(th)))

    def newton(self, U, th, tol=1e-13, maxit=60):
        """The limiter-lagged iteration (frozen phi + outer phi update) stalls
        at dphi ~ 1e-7 on this problem because the outer map has a neutral
        eigenvalue; the one-sided Jacobian reaches 1e-14 in about four steps."""
        P = self.P
        U = np.array(U, float)
        for it in range(maxit):
            phi, r = phi_of(U, P)
            Rv = self.res(U, phi, th)
            nr = float(np.abs(Rv).max())
            if nr < tol:
                break
            A0, AP = self.resid_jac(U, phi, th)
            w = ((r > 0.0) & (r < 1.0)).astype(float)
            A = A0 + AP @ (sp.diags(w) @ drdU(U, P))
            dU = spla.spsolve(sp.csc_matrix(A), -Rv)
            lam = 1.0
            for _ in range(40):                 # |R| must not grow
                Un = U + lam * dU
                pn, _ = phi_of(Un, P)
                if np.all(np.isfinite(Un)) and \
                        np.abs(self.res(Un, pn, th)).max() < nr:
                    break
                lam *= 0.5
            U = U + lam * dU
        phi, r = phi_of(U, P)
        return dict(U=U, phi=phi, r=r,
                    res=float(np.abs(self.res(U, phi, th)).max()), nit=it)

    def first_order(self, th):
        """phi = 0 everywhere: solve the resulting system by Newton from U=1."""
        P = self.P
        U = np.full(P["N"], P["Uin"])
        for _ in range(30):
            Rv = self.res(U, np.zeros(P["N"]), th)
            if np.abs(Rv).max() < 1e-14:
                break
            A, _ = self.resid_jac(U, np.zeros(P["N"]), th)
            U = U + spla.spsolve(sp.csc_matrix(A), -Rv)
        return U

    def solve(self, th, U0=None, **kw):
        U = self.first_order(th) if U0 is None else np.array(U0, float)
        return self.newton(U, th, **kw)


# ===========================================================================
# 3. objective and tangents
# ===========================================================================
def objective(U, th, P, Uobs, gam, wobj):
    return 0.5 * P["dx"] * float(np.sum(wobj * (U - Uobs) ** 2)) + \
        0.5 * gam * float(np.dot(th, th))


def limiter_mask(U, P, mode, r):
    """Diagonal 0/1 weight on dphi/dU.

    A cell whose downstream difference is numerically zero has an unbounded
    ratio derivative (1/den) while its flux contribution vanishes; it is put
    on the plateau branch, the same guard as the near-pole test in
    fvm2d_unstr.select_events.
    """
    N = P["N"]
    w = np.zeros(N)
    if mode == "frozen":
        return w
    scale = 1e-10 * max(1.0, float(np.abs(U).max()))
    den = np.zeros(N)
    den[:N - 1] = U[1:] - U[:-1]
    ok = np.abs(den) > scale
    w[(r > TAU) & (r < 1.0 - TAU) & ok] = 1.0
    if mode == "exact":
        # a cell pinned to r=1 leaves the plateau as soon as r decreases, so
        # the one-sided derivative is the ratio branch
        kink = (np.abs(r - 1.0) <= TAU) | (np.abs(r) <= TAU)
        w[kink & ok] = 1.0
    return w


def tangents(S, th, U, phi, r, P):
    A0, AP = S.resid_jac(U, phi, th)
    D = drdU(U, P)
    G = S.dR_dth(U, phi, th)
    out, W = {}, {}
    for m in MODES:
        w = limiter_mask(U, P, m, r)
        W[m] = w
        A = A0 + AP @ (sp.diags(w) @ D) if m != "frozen" else A0
        out[m] = spla.spsolve(sp.csc_matrix(A), -G)
    return out, W, (A0, AP, D, G)


def grads(S, th, U, phi, r, P, Uobs, gam, wobj):
    gJU = P["dx"] * wobj * (U - Uobs)
    dU, W, aux = tangents(S, th, U, phi, r, P)
    g = {m: gJU @ dU[m] + gam * th for m in MODES}
    return g, dU, W, aux


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / max(na * nb, 1e-300))


def fd_grad(S, th, P, Uobs, gam, wobj, h=1e-5, U0=None):
    g = np.zeros(4)
    for j in range(4):
        e = np.zeros(4)
        e[j] = h
        Up = S.solve(th + e, U0)["U"]
        Um = S.solve(th - e, U0)["U"]
        g[j] = (objective(Up, th + e, P, Uobs, gam, wobj)
                - objective(Um, th - e, P, Uobs, gam, wobj)) / (2 * h)
    return g


# ===========================================================================
# 4. driver
# ===========================================================================
def make_weights(sol_ref, P, kind):
    w = np.ones(P["N"])
    if kind == "local":
        # cells on which the reference solution is actually limited: a fixed
        # a-priori choice, independent of any gradient
        w = (sol_ref["phi"] < 1.0 - 1e-6).astype(float)
        w = np.convolve(w, np.ones(5) / 5.0, mode="same")   # widen to a window
        w = np.maximum(w, 1e-3)
    return w


def alignment_diag(S, th, U, phi, r, P, nrand=8, seed=7):
    """How much the frozen and exact tangents differ (a) for the closure
    directions dR/dtheta and (b) for random right-hand sides.  (b) shows the
    size of the linear-operator change itself; (a) shows how much of it the
    closure parameterisation actually excites."""
    A0, AP = S.resid_jac(U, phi, th)
    D = drdU(U, P)
    w = limiter_mask(U, P, "exact", r)
    Ae = sp.csc_matrix(A0 + AP @ (sp.diags(w) @ D))
    Af = sp.csc_matrix(A0)
    G = S.dR_dth(U, phi, th)
    out = dict(rel_K=float(np.linalg.norm(AP @ (sp.diags(w) @ D))
                           / np.linalg.norm(A0)))
    d = [float(np.linalg.norm(spla.spsolve(Af, -G[:, j])
                              - spla.spsolve(Ae, -G[:, j]))
               / max(np.linalg.norm(spla.spsolve(Ae, -G[:, j])), 1e-300))
         for j in range(4)]
    out["dU_rel_theta"] = d
    rng = np.random.default_rng(seed)
    dr_ = []
    for _ in range(nrand):
        g = rng.standard_normal(P["N"])
        a = spla.spsolve(Ae, -g)
        b = spla.spsolve(Af, -g)
        dr_.append(float(np.linalg.norm(b - a) / np.linalg.norm(a)))
    out["dU_rel_random"] = dr_
    return out


def adam(S, P, th0, Uobs, gam, wobj, mode, steps, lr, Uinit=None):
    th = np.array(th0, float)
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    Uprev = None if Uinit is None else np.array(Uinit, float)
    hist = []
    for k in range(steps + 1):
        sol = S.solve(th, Uprev)
        U, phi, r = sol["U"], sol["phi"], sol["r"]
        Uprev = U
        g, dU, W, aux = grads(S, th, U, phi, r, P, Uobs, gam, wobj)
        A0, AP, D, G = aux
        K = AP @ (sp.diags(W["exact"]) @ D)
        act = r < 1.0 - 1e-3
        marg = int((np.abs(r - 1.0) <= 1e-3).sum())
        hist.append(dict(
            step=k, theta=th.tolist(), J=objective(U, th, P, Uobs, gam, wobj),
            res=sol["res"], nit=sol["nit"],
            g={m_: g[m_].tolist() for m_ in MODES},
            dU={m_: dU[m_].tolist() for m_ in MODES},
            active=act.astype(int).tolist(), marginal=marg, phi=phi.tolist(),
            r=np.where(np.isfinite(r), r, 1e30).tolist(), U=U.tolist(),
            rel_K=float(np.linalg.norm(K) / np.linalg.norm(A0))))
        if k == steps:
            break
        gk = g[mode]
        m = 0.9 * m + 0.1 * gk
        v = 0.999 * v + 0.001 * gk * gk
        th = th - lr * (m / (1 - 0.9 ** (k + 1))) / \
            (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-8)
    return th, Uprev, hist


def summarise(hist):
    cos_e, rel_e, sw, act_n, relK, dUs, marg = [], [], [], [], [], [], []
    prev = None
    for it in hist:
        ge = np.array(it["g"]["exact"])
        gf = np.array(it["g"]["frozen"])
        gn = np.array(it["g"]["noevt"])
        cos_e.append(cos(ge, gf))
        rel_e.append(float(np.linalg.norm(gf - ge) / max(np.linalg.norm(ge), 1e-300)))
        cos_e[-1] = (cos_e[-1], cos(ge, gn))
        a = np.array(it["active"], bool)
        sw.append(0 if prev is None else int((a != prev).sum()))
        prev = a
        act_n.append(int(a.sum()))
        relK.append(it["rel_K"])
        marg.append(it["marginal"])
        de, df = np.array(it["dU"]["exact"]), np.array(it["dU"]["frozen"])
        dUs.append(float(np.linalg.norm(df - de) / max(np.linalg.norm(de), 1e-300)))
    return dict(cos_ef=[c[0] for c in cos_e], cos_en=[c[1] for c in cos_e],
                rel=rel_e, switch=sw, active=act_n, marginal=marg, rel_K=relK,
                dU_rel=dUs)


def run(args):
    P = build(N=args.N, pe=args.pe)
    S = Solver(P)
    thr = np.array(args.theta_ref)
    ref = S.solve(thr)
    Uobs = ref["U"]
    print(f"reference solve: |R|={ref['res']:.2e} nit={ref['nit']} "
          f"U in [{Uobs.min():.4f},{Uobs.max():.4f}]")
    out = dict(setup=dict(N=args.N, pe=args.pe, a=P["a"], nu0=P["nu0"],
                          steps=args.steps, lr=args.lr, gam=args.gam,
                          theta_ref=thr.tolist(), tau=TAU,
                          seeds=[20261215, 20261216, 20261217]))
    mad = {}
    for sd in (20261215, 20261216, 20261217):
        rng = np.random.default_rng(sd)
        th0 = thr + 0.4 * rng.standard_normal(4)
        s0 = S.solve(th0, ref["U"])
        mad[sd] = alignment_diag(S, th0, s0["U"], s0["phi"], s0["r"], P)
        print(f"  tangent alignment seed {sd}: rel_K={mad[sd]['rel_K']:.2f} "
              f"dU_rel(theta)={np.round(mad[sd]['dU_rel_theta'], 4)} "
              f"dU_rel(random) median {np.median(mad[sd]['dU_rel_random']):.3f}")
    out["alignment"] = {str(k): v for k, v in mad.items()}
    fig_data = {}
    for kind in ("global", "local"):
        wobj = make_weights(ref, P, kind)
        out[kind] = dict(weight=wobj.tolist(), seeds=[])
        for sd in (20261215, 20261216, 20261217):
            rng = np.random.default_rng(sd)
            th0 = thr + 0.4 * rng.standard_normal(4)
            rec = dict(seed=sd, theta0=th0.tolist())
            for mode in ("exact", "frozen"):
                th_f, U_f, hist = adam(S, P, th0, Uobs, args.gam, wobj, mode,
                                       args.steps, args.lr, Uinit=ref["U"])
                st = summarise(hist)
                rec[mode] = dict(
                    theta=th_f.tolist(), J=float(hist[-1]["J"]),
                    J0=float(hist[0]["J"]), theta0=th0.tolist(),
                    res=hist[-1]["res"], cos=st["cos_ef"], cos_en=st["cos_en"],
                    rel=st["rel"], switch=st["switch"], active=st["active"],
                    marginal=st["marginal"], rel_K=st["rel_K"],
                    dU_rel=st["dU_rel"],
                    J_hist=[h["J"] for h in hist],
                    g_exact=[h["g"]["exact"] for h in hist],
                    g_frozen=[h["g"]["frozen"] for h in hist],
                    g_noevt=[h["g"]["noevt"] for h in hist])
                print(f"  {kind:6s} seed {sd} {mode:6s} J0={hist[0]['J']:.4e} "
                      f"J={hist[-1]['J']:.4e} cos_min={min(st['cos_ef']):.6f} "
                      f"max_rel={max(st['rel']):.2e} switches={sum(st['switch'])} "
                      f"marginal={int(np.median(st['marginal']))}")
            rec["dJ"] = rec["frozen"]["J"] - rec["exact"]["J"]
            rec["dJ_rel"] = rec["dJ"] / max(abs(rec["exact"]["J0"]
                                                - rec["exact"]["J"]), 1e-300)
            rec["dtheta"] = float(np.linalg.norm(
                np.subtract(rec["frozen"]["theta"], rec["exact"]["theta"])))
            out[kind]["seeds"].append(rec)
        # FD certification at theta0 of seed 1 and at the trained theta
        rng = np.random.default_rng(20261215)
        th0 = thr + 0.4 * rng.standard_normal(4)
        s0 = S.solve(th0, ref["U"])
        g, _, _, _ = grads(S, th0, s0["U"], s0["phi"], s0["r"], P, Uobs,
                           args.gam, wobj)
        gfd = fd_grad(S, th0, P, Uobs, args.gam, wobj, U0=s0["U"])
        th1 = np.array(out[kind]["seeds"][0]["exact"]["theta"])
        s1 = S.solve(th1)
        g1, _, _, _ = grads(S, th1, s1["U"], s1["phi"], s1["r"], P, Uobs,
                            args.gam, wobj)
        gfd1 = fd_grad(S, th1, P, Uobs, args.gam, wobj, U0=s1["U"])
        out[kind]["fd"] = dict(
            theta0=th0.tolist(), gfd0=gfd.tolist(),
            g={m: g[m].tolist() for m in MODES},
            rel0={m: float(np.linalg.norm(g[m] - gfd) /
                           np.linalg.norm(gfd)) for m in MODES},
            theta1=th1.tolist(), gfd1=gfd1.tolist(),
            g1={m: g1[m].tolist() for m in MODES},
            rel1={m: float(np.linalg.norm(g1[m] - gfd1) /
                           np.linalg.norm(gfd1)) for m in MODES})
        fig_data[kind] = out[kind]
        print(f"  {kind:6s} FD rel.err at theta0: "
              + "  ".join(f"{m} {out[kind]['fd']['rel0'][m]:.2e}" for m in MODES))
        print(f"  {kind:6s} FD rel.err at theta1: "
              + "  ".join(f"{m} {out[kind]['fd']['rel1'][m]:.2e}" for m in MODES))
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(out, f)
    np.savez(os.path.join(RES, "solutions.npz"), x=P["x"], Uref=Uobs,
             phi_ref=ref["phi"], r_ref=ref["r"])
    return out


def probe(args):
    """Is the limiter active, and how large is its tangent block?"""
    P = build(N=args.N, pe=args.pe)
    S = Solver(P)
    thr = np.array(args.theta_ref)
    ref = S.solve(thr)
    wobj = np.ones(P["N"])
    rng = np.random.default_rng(20261215)
    th = thr + 0.4 * rng.standard_normal(4)
    sol = S.solve(th, ref["U"])
    U, phi, r = sol["U"], sol["phi"], sol["r"]
    print(f"|R|inf = {sol['res']:.3e}  nit = {sol['nit']}")
    print(f"r  : min {r[np.isfinite(r)].min():+.3f}  median {np.median(r[1:-1]):+.3f}")
    print(f"phi: min {phi.min():.4f}  cells on the 1-plateau "
          f"{int((phi >= 1 - 1e-12).sum())}, partially limited "
          f"{int(((r > 0) & (r < 1)).sum())}, at the 0-floor {int((r <= 0).sum())}, "
          f"on a kink {int((np.abs(r - 1) <= TAU).sum() + (np.abs(r) <= TAU).sum())}")
    g, dU, W, (A0, AP, D, G) = grads(S, th, U, phi, r, P, ref["U"], args.gam, wobj)
    for m in MODES:
        print(f"  g_{m:7s} {np.round(g[m], 8)}  |g| {np.linalg.norm(g[m]):.4e}")
    print(f"  cos(exact,frozen) {cos(g['exact'], g['frozen']):.6f}   "
          f"cos(exact,noevt) {cos(g['exact'], g['noevt']):.6f}")
    print(f"  |dU_ex - dU_fr| / |dU_ex| = "
          f"{np.linalg.norm(dU['frozen'] - dU['exact']) / np.linalg.norm(dU['exact']):.3e}")
    print(f"  ||dR/dphi . dphi/dU|| / ||dR/dU|| = "
          f"{np.linalg.norm(AP @ (sp.diags(W['exact']) @ D)) / np.linalg.norm(A0):.3f}")
    gfd = fd_grad(S, th, P, ref["U"], args.gam, wobj, U0=U)
    for m in MODES:
        print(f"  rel.err({m:6s}, fd) = "
              f"{np.linalg.norm(g[m] - gfd) / np.linalg.norm(gfd):.3e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["probe", "run"])
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--pe", type=float, default=3.0)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--gam", type=float, default=1e-4)
    ap.add_argument("--theta-ref", type=float, nargs=4,
                    default=[0.5, 0.4, 0.8, 0.4])
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if args.stage == "probe":
        probe(args)
    else:
        t0 = time.time()
        out = run(args)
        print(f"wall {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
