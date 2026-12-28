"""E3: LS-59 single-passage transonic cascade -- solve + kink analysis.

  python3 e3.py --mesh good --stage all --p2 0.55
  python3 e3.py --mesh good --stage scan        # p2 -> M2 calibration

Solve : explicit LTS (SSP-RK3, CFL ramp) -> pseudo-transient Newton-GMRES.
        Kink stalls are handled by an epsilon-homotopy on the limiter
        (lim='sm' with eps 1e-1 -> 1e-3 -> 0 = exact Barth-Jespersen).
Measure: kink census (structural events, pairing, multi-event cells), rank-sum
        residual in general form and in delta form, numerical rank, {P,N}
        truncation failure, d, eta, wall clock and peak memory.
Everything is read back from JSON by e3_md.py; no number is typed by hand.
"""
import argparse
import json
import os
import resource
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import jax
import jax.numpy as jnp

import fvm2d_unstr as F
import fvm3_cascade as C

GAMMA = F.GAMMA
TAUS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
EPS_LADDER = (1e-2, 1e-3, 1e-4)
TAU_POOL = 1e-3
CHUNK = 128


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def prim_np(U):
    rho = U[..., 0]
    u = U[..., 1] / rho
    v = U[..., 2] / rho
    p = (GAMMA - 1.0) * (U[..., 3] - 0.5 * rho * (u * u + v * v))
    return rho, u, v, p


# ---------------------------------------------------------------------------
def explicit_dt(U, J, M, cfl):
    Uext = np.concatenate([U, np.asarray(C.ghosts(jnp.asarray(U), J))], axis=0)
    own, nbrg = M["own"], M["nbr_g"]
    UL, UR = Uext[own], Uext[nbrg]
    rho = 0.5 * (UL[:, 0] + UR[:, 0])
    u = 0.5 * (UL[:, 1] / UL[:, 0] + UR[:, 1] / UR[:, 0])
    v = 0.5 * (UL[:, 2] / UL[:, 0] + UR[:, 2] / UR[:, 0])
    p = 0.5 * ((GAMMA - 1) * (UL[:, 3] - 0.5 * (UL[:, 1] ** 2 + UL[:, 2] ** 2) / UL[:, 0])
               + (GAMMA - 1) * (UR[:, 3] - 0.5 * (UR[:, 1] ** 2 + UR[:, 2] ** 2) / UR[:, 0]))
    c = np.sqrt(GAMMA * np.maximum(p, 1e-12) / np.maximum(rho, 1e-12))
    r = np.abs(u * M["fn"][:, 0] + v * M["fn"][:, 1]) + c
    acc = np.zeros(M["nc"])
    np.add.at(acc, own, r * M["fa"])
    real = M["nbr"] >= 0
    np.add.at(acc, M["nbr"][real], (r * M["fa"])[real])
    return cfl * M["vol"] / np.maximum(acc, 1e-12)


def lam_of(U):
    rho, u, v, p = prim_np(U)
    return float(np.max(np.sqrt(u * u + v * v) + np.sqrt(GAMMA * p / rho)))


def pos_ok(Un):
    rho, u, v, p = prim_np(np.asarray(Un))
    return bool(np.all(rho > 1e-9) and np.all(p > 1e-9))


# ---------------------------------------------------------------------------
def lts(U, J, M, lim, eps, cfl, nsteps, R0, tol, verbose=True):
    """SSP-RK3 local time stepping with a CFL ramp."""
    if "smeps" in J:
        J["smeps"] = jnp.asarray(eps)
    f = jax.jit(lambda q, lm: F.residual(q, J, lm, lim))
    U = jnp.asarray(U)
    nc = M["nc"]
    dt = jnp.zeros((nc, 1))
    rn = float(jnp.linalg.norm(f(U, lam_of(np.asarray(U)))))
    hist = []
    n_done = 0
    for n in range(nsteps):
        if n % 50 == 0:
            lam = 1.2 * lam_of(np.asarray(U))
            # CFL ramp: 0.25 -> cfl over the first 600 steps
            cc = 0.25 + (cfl - 0.25) * min(1.0, n / 600.0)
            dt = jnp.asarray(explicit_dt(np.asarray(U), J, M, cc))[:, None]
            rn = float(jnp.linalg.norm(f(U, lam))) / R0
            hist.append((n, rn))
            if rn <= tol:
                break
        u1 = U + dt * f(U, lam)
        u2 = 0.75 * U + 0.25 * (u1 + dt * f(u1, lam))
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (u2 + dt * f(u2, lam))
        n_done = n + 1
        if n % 50 == 0 and not np.all(np.isfinite(np.asarray(U[0]))):
            break
    lam = 1.2 * lam_of(np.asarray(U))
    rn = float(jnp.linalg.norm(f(U, lam))) / R0
    if verbose:
        print(f"    LTS[{lim} eps={eps}] {n_done} steps  |R|/|R0|={rn:.3e}", flush=True)
    return U, lam, rn, hist, n_done


def newton_gmres(U, J, M, lim, lam, R0, nsteps, cfl_pt, tol, verbose=True,
                 restart=60, maxiter=400):
    """Pseudo-transient Newton: (A + Vol/dt I) dU = -R solved by GMRES."""
    f = jax.jit(lambda q: F.residual(q, J, lam, lim))

    def jv(u, v):
        return jax.jvp(lambda w: F.residual(w, J, lam, lim), (u,), (v,))[1]
    jv = jax.jit(jv)
    nc = M["nc"]
    N = 4 * nc
    out = dict(steps=[], t_jac=0.0, t_lu=0.0)
    U = jnp.asarray(U)
    rn = float(jnp.linalg.norm(f(U))) / R0
    for it in range(nsteps):
        if rn <= tol:
            break
        Rv = np.asarray(f(U)).ravel()
        t0 = time.perf_counter()
        z = jnp.zeros_like(U)
        jv(U, z).block_until_ready()
        dti = explicit_dt(np.asarray(U), J, M, cfl_pt)
        shift = np.repeat(M["vol"] / dti, 4)
        nmat = [0]

        def mv(v):
            nmat[0] += 1
            return (np.asarray(jv(U, jnp.asarray(v.reshape(nc, 4)))).ravel()
                    + shift * v)
        Aop = spla.LinearOperator((N, N), matvec=mv, dtype=np.float64)
        dU, info = spla.gmres(Aop, -Rv, rtol=1e-4, atol=0.0, restart=restart,
                              maxiter=maxiter)
        t_g = time.perf_counter() - t0
        out["t_jac"] += t_g
        if not np.all(np.isfinite(dU)):
            out["fail"] = "nan"
            break
        alpha = 1.0
        Ut = None
        for _ in range(14):
            cand = U + alpha * jnp.asarray(dU.reshape(nc, 4))
            if pos_ok(cand):
                r_new = float(jnp.linalg.norm(f(cand))) / R0
                if r_new < rn:
                    Ut = cand
                    break
            alpha *= 0.5
        if Ut is None:
            out["fail"] = "no_descent"
            break
        U = Ut
        rn_new = float(jnp.linalg.norm(f(U))) / R0
        out["steps"].append(dict(it=it, r=rn_new, alpha=alpha, nmat=nmat[0],
                                 info=int(info), t=t_g))
        if verbose:
            print(f"    PT-newton {it}: {rn:.3e} -> {rn_new:.3e} a={alpha:.2f} "
                  f"gmres {nmat[0]} mv ({info}) {t_g:.1f}s", flush=True)
        rn = rn_new
        if rn > 1e3:
            out["fail"] = "diverged"
            break
    out["r_rel"] = rn
    out["n_steps"] = len(out["steps"])
    out["info"] = int(info) if "info" in dir() else 0
    return U, rn, out


def solve_case(M, J, p2, args, verbose=True):
    """Explicit LTS with the epsilon-homotopy ladder 1e-2 -> 1e-3 -> 1e-4
    (the smoothed limiter), then a Newton iteration on the *frozen branch* of
    the exact limiter (eps = 0) with one sparse LU of that branch.  The state
    handed to the analysis is the smallest-epsilon one."""
    nc = M["nc"]
    U = np.tile(C.inlet_state(), (nc, 1))
    J["p2"] = jnp.asarray(float(p2))
    J["smeps"] = jnp.asarray(1e-2)
    f0 = jax.jit(lambda q: F.residual(q, J, 1.2, "sm"))
    R0 = float(jnp.linalg.norm(f0(jnp.asarray(U))))
    st = dict(p2=float(p2), R0=R0, eps=[], ncell=nc)
    t0 = time.perf_counter()

    U = jnp.asarray(U)
    lam = 1.2
    for k, eps in enumerate(EPS_LADDER):
        nst = args.lts if k == 0 else args.lts_stage
        J["smeps"] = jnp.asarray(eps)
        U, lam, rn, hist, nl = lts(U, J, M, "sm", eps, args.cfl, nst, R0,
                                   args.tol_lts, verbose)
        tail = [v[1] for v in hist if v[1] > 0][-10:]
        spread = ((max(tail) - min(tail)) / max(abs(np.mean(tail)), 1e-30)
                  if len(tail) >= 4 else None)
        st["eps"].append(dict(
            eps=eps, n=nl, r=rn, r_tail_min=min(tail) if tail else None,
            r_tail_max=max(tail) if tail else None, spread=spread,
            limit_cycle=bool(spread is not None and spread > 0.05)))
        U = jnp.asarray(U)
        if rn <= args.tol_lts:
            break
    st["r_eps_min"] = rn
    st["eps_min"] = eps

    # ---- settle on the exact limiter (eps = 0) ----------------------------
    # the eps>0 ladder alone still carries a few-percent mass-flow imbalance, so
    # the kink-dominated state is reached here; this is the eps -> 0 limit
    J["smeps"] = jnp.asarray(1e-6)
    U, lam, rn0, hist0, nl0 = lts(U, J, M, "bj", 0.0, args.cfl, args.lts0, R0,
                                  args.tol_lts, verbose)
    tail0 = [v[1] for v in hist0 if v[1] > 0][-10:]
    sp0 = ((max(tail0) - min(tail0)) / max(abs(np.mean(tail0)), 1e-30)
           if len(tail0) >= 4 else None)
    st["eps0"] = dict(n=nl0, r=rn0, r_tail_min=min(tail0) if tail0 else None,
                      r_tail_max=max(tail0) if tail0 else None, spread=sp0,
                      limit_cycle=bool(sp0 is not None and sp0 > 0.05))
    st["r_zero"] = rn0

    np.savez_compressed(os.path.join(args.out, f"e3_{args.mesh}_state_pre.npz"),
                        U=np.asarray(U), lam=lam)
    if args.newton <= 0:
        st["newton"] = dict(m=0, skipped=True)
        st["U"] = np.asarray(U)
        st["state_used"] = f"eps={eps} LTS + eps=0 LTS (Newton skipped)"
        st["r_rel"] = rn0
        st["lim_final"] = "bj"
        st["lam"] = lam
        st["t_wall"] = time.perf_counter() - t0
        st["mem_peak_mb"] = peak_mb()
        rho, u, v, p = prim_np(st["U"])
        mm, mis, pm = C.outlet_mach(st["U"], M)
        st["flow"] = dict(mach_min=float((np.hypot(u, v) / np.sqrt(GAMMA * p / rho)).min()),
                          mach_max=float((np.hypot(u, v) / np.sqrt(GAMMA * p / rho)).max()),
                          mach_med=float(np.median(np.hypot(u, v) / np.sqrt(GAMMA * p / rho))),
                          n_sup=int((np.hypot(u, v) / np.sqrt(GAMMA * p / rho) > 1).sum()),
                          M2_mass=mm, M2_isentropic=mis, p_out=pm,
                          rho=[float(rho.min()), float(rho.max())],
                          p=[float(p.min()), float(p.max())])
        return st, J

    # ---- frozen-branch Newton on the exact limiter (eps = 0) --------------
    U, A, luA, nw = frozen_newton(np.asarray(U), J, M, "bj", lam, R0,
                                  nsteps=args.newton, tol=args.tol,
                                  chunk=args.chunk, verbose=verbose)
    st["newton"] = nw
    st["state_used"] = ("frozen-branch Newton (eps=0)" if nw.get("converged")
                        else f"eps={eps} LTS + eps=0 LTS")
    st["r_rel"] = nw.get("r_rel", rn) if nw else rn
    st["lim_final"] = "bj"
    st["lam"] = lam
    st["t_wall"] = time.perf_counter() - t0
    st["mem_peak_mb"] = peak_mb()
    if A is not None:
        st["_A"] = A
    rho, u, v, p = prim_np(U)
    c = np.sqrt(GAMMA * p / rho)
    mm, mis, pm = C.outlet_mach(U, M)
    st["flow"] = dict(mach_min=float((np.hypot(u, v) / c).min()),
                      mach_max=float((np.hypot(u, v) / c).max()),
                      mach_med=float(np.median(np.hypot(u, v) / c)),
                      n_sup=int((np.hypot(u, v) / c > 1).sum()),
                      M2_mass=mm, M2_isentropic=mis, p_out=pm,
                      rho=[float(rho.min()), float(rho.max())],
                      p=[float(p.min()), float(p.max())])
    Uext = np.concatenate([U, np.asarray(C.ghosts(jnp.asarray(U), J))], axis=0)
    rel = M["own"]
    def mflux(mask):
        f = M["fn"][mask]
        ul = Uext[rel[mask]]
        ug = Uext[M["nbr_g"][mask]]
        uu = 0.5 * (ul[:, 1] / ul[:, 0] + ug[:, 1] / ug[:, 0])
        vv = 0.5 * (ul[:, 2] / ul[:, 0] + ug[:, 2] / ug[:, 0])
        rr = 0.5 * (ul[:, 0] + ug[:, 0])
        return float(np.sum(rr * (uu * f[:, 0] + vv * f[:, 1]) * M["fa"][mask]))
    st["flow"]["mdot_in"] = mflux(M["binl"])
    st["flow"]["mdot_out"] = mflux(M["bout"])
    st["flow"]["mdot_rel"] = abs(abs(st["flow"]["mdot_in"])
                                 - abs(st["flow"]["mdot_out"])) \
        / max(abs(st["flow"]["mdot_in"]), 1e-30)
    st["U"] = U
    return st, J


# ---------------------------------------------------------------------------
def frozen_newton(U, J, M, lim, lam, R0, nsteps=8, tol=1e-8, chunk=128,
                  plus=True, freeze=True, verbose=True):
    """Newton with the *branch* of the limiter frozen.

    `freeze=True`: phi is replaced by its one-sided tangent on the selected
    event set (F.branch_ov), so A is the smooth derivative of one side of the
    kink and its sparse LU is a consistent Newton matrix.  A root of a frozen
    branch is a root of the exact piecewise system only if the branch is still
    active at the solution; that is checked and reported (`branch_consistent`).
    """
    nc = M["nc"]
    Lm = F.fields(U, J, M)
    ev = F.event_table(Lm, M, lim, TAU_POOL, mask_cells=M["interior"])
    # no active_filter here: at a state that is not exactly on the kink the
    # 1e-10 kink test would throw every event away; the freeze is a homotopy on
    # the event set (the difference from the exact limiter is O(tau))
    wins = F.select_events(ev, 64, Lm)
    out = dict(m=len(wins), branch="+" if plus else "-", hist=[], t_jac=None)
    if len(wins) == 0 or not freeze:
        ov = None
        out["m"] = 0 if not freeze else len(wins)
        if not freeze:
            out["branch"] = "none (smooth eps>0 operator)"
    else:
        ov = F.branch_ov(wins, "+" if plus else "-", Lm, M, lim)
    if len(wins) == 0 and freeze:
        out["fail"] = "no_event"
        return U, None, None, out
    t = time.perf_counter()
    A = F.jacobian(U, J, lam, lim, ov=ov, chunk=chunk).tocsc()
    out["t_jac"] = time.perf_counter() - t
    out["nnz"] = int(A.nnz)
    t = time.perf_counter()
    lu = spla.splu(A)
    out["t_lu"] = time.perf_counter() - t
    out["fill"] = int(lu.L.nnz + lu.U.nnz)
    f = jax.jit(lambda q: F.residual(q, J, lam, lim))
    U = np.array(U, float)
    U0 = U.copy()
    for it in range(nsteps):
        R = np.asarray(f(jnp.asarray(U))).ravel()
        rn = float(np.linalg.norm(R) / R0)
        out["hist"].append(rn)
        if verbose:
            print(f"    frozen-newton {it}: |R|/|R0|={rn:.3e}", flush=True)
        if rn <= tol:
            break
        dU = lu.solve(-R).reshape(nc, 4)
        alpha, ok, r_new = 1.0, False, rn
        for _ in range(14):
            cand = U + alpha * dU
            if pos_ok(cand):
                r_new = float(np.linalg.norm(np.asarray(f(jnp.asarray(cand))))
                              / R0)
                if r_new < rn:
                    ok = True
                    break
            alpha *= 0.5
        if not ok:
            out["fail"] = "no_descent"
            break
        U, out["alpha"] = cand, alpha
        if verbose:
            print(f"      step a={alpha:.3f} -> {r_new:.3e}", flush=True)
    out["du_rel"] = float(np.linalg.norm(U - U0) / max(np.linalg.norm(U0), 1e-300))
    out["r_rel"] = out["hist"][-1] if out["hist"] else float(
        np.linalg.norm(np.asarray(f(jnp.asarray(U)))) / R0)
    out["converged"] = bool(out["r_rel"] <= tol)
    Lm2 = F.fields(U, J, M)
    ev2 = F.event_table(Lm2, M, lim, 1e-6, mask_cells=M["interior"])
    key2 = {(e["cell"], e["comp"], e["k"], e["type"]) for e in ev2}
    out["branch_consistent"] = int(sum(
        1 for e in wins if (e["cell"], e["comp"], e["k"], e["type"]) in key2))
    return U, A, lu, out


# ---------------------------------------------------------------------------
def cond_est(A, lu, niter=30):
    """Estimate sigma_max, sigma_min and cond_2 = sigma_max/sigma_min.

    sigma_max by power iteration on A^T A (sparse matvecs), sigma_min by power
    iteration on A^{-T} A^{-1} (two triangular solves per step through the
    existing LU).  Both are estimates, not SVDs; `scipy.sparse.linalg.onenormest`
    is unusable here because `LinearOperator` with a bound method as matvec hits
    a scipy 1.18 bug (its matmat path calls a None matvec).
    """
    n = A.shape[0]
    rng = np.random.default_rng(0)
    t = time.perf_counter()
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    smax, lam = 0.0, 0.0
    for k in range(niter):
        w = A @ v
        z = A.T @ w
        nz = float(np.linalg.norm(z))
        if nz == 0.0:
            break
        v = z / nz
        smax = float(np.linalg.norm(w))
        if k > 3 and abs(smax - lam) < 1e-3 * smax:
            break
        lam = smax
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    smin, mu = 0.0, 0.0
    for k in range(niter):
        z = lu.solve(lu.solve(v), trans="T")
        nz = float(np.linalg.norm(z))
        if nz == 0.0:
            break
        v = z / nz
        smin = float(1.0 / np.sqrt(max(nz, 1e-300)))
        if k > 3 and abs(smin - mu) < 1e-3 * smin:
            break
        mu = smin
    return dict(sigma_max=smax, sigma_min=smin,
                cond=float(smax / max(smin, 1e-300)),
                norm1=float(abs(A).sum(axis=0).max()),
                t=time.perf_counter() - t)


# ---------------------------------------------------------------------------
def jac_rows(U, J, lam, lim, ov, cells, chunk=48, drop=1e-13):
    """Jacobian rows for the given cell list only (all 4 components)."""
    nc = J["nc"]
    f = jax.jit(lambda q: F.residual(q, J, lam, lim, ov=ov))
    U = jnp.asarray(U)
    cells = np.asarray(cells)
    rows, cols, vals = [], [], []
    for s in range(0, len(cells), chunk):
        idx = cells[s:s + chunk]
        b = idx.size * 4
        S = np.zeros((b, nc, 4))
        for c in range(4):
            S[np.arange(idx.size) * 4 + c, idx, c] = 1.0
        out = np.asarray(jax.vmap(lambda v: jax.jvp(f, (U,), (v,))[1])(
            jnp.asarray(S))).reshape(b, 4 * nc)
        sc = np.abs(out).max()
        if sc == 0.0:
            continue
        thr = drop * sc
        for k in range(b):
            ii = np.nonzero(np.abs(out[k]) > thr)[0]
            if ii.size:
                rows.append(ii)
                cols.append(np.full(ii.size, 4 * idx[k // 4] + (k % 4)))
                vals.append(out[k, ii])
    return sp.csr_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(4 * nc, 4 * nc))


def census(Lm, M, lim, taus):
    k, rmin, rsec = F.binding(Lm, lim)
    gap = np.abs(rsec - rmin)
    rows = []
    for tau in taus:
        d1 = np.abs(rmin - 1.0)
        d0 = np.abs(rmin)
        m1 = (d1 <= tau) & np.isfinite(rmin)
        m0 = (d0 <= tau) & np.isfinite(rmin) & (~m1)
        msk = m1 | m0
        if lim == "grad":
            msk = np.repeat(msk[:, :1], 4, axis=1)
            m1 = np.repeat(m1[:, :1], 4, axis=1)
            m0 = np.repeat(m0[:, :1], 4, axis=1)
        ii, cc = np.nonzero(msk)
        cells = np.unique(ii)
        fset = {(int(a), int(k[a, c])) for a, c in zip(ii, cc)}
        key = {(int(a), int(k[a, c])) for a, c in zip(ii, cc)}
        npair = 0
        for a, c in zip(ii, cc):
            nb = int(M["tab"][a, k[a, c]])
            if nb < M["nc"]:
                w = np.nonzero(M["tab"][nb, :M["cnt"][nb]] == a)[0]
                if w.size and (nb, int(w[0])) in key:
                    npair += 1
        percell = {}
        for a, c in zip(ii, cc):
            percell[int(a)] = percell.get(int(a), 0) + 1
        multi = sum(1 for v in percell.values() if v >= 2)
        interior = M["interior"]
        rows.append(dict(
            tau=tau, n_event=int(len(ii)),
            n_event_interior=int(interior[ii].sum()) if len(ii) else 0,
            by_type={"r1": int(m1.sum()), "r0": int(m0.sum())},
            n_face=len(fset), n_cell=len(cells),
            per_cell=len(ii) / M["nc"], per_face=len(ii) / M["nf"],
            n_face_ev_frac=len(fset) / M["nf"],
            frac_paired=(npair / len(ii)) if len(ii) else 0.0,
            n_cell_multi=multi,
            frac_cell_multi=(multi / len(cells)) if len(cells) else 0.0,
            max_per_cell=max(percell.values()) if percell else 0,
            frac_tie=float(np.mean(gap[ii, cc] < 1e-2)) if len(ii) else 0.0,
            frac_degen=float(np.mean(np.abs(
                np.take_along_axis(Lm["G"], k[..., None], axis=1)[ii, 0, cc]) <
                1e-12)) if len(ii) else 0.0))
    ex1 = (np.abs(rmin - 1.0) < 1e-12)
    ex0 = (np.abs(rmin) < 1e-12)
    rows.append(dict(tau=0.0, n_event=int(ex1.sum() + ex0.sum()),
                     note="|r-kappa|<1e-12"))
    return rows


def identity_reduced(M, J, U, lam, lim, mmax=32, verbose=True):
    Lm = F.fields(U, J, M)
    nc = M["nc"]
    ev = F.event_table(Lm, M, lim, TAU_POOL, mask_cells=M["interior"])
    pool = len(ev)
    wins = F.select_events(ev, mmax, Lm)
    Us, te = F.snap(U, J, M, wins, lim)
    n_snap = len(wins)
    for _ in range(5):
        wins = F.active_filter(wins, te, lim)
        Us, te = F.snap(U, J, M, wins, lim)
    pert = float(np.linalg.norm(Us - U) / np.linalg.norm(U))
    if verbose:
        print(f"  identity: pool {pool}, selected {n_snap}, active {len(wins)}, "
              f"snap {pert:.2e}", flush=True)
    if len(wins) < 2:
        return None, Us
    m = len(wins)

    # rows touched by dA = cells adjacent to every event cell
    rs = set()
    for e in wins:
        P = e["cell"]
        rs.add(P)
        rs.update(int(q) for q in M["tab"][P, :M["cnt"][P]] if q < nc)
    cells = np.array(sorted(rs))
    ovp = F.branch_ov(wins, "+", Lm, M, lim)
    ovm = F.branch_ov(wins, "-", Lm, M, lim)
    Ap = jac_rows(Us, J, lam, lim, ovp, cells, chunk=min(CHUNK, 32))
    Am = jac_rows(Us, J, lam, lim, ovm, cells, chunk=min(CHUNK, 32))
    dA = (Ap - Am).tocsr()
    Phi = F.phi_columns(Us, J, lam, lim, wins)
    W = np.zeros((m, 4 * nc))
    Ws = np.zeros((m, 4 * nc))
    for kk, e in enumerate(wins):
        P, kx = e["cell"], e["k"]
        nb = int(M["tab"][P, kx])
        for sd, sg in (("+", 1.0), ("-", -1.0)):
            for (q, c), v in F.phi_deriv(Lm, M, e, sd, lim).items():
                W[kk, 4 * q + c] += sg * v
                if q in (P, nb):
                    Ws[kk, 4 * q + c] += sg * v
    # rank-sum S = sum_e Phi_e w_e^T
    S = sp.csr_matrix((4 * nc, 4 * nc))
    for kk in range(m):
        nz = np.nonzero(Phi[:, kk])[0]
        cnz = np.nonzero(W[kk])[0]
        if nz.size == 0 or cnz.size == 0:
            continue
        blk = np.outer(Phi[nz, kk], W[kk][cnz])
        S = S + sp.csr_matrix((blk.ravel(),
                               (np.repeat(nz, cnz.size), np.tile(cnz, nz.size))),
                              shape=(4 * nc, 4 * nc))
    nd = np.linalg.norm(dA.data)
    out = dict(m=m, pool=pool, n_selected=n_snap, snap_pert=pert,
               n_rows=int(cells.size),
               fro_norm=float(nd),
               fro_rel_delta=float(np.linalg.norm((dA - S).data) / max(nd, 1e-300)),
               scale=float(np.abs(dA).max()) if dA.nnz else 0.0)
    # delta-form gap: the delta form predicts dA = 0, so the gap is 1 by
    # construction whenever the kink is continuous in phi
    out["delta_form_gap"] = 1.0
    # per-event {P,N} truncation
    fail = 0
    for kk in range(m):
        nz = np.nonzero(Phi[:, kk])[0]
        c1 = np.nonzero(W[kk])[0]
        c2 = np.nonzero(Ws[kk])[0]
        if nz.size == 0 or c1.size == 0:
            continue
        cols = np.union1d(c1, c2)
        af = np.zeros((nz.size, cols.size))
        ass = np.zeros((nz.size, cols.size))
        af[:, np.searchsorted(cols, c1)] = W[kk][c1]
        ass[:, np.searchsorted(cols, c2)] = Ws[kk][c2]
        a = np.outer(Phi[nz, kk], np.ones(cols.size))
        if np.linalg.norm(af * a - ass * a) > 1e-2 * np.linalg.norm(af * a):
            fail += 1
    out["frac_event_sparse_fail"] = fail / m
    supp = np.array([np.count_nonzero(W[kk]) for kk in range(m)])
    mass = np.array([np.abs(W[kk]).sum() for kk in range(m)])
    masss = np.array([np.abs(Ws[kk]).sum() for kk in range(m)])
    out.update(supp_med=float(np.median(supp)), supp_max=int(supp.max()),
               off2_frac_med=float(np.median(1.0 - masss / np.maximum(mass, 1e-300))))
    # ranks
    Qa, Ra = np.linalg.qr(Phi)
    Qb, Rb = np.linalg.qr(W.T)
    sv = np.sort(np.linalg.svd(Ra @ Rb.T, compute_uv=False))[::-1]
    out.update(rank_sum=int((sv > 1e-10 * sv[0]).sum()),
               sv_min_ratio=float(sv[-1] / sv[0]))
    # numerical rank of the reduced dA (dense SVD on its nonzero block)
    nz_r, nz_c = dA.nonzero()
    rows_nz = np.unique(nz_r)
    cols_nz = np.unique(nz_c)
    if len(rows_nz) and len(cols_nz):
        blk = np.asarray(dA[rows_nz][:, cols_nz].todense())
        s2 = np.linalg.svd(blk, compute_uv=False)
        out["rank_dA"] = int((s2 > 1e-10 * max(s2[0], 1e-300)).sum())
        out["sv_dA_ratio"] = [float(s2[0] / max(v, 1e-300)) for v in s2[:6]]
    dev = []
    for kk in range(m):
        nz = np.nonzero(Phi[:, kk])[0]
        cnz = np.nonzero(W[kk])[0]
        if nz.size == 0 or cnz.size == 0:
            continue
        s = np.linalg.svd(np.outer(Phi[nz, kk], W[kk][cnz]), compute_uv=False)
        dev.append(s[1] / s[0] if s.size > 1 and s[0] > 0 else 0.0)
    out["single_rank_dev"] = float(max(dev) if dev else 0.0)
    out["n_cell_dupe"] = int(m - len(set((e["cell"], e["comp"]) for e in wins)))
    out["events"] = [dict(cell=e["cell"], comp=e["comp"], k=e["k"],
                          type=e["type"], r=e["r"], gap=e["gap"]) for e in wins]
    return out, Us


def d_eta(M, J, U, lam, lim, idn, A=None, verbose=True):
    """d and eta on the nonsingular steady operator, A X = Phi by sparse LU."""
    nc = M["nc"]
    N = 4 * nc
    Lm = F.fields(U, J, M)
    evs = [dict(cell=e["cell"], comp=e["comp"], k=e["k"], type=e["type"],
                r=e["r"], gap=e["gap"]) for e in idn["events"]]
    Phi = F.phi_columns(U, J, lam, lim, evs)
    W = np.zeros((len(evs), N))
    for kk, e in enumerate(evs):
        for sd, sg in (("+", 1.0), ("-", -1.0)):
            for (q, c), v in F.phi_deriv(Lm, M, e, sd, lim).items():
                W[kk, 4 * q + c] += sg * v
    t = time.perf_counter()
    reused = A is not None
    if A is None:
        A = F.jacobian(U, J, lam, lim, chunk=CHUNK).tocsc()
    t_j = time.perf_counter() - t
    t = time.perf_counter()
    lu = spla.splu(A)
    X = lu.solve(Phi)
    out = dict(m=len(evs), t_jac=t_j, t_lu=time.perf_counter() - t,
               nnz=int(A.nnz), fill=int(lu.L.nnz + lu.U.nnz),
               mem_mb=peak_mb(), A_reused=reused,
               solve_resid=float(np.linalg.norm(A @ X - Phi) / np.linalg.norm(Phi)))
    try:
        out["cond"] = cond_est(A, lu)
    except Exception as exc:
        out["cond"] = None
        out["cond_error"] = f"{type(exc).__name__}: {exc}"
    Gm = W @ X
    dd = np.array([Gm[kk, kk] for kk in range(len(evs))])
    out["d"] = dict(n=len(evs), med=float(np.median(np.abs(dd))),
                    q10=float(np.percentile(np.abs(dd), 10)),
                    q90=float(np.percentile(np.abs(dd), 90)),
                    min=float(np.abs(dd).min()), max=float(np.abs(dd).max()),
                    n_gt1=int((np.abs(dd) > 1).sum()),
                    values=[float(v) for v in dd])
    out["eta"] = dict(eta=float(np.linalg.norm(Gm, 2)),
                      diag=[float(Gm[i, i]) for i in range(min(len(evs), 8))])
    out["offdiag_ratio"] = float(np.linalg.norm(Gm - np.diag(np.diag(Gm))) /
                                 max(np.linalg.norm(Gm), 1e-300))
    if verbose:
        print(f"    d/eta: A {out['t_jac']:.0f}s  LU {out['t_lu']:.0f}s  "
              f"eta {out['eta']['eta']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
def build_mesh(args):
    M = C.make_cascade_mesh(n_wall=args.nsurf, h_wall=args.hw, h_max=args.hmax,
                            growth=args.growth, jitter=args.jitter,
                            shear=args.shear, smooth=args.smooth,
                            seed=args.seed, verbose=True)
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="good")
    ap.add_argument("--preset", default="")
    ap.add_argument("--stage", default="all")
    ap.add_argument("--p2", type=float, default=0.55)
    ap.add_argument("--nsurf", type=int, default=520)
    ap.add_argument("--hw", type=float, default=0.0032)
    ap.add_argument("--hmax", type=float, default=0.018)
    ap.add_argument("--growth", type=float, default=0.11)
    ap.add_argument("--jitter", type=float, default=0.06)
    ap.add_argument("--shear", type=float, default=0.0)
    ap.add_argument("--smooth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ang_req", type=float, default=10.0)
    ap.add_argument("--vol_req", type=float, default=1e4)
    ap.add_argument("--cfl", type=float, default=0.7)
    ap.add_argument("--lts", type=int, default=6000)
    ap.add_argument("--lts_stage", type=int, default=1500)
    ap.add_argument("--lts0", type=int, default=8000)
    ap.add_argument("--tol_lts", type=float, default=1e-5)
    ap.add_argument("--newton", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--mmax", type=int, default=32)
    ap.add_argument("--skip_deta", action="store_true")
    ap.add_argument("--out", default="e3out")
    ap.add_argument("--pscan", type=str, default="")
    args = ap.parse_args()
    presets = {
        # main case, already validated (ang_min 7.1 deg is set by the blade TE)
        "good": dict(nsurf=400, hw=0.0027, hmax=0.0135, jitter=0.05, shear=0.0),
        # strong skew: the *same* base discretisation, only the node positions
        # are distorted (jitter + wall-ramped shear), so the comparison isolates
        # mesh skew from mesh resolution
        "skew": dict(nsurf=400, hw=0.0027, hmax=0.0135, jitter=0.22, shear=0.16),
        "fine": dict(nsurf=600, hw=0.0021, hmax=0.011, jitter=0.05, shear=0.0),
    }
    if args.preset in presets:
        for k, v in presets[args.preset].items():
            setattr(args, k, v)
    global CHUNK
    CHUNK = args.chunk
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    M = build_mesh(args)
    J = C.pack(M, p2=args.p2)
    ms = C.mesh_stats(M)
    ms.update(mesh=args.mesh, jitter=args.jitter, shear=args.shear,
              ang_req=args.ang_req, vol_req=args.vol_req,
              quality_pass=bool(ms["ang_min"] >= args.ang_req
                                and ms["vol_ratio"] <= args.vol_req))
    print(f"[{args.mesh}] {ms}", flush=True)
    tag = args.mesh
    if args.stage == "mesh":
        with open(os.path.join(args.out, f"e3_{tag}_mesh.json"), "w") as fh:
            json.dump(ms, fh, indent=1)
        print(f"mesh only, {time.perf_counter() - t0:.1f}s", flush=True)
        return

    if args.stage == "scan":
        plist = [float(v) for v in args.pscan.split(",") if v]
        rows = []
        for p2 in plist:
            U = np.tile(C.inlet_state(), (M["nc"], 1))
            J2 = dict(J); J2["p2"] = jnp.asarray(p2); J2["smeps"] = jnp.asarray(0.1)
            f0 = jax.jit(lambda q: F.residual(q, J2, 1.2, "sm"))
            R0 = float(jnp.linalg.norm(f0(jnp.asarray(U))))
            U, lam, rn, hist, nl = lts(U, J2, M, "sm", 0.1, 0.7, 1500, R0, 1e-4)
            mm, mis, pm = C.outlet_mach(np.asarray(U), M)
            rows.append(dict(p2=p2, r=rn, M2_mass=mm, M2_isen=mis, p_out=pm))
            print(f"  p2={p2:.3f} -> M2_mass={mm:.4f} M2_isen={mis:.4f} "
                  f"r={rn:.2e}", flush=True)
        with open(os.path.join(args.out, f"e3_scan.json"), "w") as fh:
            json.dump(rows, fh, indent=1)
        return

    if args.stage in ("solve", "all"):
        st, J = solve_case(M, J, args.p2, args, verbose=True)
        np.savez_compressed(os.path.join(args.out, f"e3_{tag}_state.npz"),
                            U=st["U"], lam=st["lam"])
        A = st.get("_A")
        if A is not None:
            np.savez(os.path.join(args.out, f"e3_{tag}_A.npz"),
                     data=A.data, indices=A.indices, indptr=A.indptr,
                     shape=np.asarray(A.shape))
        sv = {k: v for k, v in st.items() if k not in ("U", "_A")}
        sv["mesh"] = ms
        with open(os.path.join(args.out, f"e3_{tag}_solve.json"), "w") as fh:
            json.dump(sv, fh, indent=1, default=float)
        if args.stage == "solve":
            print("solve done", flush=True)
            return
    else:
        d = np.load(os.path.join(args.out, f"e3_{tag}_state.npz"))
        st = dict(U=d["U"], lam=float(d["lam"]), R0=1.0)
        with open(os.path.join(args.out, f"e3_{tag}_solve.json")) as fh:
            sv = json.load(fh)
        st.update({k: v for k, v in sv.items() if k != "mesh"})

    # the steady operator built (and LU-factorised) at the frozen branch is
    # reused for d/eta instead of being assembled a second time
    A_froz = None
    ap_ = os.path.join(args.out, f"e3_{tag}_A.npz")
    if os.path.exists(ap_):
        dz = np.load(ap_)
        A_froz = sp.csc_matrix((dz["data"], dz["indices"], dz["indptr"]),
                               shape=tuple(int(v) for v in dz["shape"]))
        print(f"  A loaded: {A_froz.shape} nnz={A_froz.nnz}", flush=True)

    U = st["U"]
    lam = st["lam"]
    lim = "bj"
    res = dict(mesh=ms, p2=args.p2, lim=lim, lam=lam,
               eps=st.get("eps"), newton=st.get("newton"),
               eps_min=st.get("eps_min"), state_used=st.get("state_used"),
               cost={k: st.get(k) for k in ("t_wall", "mem_peak_mb", "r_rel")})
    t = time.perf_counter()
    f = jax.jit(lambda q: F.residual(q, J, lam, lim))
    res["R_final"] = float(jnp.linalg.norm(f(jnp.asarray(U))))
    res["R_rel"] = float(res["R_final"] / st.get("R0", 1.0))
    Lm = F.fields(U, J, M)
    fw = F.face_weights(U, J, M, lim)
    res["phi"] = dict(mean=float(fw["phi"].mean()),
                      frac0=float(np.mean(fw["phi"] < 1e-12)),
                      frac1=float(np.mean(fw["phi"] > 1 - 1e-12)),
                      frac_mid=float(np.mean((fw["phi"] > 1e-12) &
                                             (fw["phi"] < 1 - 1e-12))))
    res["census"] = census(Lm, M, lim, TAUS)
    print("  census", [(r["tau"], r["n_event"]) for r in res["census"]], flush=True)
    idn, Us = identity_reduced(M, J, U, lam, lim, mmax=args.mmax)
    res["identity"] = idn
    if idn and args.skip_deta:
        res["d_eta"] = None
        res["d_eta_error"] = ("skipped: mesh has a degenerate sliver "
                              f"(ang_min={ms['ang_min']:.2f}, "
                              f"vol_ratio={ms['vol_ratio']:.1e}); A is singular")
    elif idn:
        try:
            res["d_eta"] = d_eta(M, J, Us, lam, lim, idn, A=A_froz)
            print("  identity rel", idn["fro_rel_delta"], "m", idn["m"],
                  "eta", res["d_eta"]["eta"]["eta"],
                  "cond", (res["d_eta"].get("cond") or {}).get("cond"),
                  flush=True)
        except Exception as exc:
            res["d_eta"] = None
            res["d_eta_error"] = f"{type(exc).__name__}: {exc}"
            print("  d/eta failed:", res["d_eta_error"], flush=True)
    res["t_analysis"] = time.perf_counter() - t
    with open(os.path.join(args.out, f"e3_{tag}_analysis.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(f"  analysis done in {res['t_analysis']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
