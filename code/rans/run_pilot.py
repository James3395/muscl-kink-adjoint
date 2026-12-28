"""2D differentiable-FVM pilot driver.

Stages
  smoke   : tiny grid sanity checks + timings
  run     : implicit BDF1 + Newton on the 2D Riemann problem, dump state/timings
  analyse : limiter-kink census, rank-sum identity, d and eta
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

import fvm2d as F

GAMMA = F.GAMMA


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------------------------
# initial condition: 2D Riemann problem (Lax-Liu configuration 3)
# ---------------------------------------------------------------------------
def ic_riemann3(nx, ny, symbreak=1e-7):
    """Four-quadrant converging compression (weak-transonic 2D Riemann problem).
    All states are O(1) (p in [0.8,1.0]) so no near-vacuum stiffness; the four
    opposing streams collide and produce two curved shocks + a contact."""
    U = np.zeros((nx, ny, 4))
    x = (np.arange(nx)[:, None] + 0.5) / nx
    y = (np.arange(ny)[None, :] + 0.5) / ny
    quads = {
        (0, 0): (1.00, 0.8, 0.8, 1.0),
        (1, 0): (0.70, -0.8, 0.8, 0.5),
        (1, 1): (0.70, -0.8, -0.8, 0.5),
        (0, 1): (1.00, 0.8, -0.8, 1.0),
    }
    for (qx, qy), (rho, u, v, p) in quads.items():
        m = ((x > 0.5) == bool(qx)) & ((y > 0.5) == bool(qy))
        m = np.broadcast_to(m, (nx, ny))
        U[..., 0][m] = rho
        U[..., 1][m] = rho * u
        U[..., 2][m] = rho * v
        U[..., 3][m] = p / (GAMMA - 1.0) + 0.5 * rho * (u * u + v * v)
    # deterministic O(1e-7) symmetry breaking: removes the exact a=0 / a=b ties
    # that the symmetric Riemann data would otherwise create on the symmetry
    # lines (those make the limiter's generalised Jacobian a singleton)
    if symbreak:
        U = U * (1.0 + symbreak * np.sin(2 * np.pi * x + 0.3) * np.cos(2 * np.pi * y + 0.7))[..., None]
    return U


def max_speed(U):
    rho, u, v, p = F.prim(jnp.asarray(U))
    return float(jnp.max(jnp.abs(u) + jnp.sqrt(GAMMA * p / rho)))


# ---------------------------------------------------------------------------
# implicit BDF1 + Newton
# ---------------------------------------------------------------------------
def lam_now(U):
    rho, u, v, p = F.prim(U)
    c = jnp.sqrt(GAMMA * p / rho)
    return float(jnp.max(jnp.sqrt(u * u + v * v) + c))


def _pos_ok(Un):
    rho = Un[..., 0]
    E = Un[..., 3]
    u = Un[..., 1] / rho
    v = Un[..., 2] / rho
    p = (GAMMA - 1.0) * (E - 0.5 * rho * (u * u + v * v))
    return bool(jnp.all(rho > 1e-9) and jnp.all(p > 1e-9))


def solve(nx, ny, lim, t_end, cfl, tol=1e-8, maxit=20, t_switch=0.02, verbose=True):
    """Phase A: explicit SSP-RK3 from the piecewise constant IC up to t_switch
    (the grid-scale discontinuity of the IC makes the implicit system too
    stiff for Newton; this is standard startup practice and is reported
    separately).  Phase B: implicit BDF1 + Newton with backtracking line
    search, which is the phase whose cost the E1/E3 model uses."""
    dx = dy = 1.0 / nx
    U0 = ic_riemann3(nx, ny)
    lam_phys = max_speed(U0)
    lam = 1.5 * lam_phys
    Rf = jax.jit(lambda q, lm: F.residual(q, dx, dy, lm, lim))
    U = jnp.asarray(U0.copy())
    Rf(U, lam).block_until_ready()

    stats = dict(nx=nx, ny=ny, lim=lim, t_end=t_end, cfl=cfl, tol=tol,
                 lam=lam, lam_phys=lam_phys, steps=[], t_jac_total=0.0,
                 t_lu_total=0.0, t_res_total=0.0, newton_total=0,
                 ls_alpha_min=1.0)
    t0 = time.perf_counter()
    # ---------------- phase A: explicit startup --------------------------
    dt_exp = 0.25 * (1.0 / nx) / (2.0 * lam)
    n_exp = int(np.ceil(t_switch / dt_exp))
    for n in range(n_exp):
        lm = 1.2 * lam_now(U)
        k1 = Rf(U, lm)
        k2 = Rf(U + dt_exp * k1, lm)
        k3 = Rf(U + 0.25 * dt_exp * (k1 + k2), lm)
        U = U + dt_exp / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3)
    jax.block_until_ready(U)
    t_start = n_exp * dt_exp
    stats["t_startup"] = time.perf_counter() - t0
    stats["n_exp"] = n_exp
    stats["t_start"] = t_start
    lam = 1.2 * lam_now(U)
    stats["lam_switch"] = lam
    stats["res_at_switch"] = float(jnp.linalg.norm(Rf(U, lam)))

    # ---------------- implicit phase -------------------------------------
    dt_max = cfl * (1.0 / nx) / (2.0 * lam_phys)
    dt = dt_max
    t_cur = t_start
    step = 0
    nfail = 0
    stats["dt_max"] = dt_max
    stats["nfail"] = 0
    while t_cur < t_end - 1e-14 and step < 400:
        dt = min(dt, t_end - t_cur)
        Uold = U
        F0 = None
        its = 0
        conv = False
        info = dict(step=step, dt=dt, its=0, t_jac=0.0, t_lu=0.0, t_res=0.0)
        lam = max(lam, 1.2 * lam_now(U))
        stats["lam_final"] = lam
        for it in range(maxit):
            t = time.perf_counter()
            R = Rf(U, lam)
            R.block_until_ready()
            Fv = (U - Uold) / dt + R
            f0 = float(jnp.linalg.norm(Fv))
            info["t_res"] += time.perf_counter() - t
            if F0 is None:
                F0 = f0
            if not np.isfinite(f0):
                break
            if f0 <= tol * F0 or f0 < 1e-13:
                conv = True
                break
            t = time.perf_counter()
            blk = F.jac_blocks(U, dx, dy, lam, lim)
            A = F.blocks_to_csr(blk, nx, ny)
            info["t_jac"] += time.perf_counter() - t
            t = time.perf_counter()
            M = A + sp.identity(A.shape[0], format="csr") / dt
            lu = spla.splu(M.tocsc())
            dU = jnp.asarray(lu.solve(-np.asarray(Fv).reshape(-1)).reshape(nx, ny, 4))
            info["t_lu"] += time.perf_counter() - t
            if not bool(jnp.all(jnp.isfinite(dU))):
                break
            relmax = float(jnp.max(jnp.abs(dU)) / jnp.max(jnp.abs(U)))
            alpha = min(1.0, 0.25 / max(relmax, 1e-30))
            t = time.perf_counter()
            ok = False
            for _ in range(16):
                Ut = U + alpha * dU
                if _pos_ok(Ut):
                    Ft = float(jnp.linalg.norm((Ut - Uold) / dt + Rf(Ut, lam)))
                    if Ft < (1.0 - 1e-4 * alpha) * f0:
                        ok = True
                        break
                alpha *= 0.5
            info["t_res"] += time.perf_counter() - t
            stats["ls_alpha_min"] = min(stats["ls_alpha_min"], alpha)
            if not ok:
                break
            U = U + alpha * dU
            its += 1
        info["its"] = its
        info["res_rel"] = f0 / F0
        info["conv"] = conv
        if conv:
            stats["steps"].append(info)
            t_cur += dt
            step += 1
            nfail = 0
            dt = min(dt_max, dt * 1.2)
            if dt < 0.02 * dt_max:      # dt collapse: the implicit step is
                stats["dt_collapse"] = t_cur   # not making progress, stop
                break
            if verbose:
                print(f"  step {step} t={t_cur:.4f} dt={info['dt']:.2e} its={its} "
                      f"|F|/|F0|={info['res_rel']:.2e} jac={info['t_jac']:.2f}s "
                      f"lu={info['t_lu']:.2f}s", flush=True)
        else:
            stats["steps"].append(info)
            U = Uold
            dt *= 0.5
            nfail += 1
            stats["nfail"] += 1
            if nfail > 8:
                stats["give_up_at_t"] = t_cur
                print(f"  !! Newton stalled at t={t_cur}, stop here", flush=True)
                break
        stats["newton_total"] += its
        stats["t_jac_total"] += info["t_jac"]
        stats["t_lu_total"] += info["t_lu"]
        stats["t_res_total"] += info["t_res"]
    stats["nstep"] = step
    stats["t_wall"] = time.perf_counter() - t0
    stats["mem_peak_mb"] = peak_mb()
    stats["U"] = U
    stats["lam"] = lam
    return stats


# ---------------------------------------------------------------------------
# per-event quantities
# ---------------------------------------------------------------------------
def event_list(rf, lim, tau):
    """All (dir, comp, i, j, type, r) with |r-kappa| <= tau."""
    out = []
    for name in ("x", "y"):
        r = rf[name]["r"]
        a = rf[name]["a"]
        b = rf[name]["b"]
        ok = np.isfinite(r)
        types = {}
        types["r0"] = ok & (np.abs(r) <= tau) & (b > 0.0)
        if lim == "minmod":
            # the r=1 kink only exists on the a=b>0 branch (a=b<0 is locally s==0)
            types["r1"] = ok & (np.abs(r - 1.0) <= tau) & (a * b > 0.0) & (b > 0.0)
        types["rinf"] = ok & (np.abs(b) <= tau * np.abs(a)) & (a > 0.0)
        for tname, m in types.items():
            ii, jj, cc = np.nonzero(m)
            for i, j, c in zip(ii, jj, cc):
                kappa = {"r0": 0.0, "r1": 1.0, "rinf": np.inf}[tname]
                dist = np.inf if tname == "rinf" else abs(r[i, j, c] - kappa)
                out.append(dict(dir=name, comp=int(c), i=int(i), j=int(j),
                                type=tname, r=float(r[i, j, c]),
                                a=float(a[i, j, c]), b=float(b[i, j, c]),
                                dist=float(dist)))
    return out


def build_ov(events, nx, ny, side):
    """side in {'+','-'}: override arrays for the given event list."""
    masks = {d: np.zeros((nx, ny, 4), bool) for d in ("x", "y")}
    ca = {d: np.zeros((nx, ny, 4)) for d in ("x", "y")}
    cb = {d: np.zeros((nx, ny, 4)) for d in ("x", "y")}
    for e in events:
        key = (limiter_name, e["type"])
        cp, cm = F.KINK_COEF[key]
        c = cp if side == "+" else cm
        d = e["dir"]
        i, j, k = e["i"], e["j"], e["comp"]
        masks[d][i, j, k] = True
        ca[d][i, j, k] = c[0]
        cb[d][i, j, k] = c[1]
    return tuple((jnp.asarray(masks[d]), jnp.asarray(ca[d]), jnp.asarray(cb[d]))
                 for d in ("x", "y"))


def slope_fields(U, lim):
    U = jnp.asarray(U)
    ax = U - jnp.roll(U, 1, axis=0)
    bx = jnp.roll(U, -1, axis=0) - U
    ay = U - jnp.roll(U, 1, axis=1)
    by = jnp.roll(U, -1, axis=1) - U
    return (F.slope(ax, bx, lim), F.slope(ay, by, lim))


def snap_events(U, ev_sel, nx, ny, niter=8):
    """Push the selected r_e exactly onto their kink value kappa by a minimum
    norm perturbation (Newton on r_e(U)-kappa=0).  Returns the perturbed state."""
    U = np.array(U, dtype=float)
    m = len(ev_sel)
    dU = np.zeros(4 * nx * ny)
    for _ in range(niter):
        rf = F.r_fields(U)
        G = sp.lil_matrix((m, 4 * nx * ny))
        tgt = np.zeros(m)
        for k, e in enumerate(ev_sel):
            d, i, j, c = e["dir"], e["i"], e["j"], e["comp"]
            a = rf[d]["a"][i, j, c]
            b = rf[d]["b"][i, j, c]
            kap = {"r0": 0.0, "r1": 1.0}[e["type"]]
            tgt[k] = kap - a / b
            gc = 1.0 / b + a / (b * b)
            gp = -1.0 / b
            gn = -a / (b * b)
            if d == "x":
                slots = (((i, j), gc), (((i - 1) % nx, j), gp), (((i + 1) % nx, j), gn))
            else:
                slots = (((i, j), gc), ((i, (j - 1) % ny), gp), ((i, (j + 1) % ny), gn))
            for (ci, cj), v in slots:
                G[k, 4 * (ci * ny + cj) + c] += v
        G = G.tocsr()
        GG = (G @ G.T).toarray()
        reg = 1e-12 * np.trace(GG) / max(m, 1)
        dU = np.asarray(G.T @ np.linalg.solve(GG + reg * np.eye(m), tgt)).ravel()
        U = U + dU.reshape(nx, ny, 4)
    rf = F.r_fields(U)
    dist = []
    for e in ev_sel:
        r = rf[e["dir"]]["r"][e["i"], e["j"], e["comp"]]
        kap = {"r0": 0.0, "r1": 1.0}[e["type"]]
        dist.append(abs(r - kap))
    return U, float(np.linalg.norm(dU) / np.linalg.norm(U)), float(max(dist))


# ---------------------------------------------------------------------------
def analyse(U, nx, ny, lim, lam, tau_list, max_events, out_prefix, dt_reg=1e-3):
    dx = dy = 1.0 / nx
    U = jnp.asarray(U)
    Un = np.asarray(U)
    res = {}

    # ---- 0. flow diagnostics (shock evidence) ---------------------------
    rho, u, v, p = F.prim(U)
    rho, u, v, p = (np.asarray(z) for z in (rho, u, v, p))
    c = np.sqrt(GAMMA * p / rho)
    jump = 0
    for ax in (0, 1):
        dp = np.abs(np.roll(p, -1, axis=ax) - p) / np.minimum(
            np.roll(p, -1, axis=ax), p)
        jump += int((dp > 0.2).sum())
    res["flow"] = dict(max_mach=float(((np.hypot(u, v) / c)).max()),
                       min_rho=float(rho.min()), max_rho=float(rho.max()),
                       min_p=float(p.min()), max_p=float(p.max()),
                       n_cell_strong_jump=int(jump))

    # ---- 1. census ------------------------------------------------------
    rf = F.r_fields(Un)
    nanfrac = float(np.mean(~np.isfinite(rf["x"]["r"])))
    census = []
    for tau in tau_list:
        cnt = {}
        for tname in ("r0", "r1", "rinf"):
            if tname == "r1" and lim != "minmod":
                cnt[tname] = 0
                continue
            cnt[tname] = 0
        ev = event_list(rf, lim, tau)
        for e in ev:
            cnt[e["type"]] += 1
        ntot = len(ev)
        percell = np.zeros((nx, ny))
        for e in ev:
            percell[e["i"], e["j"]] += 1
        nface = 0
        face_set = set()
        for e in ev:
            i, j = e["i"], e["j"]
            if e["dir"] == "x":
                face_set.add(((i, j), "xp"))
                face_set.add((((i - 1) % nx, j), "xp"))
            else:
                face_set.add(((i, j), "yp"))
                face_set.add(((i, (j - 1) % ny), "yp"))
        census.append(dict(tau=tau, n_event=ntot, by_type=cnt,
                           per_cell_mean=float(percell.mean()),
                           per_cell_hist={str(k): int(v) for k, v in
                                          zip(*np.unique(percell, return_counts=True))},
                           n_cell_multi=int((percell >= 2).sum()),
                           n_face=int(len(face_set)),
                           density_per_cell=float(percell.mean()),
                           nan_frac=nanfrac))
    act = {d: float(F.limiter_active(rf[d], lim).mean()) for d in ("x", "y")}
    res["census"] = census
    res["limiter_active_frac"] = act

    # ---- 2/3. events, rank-sum identity, d, eta -------------------------
    ev = event_list(rf, lim, 1e-2)
    ev = [e for e in ev if np.isfinite(e["dist"])]      # finite kappa only
    ev = [e for e in ev if abs(e["b"]) > 1e-8]          # drop degenerate b~0
    ev.sort(key=lambda e: e["dist"])
    seen, ded = set(), []
    for e in ev:                                        # one event per (cell,dir,comp)
        k = (e["dir"], e["comp"], e["i"], e["j"])
        if k in seen:
            continue
        seen.add(k)
        ded.append(e)
    ev = ded
    ev_sel = ev[:max_events]
    res["n_event_tau1e-2"] = len(ev)
    res["n_event_used"] = len(ev_sel)
    global limiter_name
    limiter_name = lim
    if not ev_sel:
        res["identity"] = None
        return res

    Us, pert, dmax = snap_events(Un, ev_sel, nx, ny, niter=8)
    # keep only events that actually landed on the kink; a conflicting pair of
    # constraints cannot both be satisfied, and mixing them destroys the
    # machine-precision identity check
    rf_s = F.r_fields(Us)
    def _dist(e):
        r = rf_s[e["dir"]]["r"][e["i"], e["j"], e["comp"]]
        return abs(r - {"r0": 0.0, "r1": 1.0}[e["type"]])
    good = [e for e in ev_sel if _dist(e) <= 1e-10]
    if len(good) < 8:
        good = sorted(ev_sel, key=_dist)[:8]
    dropped = len(ev_sel) - len(good)
    if dropped:
        ev_sel = good
        Us, pert, dmax = snap_events(Us, ev_sel, nx, ny, niter=8)
    res["snap"] = dict(pert_rel=pert, max_dist_after=dmax, n=len(ev_sel),
                       n_dropped=dropped,
                       dist_before=sorted(e["dist"] for e in ev_sel),
                       pos_ok=_pos_ok(jnp.asarray(Us)))
    U = jnp.asarray(Us)
    Un = Us
    rf = F.r_fields(Un)
    for e in ev_sel:
        d, i, j, c = e["dir"], e["i"], e["j"], e["comp"]
        e["a"] = float(rf[d]["a"][i, j, c])
        e["b"] = float(rf[d]["b"][i, j, c])
        e["r"] = float(rf[d]["r"][i, j, c])
        e["dist"] = abs(e["r"] - {"r0": 0.0, "r1": 1.0}[e["type"]])

    ovp_x, ovp_y = build_ov(ev_sel, nx, ny, "+")
    ovm_x, ovm_y = build_ov(ev_sel, nx, ny, "-")
    Ap = F.blocks_to_csr(F.jac_blocks(U, dx, dy, lam, lim, ovp_x, ovp_y), nx, ny)
    Am = F.blocks_to_csr(F.jac_blocks(U, dx, dy, lam, lim, ovm_x, ovm_y), nx, ny)
    dA = (Ap - Am).tocsr()

    # Phi_s = dR/ds at each event, via the slope-injection path
    sx0, sy0 = slope_fields(U, lim)
    Phi_s = np.zeros((4 * nx * ny, len(ev_sel)))
    for k, e in enumerate(ev_sel):
        one = jnp.zeros((nx, ny, 4))
        one = one.at[e["i"], e["j"], e["comp"]].set(1.0)
        if e["dir"] == "x":
            g = lambda t: F.residual(U, dx, dy, lam, lim, sx_ext=sx0 + t * one)
        else:
            g = lambda t: F.residual(U, dx, dy, lam, lim, sy_ext=sy0 + t * one)
        Phi_s[:, k] = np.asarray(jax.jvp(g, (0.0,), (1.0,))[1]).reshape(-1)

    # rank-one sum  sum_e Phi_e w_e^T  with  Phi_e = dR/ds_e,  w_e = jump of
    # the slope derivative  w_e = dca*(e_i-e_{i-1}) + dcb*(e_{i+1}-e_i)
    # (equivalently delta_e * b_e * grad r_e, i.e. the doc's delta Phi w^T)
    Phi = Phi_s.copy()
    Wt = np.zeros((len(ev_sel), 4 * nx * ny))
    Sr, Sc, Sv = [], [], []
    for k, e in enumerate(ev_sel):
        i, j, c, d = e["i"], e["j"], e["comp"], e["dir"]
        cp, cm = F.KINK_COEF[(lim, e["type"])]
        dca, dcb = cp[0] - cm[0], cp[1] - cm[1]
        if d == "x":
            slots = (((i, j), dca - dcb), (((i - 1) % nx, j), -dca), (((i + 1) % nx, j), dcb))
        else:
            slots = (((i, j), dca - dcb), ((i, (j - 1) % ny), -dca), ((i, (j + 1) % ny), dcb))
        nz = np.nonzero(Phi[:, k])[0]
        for (ci, cj), v in slots:
            if v == 0.0:
                continue
            col = 4 * (ci * ny + cj) + c
            Wt[k, col] += v
            Sr.append(nz)
            Sc.append(np.full(nz.size, col))
            Sv.append(v * Phi[nz, k])
    S = sp.csr_matrix((np.concatenate(Sv), (np.concatenate(Sr), np.concatenate(Sc))),
                      shape=dA.shape)
    num = (dA - S).tocsr()
    # numerical rank of the rank-sum  (S = A_m B_m^T)
    Qa, Ra = np.linalg.qr(Phi)
    Qb, Rb = np.linalg.qr(Wt.T)
    sv = np.linalg.svd(Ra @ Rb.T, compute_uv=False)
    rank_S = int((sv > 1e-10 * max(sv[0], 1e-300)).sum())
    res["identity"] = dict(
        fro_rel=float(np.linalg.norm(num.data) / np.linalg.norm(dA.data)),
        max_abs=float(np.abs(num.data).max() if num.nnz else 0.0),
        scale=float(np.abs(dA).max()),
        n_term=len(ev_sel),
        rank_sum=int(rank_S),
        sv_ratio=[float(sv[0] / max(s, 1e-300)) if s > 0 else np.inf for s in sv[:min(8, len(sv))]],
        types=[e["type"] for e in ev_sel],
        dist=[e["dist"] for e in ev_sel],
        dirs=[e["dir"] for e in ev_sel],
    )
    # cells touched by >=2 selected events ("multi-face event")
    per = {}
    for k, e in enumerate(ev_sel):
        for idx in np.nonzero(Wt[k])[0]:
            per[int(idx) // 4] = per.get(int(idx) // 4, 0) + 1
    res["multi_face"] = dict(n_cell_ge2=int(sum(1 for v in per.values() if v >= 2)),
                             n_cell_ge1=len(per),
                             max_per_cell=int(max(per.values()) if per else 0))
    # same-state consistency of the two branches
    Rp = F.residual(U, dx, dy, lam, lim, ovp_x, ovp_y)
    Rm = F.residual(U, dx, dy, lam, lim, ovm_x, ovm_y)
    R0 = F.residual(U, dx, dy, lam, lim)
    res["same_state_rel"] = float(jnp.linalg.norm(Rp - Rm) / jnp.linalg.norm(R0))

    # ---- d and eta ------------------------------------------------------
    A = F.blocks_to_csr(F.jac_blocks(U, dx, dy, lam, lim), nx, ny).tocsc()
    Areg = (A + sp.identity(A.shape[0]) / dt_reg).tocsc()
    lu = spla.splu(Areg)
    X = lu.solve(Phi)
    ok = np.linalg.norm(A @ X - Phi) / max(np.linalg.norm(Phi), 1e-300)
    def cond_est(M):
        nrm = float(np.abs(M).sum(axis=1).max())
        luM = spla.splu(M.tocsc())
        x = np.random.default_rng(0).standard_normal(M.shape[0])
        x /= np.linalg.norm(x)
        ny = 1.0
        for _ in range(60):        # inverse iteration -> 1/sigma_min
            y = luM.solve(x)
            ny = np.linalg.norm(y)
            if not np.isfinite(ny) or ny == 0:
                break
            x = y / ny
        return nrm, float(ny), float(nrm * ny)
    nA, iA, cA = cond_est(A)
    nR, iR, cR = cond_est(Areg)
    res["A"] = dict(nnz=int(A.nnz), dt_reg=dt_reg, norm_inf=nA, inv_norm_est=iA,
                    cond_est=cA, cond_est_reg=cR, norm_inf_reg=nR)
    dvals = np.einsum("kn,nk->k", Wt, X)      # = delta_e * d_e
    keep = [k for k, e in enumerate(ev_sel) if e["type"] != "rinf"]
    dlt = np.array([F.KINK_DELTA[(lim, ev_sel[k]["type"])] for k in keep])
    d_doc = dvals[keep] / dlt                 # doc's d_e = w_e^T A^-1 Phi_e
    # V = [delta_e w_e] = [w~_e], U = [Phi_e] -> V^T A^-1 U = Wt A^-1 Phi_s
    G = Wt[keep] @ X[:, keep]
    eta = float(np.linalg.norm(G, 2)) if G.size else 0.0
    eta_m = []
    for mm in (1, 2, 4, 8, 16, 32, 64, 96):
        if mm <= len(keep):
            eta_m.append(dict(m=mm, eta=float(np.linalg.norm(G[:mm, :mm], 2)),
                              max_abs_diag=float(np.abs(np.diag(G[:mm, :mm])).max())))
    res["d"] = dict(values=[float(v) for v in d_doc],
                    delta_d=[float(v) for v in dvals],
                    types=[e["type"] for e in ev_sel],
                    med_abs=float(np.median(np.abs(d_doc))) if keep else None,
                    min_abs=float(np.abs(d_doc).min()) if keep else None,
                    max_abs=float(np.abs(d_doc).max()) if keep else None)
    res["eta"] = dict(eta=eta, m=len(keep), eta_vs_m=eta_m,
                      solve_resid=float(ok),
                      diag_check=[float(v) for v in np.diag(G)],
                      expected=[float(v) for v in dvals[keep]])
    ev_out = []
    for j, k in enumerate(keep):
        e = ev_sel[k]
        ev_out.append(dict(**e, d=float(d_doc[j]), delta_d=float(dvals[k]),
                           delta=F.KINK_DELTA[(lim, e["type"])]))
    res["events"] = ev_out

    # same quantities on a unit-damped steady operator A + 1*I, so that d can be
    # compared with the 1D result (where the model carried a damping c>0)
    A1 = (A + sp.identity(A.shape[0])).tocsc()
    lu1 = spla.splu(A1)
    X1 = lu1.solve(Phi)
    dv1 = np.einsum("kn,nk->k", Wt, X1)
    G1 = Wt[keep] @ X1[:, keep]
    res["sigma1"] = dict(cond_est=cond_est(A1)[2],
                         d_med=float(np.median(np.abs(dv1[keep] / dlt))),
                         d_min=float(np.abs(dv1[keep] / dlt).min()),
                         d_max=float(np.abs(dv1[keep] / dlt).max()),
                         eta=float(np.linalg.norm(G1, 2)),
                         eta_vs_m=[dict(m=mm, eta=float(np.linalg.norm(G1[:mm, :mm], 2)))
                                   for mm in (1, 2, 4, 8, 16, 32, 64, 96) if mm <= len(keep)])
    return res


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=64)
    ap.add_argument("--lim", default="minmod")
    ap.add_argument("--tend", type=float, default=0.027)
    ap.add_argument("--tswitch", type=float, default=0.02)
    ap.add_argument("--cfl", type=float, default=0.3)
    ap.add_argument("--stage", default="run")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    nx = ny = args.nx
    print(f"== case nx={nx} lim={args.lim} ==", flush=True)
    st = solve(nx, ny, args.lim, args.tend, args.cfl, t_switch=args.tswitch)
    U = np.asarray(st["U"])
    tag = f"{nx}_{args.lim}"
    np.savez_compressed(os.path.join(args.out, f"2d_state_{tag}.npz"), U=U)
    meta = {k: v for k, v in st.items() if k not in ("U",)}
    if args.stage == "run":
        with open(os.path.join(args.out, f"2d_timings_{tag}.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
    print("timings:", {k: meta[k] for k in ("t_wall", "newton_total", "t_jac_total",
                                            "t_lu_total", "t_res_total", "mem_peak_mb")})
    if args.stage == "analyse":
        tau_list = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8]
        dt_last = st["steps"][-1]["dt"] if st["steps"] else st["dt_max"]
        res = analyse(st["U"], nx, ny, args.lim, st["lam"], tau_list, 96, tag,
                      dt_reg=dt_last)
        res["timings"] = meta
        with open(os.path.join(args.out, f"2d_analysis_{tag}.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=float)
        print(json.dumps({k: v for k, v in res.items() if k != "events"}, indent=1,
                         default=float)[:4000])


if __name__ == "__main__":
    main()
