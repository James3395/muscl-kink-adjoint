"""E2: unstructured triangular FVM -- negative-weight non-orthogonal correction
and the rank-sum structure of dR/dU.

  python3 e2.py --mesh orth --lim bj  [--nr 22 --nth 80] [--stage all]

Stages: solve (LTS -> Newton), analyse, all.  Writes
  e2out/e2_<mesh>_<lim>_solve.json / _analysis.json / _state.npz / _events.csv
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

GAMMA = F.GAMMA
TAUS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
TAU_POOL = 1e-4        # near-exact kinks; the snap then moves U by O(tau)


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def prim_np(U):
    rho = U[..., 0]
    u = U[..., 1] / rho
    v = U[..., 2] / rho
    p = (GAMMA - 1.0) * (U[..., 3] - 0.5 * rho * (u * u + v * v))
    return rho, u, v, p


def pos_ok(Un):
    rho, u, v, p = prim_np(np.asarray(Un))
    return bool(np.all(rho > 1e-9) and np.all(p > 1e-9))


MINF = 1.5
ALPHA = 4.0


def farfield(M=None, alpha=None, p0=1.0 / GAMMA):
    M = MINF if M is None else M
    alpha = ALPHA if alpha is None else alpha
    a = np.radians(alpha)
    rho = 1.0
    c = np.sqrt(GAMMA * p0 / rho)
    U = np.array([rho, rho * M * c * np.cos(a), rho * M * c * np.sin(a),
                  p0 / (GAMMA - 1.0) + 0.5 * rho * (M * c) ** 2])
    return U


# ---------------------------------------------------------------------------
def explicit_dt(U, J, M, cfl):
    Uext = np.concatenate([U, np.asarray(F.ghosts(jnp.asarray(U), J))], axis=0)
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


def solve_steady(M, J, lim, cfl=0.35, lts_max=40000, newton_max=12,
                 tol_exp=1e-6, tol=1e-9, verbose=True, cimp=0.0):
    nc = M["nc"]
    Uinf = farfield()
    U = np.tile(Uinf, (nc, 1))
    J = F.set_farfield(J, U, M)
    lam = 1.2 * lam_of(U)
    f = jax.jit(lambda q, lm: F.residual(q, J, lm, lim))
    U = jnp.asarray(U)
    R0 = float(jnp.linalg.norm(f(U, lam)))
    f(U, lam).block_until_ready()
    st = dict(lim=lim, lam0=lam, R0=R0, newton_steps=[], n_lts=0,
              t_jac=0.0, t_lu=0.0)
    t0 = time.perf_counter()

    # ---- phase A: local time stepping --------------------------------
    hist = []
    dt = jnp.zeros((nc, 1))
    for n in range(lts_max):
        if n % 100 == 0:
            lam = 1.2 * lam_of(np.asarray(U))
            dt = jnp.asarray(explicit_dt(np.asarray(U), J, M, cfl))[:, None]
            rn = float(jnp.linalg.norm(f(U, lam))) / R0
            hist.append((n, rn))
            if rn <= tol_exp:
                break
        # SSP-RK3 (Shu-Osher)
        u1 = U + dt * f(U, lam)
        u2 = 0.75 * U + 0.25 * (u1 + dt * f(u1, lam))
        U = (1.0 / 3.0) * U + (2.0 / 3.0) * (u2 + dt * f(u2, lam))
        if not np.all(np.isfinite(np.asarray(U[0]))):
            st["blowup"] = n
            break
        st["n_lts"] = n + 1
    st["t_exp"] = time.perf_counter() - t0
    st["lts_hist"] = hist
    st["r_after_lts"] = float(jnp.linalg.norm(f(U, lam))) / R0
    st["tau_pt"] = float(jnp.max(dt))
    if verbose:
        print(f"  LTS {st['n_lts']} steps, |R|/|R0| = {st['r_after_lts']:.3e}, "
              f"{st['t_exp']:.1f}s", flush=True)

    # ---- phase B: Newton ---------------------------------------------
    rn = st["r_after_lts"]
    for it in range(newton_max):
        if rn <= tol:
            break
        t = time.perf_counter()
        Rv = np.asarray(f(U, lam)).ravel()
        t_res = time.perf_counter() - t
        t = time.perf_counter()
        A = F.jacobian(np.asarray(U), J, lam, lim)
        t_jac = time.perf_counter() - t
        t = time.perf_counter()
        if cimp > 0.0:                       # dual time: damp the limiter chatter
            dti = explicit_dt(np.asarray(U), J, M, cimp)
            Asys = (A + sp.diags(np.repeat(M["vol"] / dti, 4))).tocsc()
            st["cimp"] = cimp
        else:
            Asys = A.tocsc()
        lu = spla.splu(Asys)
        dU = lu.solve(-Rv)
        del lu
        t_lu = time.perf_counter() - t
        if not np.all(np.isfinite(dU)):
            st["newton_fail"] = "nan"
            break
        alpha = 1.0
        Ut = None
        for _ in range(16):
            cand = U + alpha * jnp.asarray(dU.reshape(nc, 4))
            if pos_ok(cand) and float(jnp.linalg.norm(f(cand, lam))) < rn * R0:
                Ut = cand
                break
            alpha *= 0.5
        if Ut is None and cimp > 0.0:        # pseudo-time: only feasibility required
            alpha = 1.0
            for _ in range(16):
                cand = U + alpha * jnp.asarray(dU.reshape(nc, 4))
                if pos_ok(cand):
                    if float(jnp.linalg.norm(f(cand, lam))) < rn * R0:
                        Ut = cand
                        break
                alpha *= 0.5
            if Ut is None:
                Ut = cand
        if Ut is None:
            st["newton_fail"] = "no_descent"
            break
        U = Ut
        rn_new = float(jnp.linalg.norm(f(U, lam))) / R0
        st["newton_steps"].append(dict(it=it, r_before=rn, r_after=rn_new,
                                       alpha=alpha, t_jac=t_jac, t_lu=t_lu,
                                       t_res=t_res))
        st["t_jac"] += t_jac
        st["t_lu"] += t_lu
        if verbose:
            print(f"  newton {it} {rn:.3e} -> {rn_new:.3e} a={alpha:.2f} "
                  f"jac={t_jac:.1f}s lu={t_lu:.1f}s", flush=True)
        rn = rn_new
        if rn > 1e6:
            st["newton_fail"] = "diverged"
            break
    st["r_rel"] = rn
    st["newton_total"] = len(st["newton_steps"])
    st["t_wall"] = time.perf_counter() - t0
    st["mem_peak_mb"] = peak_mb()
    st["U"] = np.asarray(U)
    st["lam"] = lam
    return st, J


# ---------------------------------------------------------------------------
def sigma_extremes(A):
    n = A.shape[0]
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n)
    x /= np.linalg.norm(x)
    for _ in range(60):
        y = A.T @ (A @ x)
        ny = np.linalg.norm(y)
        if ny == 0:
            break
        x = y / ny
    smax = float(np.sqrt(ny))
    out = dict(smax=smax, nnz=int(A.nnz),
               norm1=float(np.abs(A).sum(axis=0).max()))
    lu = spla.splu(A.tocsc())
    luT = spla.splu(A.T.tocsc())
    y = rng.standard_normal(n)
    y /= np.linalg.norm(y)
    ny = 1.0
    for _ in range(60):
        z = luT.solve(lu.solve(y))
        ny = np.linalg.norm(z)
        if not np.isfinite(ny) or ny == 0:
            break
        y = z / ny
    smin = float(1.0 / np.sqrt(ny)) if ny > 0 else 0.0
    out.update(smin=smin, cond2=(smax / smin if smin > 0 else np.inf),
               method="ATA inverse iteration")
    return out


def negweight(M, fw):
    """Negative face-interpolation weight share, grouped by non-orthogonality."""
    bins = [0.0, 5.0, 10.0, 20.0, 30.0, 45.0, 90.01]
    na = M["nonorth"]
    rows = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        sel = (na >= b0) & (na < b1)
        if sel.sum() == 0:
            continue
        r = dict(bin=[b0, b1], nface=int(sel.sum()),
                 frac=float(sel.mean()))
        for side, key in ((0, "L"), (1, "R")):
            w = fw[key]
            mn = w["wmin"][sel]                      # (nf,4)
            r[f"frac_neg_{key}"] = float(np.mean((mn < -1e-13).any(axis=1)))
            r[f"wmin_med_{key}"] = float(np.median(mn))
            r[f"wmin_p01_{key}"] = float(np.percentile(mn, 1))
            r[f"neg_mass_{key}"] = float(np.median(
                (w["mneg"][sel] / np.maximum(w["mpos"][sel], 1e-300)).mean(axis=1)))
            r[f"sum_{key}"] = float(np.median(w["wsum"][sel]))
            r[f"maxnegcount_{key}"] = int(w["nneg"][sel].max())
        rows.append(r)
    # global
    mn = fw["L"]["wmin"]
    g = dict(frac_neg=float(np.mean((mn < -1e-13).any(axis=1))),
             wmin=float(mn.min()), wmin_med=float(np.median(mn)),
             frac_sum_off=float(np.mean(np.abs(fw["L"]["wsum"] - 1.0) > 1e-10)),
             max_neg_per_face=int(fw["L"]["nneg"].max()))
    return rows, g


def census(Lm, M, lim, taus):
    """Kink census on the binding neighbour, same conventions as E1."""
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
        # faces touched: the face between the cell and its binding neighbour
        fset = set()
        for a, c in zip(ii, cc):
            fset.add((int(a), int(k[a, c])))
        # pairing: both cells of a touched face have their binding across it
        key = {(int(a), int(k[a, c])) for a, c in zip(ii, cc)}
        npair = 0
        for a, c in zip(ii, cc):
            nb = int(M["tab"][a, k[a, c]])
            if nb < M["nc"] and (nb, int(np.nonzero(M["tab"][nb, :M["cnt"][nb]] == a)[0][0])) in key:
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
                1e-12)) if len(ii) else 0.0,
        ))
    # exact kinks (tau -> 0)
    ex1 = (np.abs(rmin - 1.0) < 1e-12)
    ex0 = (np.abs(rmin) < 1e-12)
    rows.append(dict(tau=0.0, n_event=int(ex1.sum() + ex0.sum()),
                     note="|r-kappa|<1e-12, i.e. machine-exact kinks"))
    return rows


def identity(M, J, U, lam, lim, mmax=64, verbose=True, tag=""):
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
        print(f"  identity{tag}: pool {pool}, selected {n_snap}, active {len(wins)}, "
              f"snap pert {pert:.2e}", flush=True)
    if len(wins) < 2:
        return None, None
    m = len(wins)

    def build(evs, UU, LL):
        ovp = F.branch_ov(evs, "+", LL, M, lim)
        ovm = F.branch_ov(evs, "-", LL, M, lim)
        Ap = F.jacobian(UU, J, lam, lim, ov=ovp)
        Am = F.jacobian(UU, J, lam, lim, ov=ovm)
        Phi = F.phi_columns(UU, J, lam, lim, evs)
        W = np.zeros((len(evs), 4 * nc))
        Ws = np.zeros((len(evs), 4 * nc))
        for kk, e in enumerate(evs):
            P, kx = e["cell"], e["k"]
            nb = int(M["tab"][P, kx])
            for sd, sg in (("+", 1.0), ("-", -1.0)):
                for (q, c), v in F.phi_deriv(LL, M, e, sd, lim).items():
                    W[kk, 4 * q + c] += sg * v
                    if q in (P, nb):
                        Ws[kk, 4 * q + c] += sg * v
        return (Ap - Am).tocsr(), Phi, W, Ws

    def rsum(Phi, W):
        S = sp.csr_matrix((4 * nc, 4 * nc))
        for kk in range(W.shape[0]):
            nz = np.nonzero(Phi[:, kk])[0]
            cnz = np.nonzero(W[kk])[0]
            if nz.size == 0 or cnz.size == 0:
                continue
            blk = np.outer(Phi[nz, kk], W[kk][cnz])
            S = S + sp.csr_matrix((blk.ravel(),
                                   (np.repeat(nz, cnz.size), np.tile(cnz, nz.size))),
                                  shape=(4 * nc, 4 * nc))
        return S

    out = dict(m=m, pool=pool, n_selected=n_snap, snap_pert=pert)
    dA, Phi, W, Ws = build(wins, Us, te)
    nd = np.linalg.norm(dA.data)
    S = rsum(Phi, W)
    Ss = rsum(Phi, Ws)
    out.update(fro_norm=float(nd), fro_rel_delta=float(
        np.linalg.norm((dA - S).data) / nd),
        fro_rel_sparse=float(np.linalg.norm((dA - Ss).data) / nd),
        scale=float(np.abs(dA).max()))
    # per-event truncation: fraction of events where the {P,N} truncation fails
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
        af *= a
        ass *= a
        if np.linalg.norm(af - ass) > 1e-2 * np.linalg.norm(af):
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
               sv_min_ratio=float(sv[-1] / sv[0]),
               sv_ratio=[float(sv[0] / max(s_, 1e-300)) for s_ in sv[:6]])
    dev = []
    for kk in range(m):
        nz = np.nonzero(Phi[:, kk])[0]
        cnz = np.nonzero(W[kk])[0]
        if nz.size == 0 or cnz.size == 0:
            continue
        s = np.linalg.svd(np.outer(Phi[nz, kk], W[kk][cnz]), compute_uv=False)
        dev.append(s[1] / s[0] if s.size > 1 and s[0] > 0 else 0.0)
    out["single_rank_dev"] = float(max(dev) if dev else 0.0)
    out["n_distinct_phi"] = int(len(set((e["cell"], e["comp"]) for e in wins)))
    out["n_cell_dupe"] = int(m - out["n_distinct_phi"])

    # unsnapped control
    if True:
        Lu = Lm
        ev2 = F.select_events(F.event_table(Lu, M, lim, TAU_POOL,
                                            mask_cells=M["interior"]), mmax, Lu)
        ev2 = [e for e in ev2 if (e["cell"], e["comp"]) in
               {(w["cell"], w["comp"]) for w in wins}]
        if len(ev2) >= 2:
            dA2, Phi2, W2, Ws2 = build(ev2, U, Lu)
            S2 = rsum(Phi2, W2)
            out["unsnapped"] = dict(
                m=len(ev2), fro_rel_delta=float(
                    np.linalg.norm((dA2 - S2).data) / np.linalg.norm(dA2.data)),
                max_dist=float(max(
                    abs(float(np.abs(Lu["r"][e["cell"], e["k"], max(e["comp"], 0)])
                            - (1.0 if e["type"] == "r1" else 0.0)))
                    if lim == "bj" else 0.0 for e in ev2)))
            del dA2
    # d and eta
    A = F.jacobian(Us, J, lam, lim).tocsc()
    lu = spla.splu(A)
    X = lu.solve(Phi)
    out["solve_resid"] = float(np.linalg.norm(A @ X - Phi) / np.linalg.norm(Phi))
    Gm = W @ X
    dd = np.array([Gm[kk, kk] for kk in range(m)])
    out["d"] = dict(n=int(m), med=float(np.median(np.abs(dd))),
                    q10=float(np.percentile(np.abs(dd), 10)),
                    q90=float(np.percentile(np.abs(dd), 90)),
                    min=float(np.abs(dd).min()), max=float(np.abs(dd).max()),
                    n_gt1=int((np.abs(dd) > 1).sum()),
                    values=[float(v) for v in dd])
    out["eta"] = dict(eta=float(np.linalg.norm(Gm, 2)),
                      eta_vs_m=[dict(m=mm, eta=float(np.linalg.norm(Gm[:mm, :mm], 2)))
                                for mm in (1, 2, 4, 8, 16, 32, 64) if mm <= m],
                      diag=[float(Gm[i, i]) for i in range(min(m, 8))])
    out["offdiag_ratio"] = float(np.linalg.norm(Gm - np.diag(np.diag(Gm))) /
                                 max(np.linalg.norm(Gm), 1e-300))
    out["events"] = [dict(cell=e["cell"], comp=e["comp"], k=e["k"],
                          type=e["type"], r=e["r"], gap=e["gap"]) for e in wins]
    del A, lu
    return out, (dA if False else None)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="orth")
    ap.add_argument("--lim", default="bj")
    ap.add_argument("--nr", type=int, default=22)
    ap.add_argument("--nth", type=int, default=80)
    ap.add_argument("--jitter", type=float, default=None)
    ap.add_argument("--shear", type=float, default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--out", default="e2out")
    ap.add_argument("--mmax", type=int, default=64)
    ap.add_argument("--minf", type=float, default=1.5)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--cimp", type=float, default=0.0)
    ap.add_argument("--newton", type=int, default=12)
    ap.add_argument("--nsteps", type=int, default=40000)
    ap.add_argument("--r1", type=float, default=0.62)
    ap.add_argument("--r0", type=float, default=0.15)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jit = {"orth": 0.0, "mid": 0.25, "skew": 0.35}
    sh = {"orth": 0.0, "mid": 0.12, "skew": 0.22}
    jitter = a.jitter if a.jitter is not None else jit[a.mesh]
    shear = a.shear if a.shear is not None else sh[a.mesh]

    global MINF, ALPHA
    MINF, ALPHA = a.minf, a.alpha
    t0 = time.perf_counter()
    M = F.make_mesh(a.nr, a.nth, r0=a.r0, r1=a.r1, jitter=jitter, seed=a.seed,
                    shear=shear)
    J = F.pack(M)
    ms = F.mesh_stats(M)
    ms.update(mesh=a.mesh, nr=a.nr, nth=a.nth, jitter=jitter, shear=shear)
    print(f"[{a.mesh}/{a.lim}] mesh {ms}", flush=True)
    tag = f"{a.mesh}_{a.lim}"

    if a.stage in ("solve", "all"):
        st, J = solve_steady(M, J, a.lim, lts_max=a.nsteps, cimp=a.cimp,
                             newton_max=a.newton)
        np.savez_compressed(os.path.join(a.out, f"e2_{tag}_state.npz"),
                            U=st["U"], lam=st["lam"])
        sv = {k: v for k, v in st.items() if k != "U"}
        sv["mesh"] = ms
        with open(os.path.join(a.out, f"e2_{tag}_solve.json"), "w") as fh:
            json.dump(sv, fh, indent=1)
        if a.stage == "solve":
            return
    else:
        d = np.load(os.path.join(a.out, f"e2_{tag}_state.npz"))
        st = dict(U=d["U"], lam=float(d["lam"]), R0=1.0)
        with open(os.path.join(a.out, f"e2_{tag}_solve.json")) as fh:
            sv = json.load(fh)
        st.update({k: v for k, v in sv.items() if k != "mesh"})
        J = F.set_farfield(J, st["U"], M)

    U = st["U"]
    lam = st["lam"]
    res = dict(mesh=ms, lim=a.lim, lam=lam, cost={
        k: st.get(k) for k in ("n_lts", "t_exp", "t_jac", "t_lu", "t_wall",
                               "mem_peak_mb", "newton_total", "r_after_lts",
                               "r_rel", "R0")})

    rho, u, v, p = prim_np(U)
    c = np.sqrt(GAMMA * p / rho)
    res["flow"] = dict(mach_min=float((np.hypot(u, v) / c).min()),
                       mach_max=float((np.hypot(u, v) / c).max()),
                       mach_med=float(np.median(np.hypot(u, v) / c)),
                       rho=[float(rho.min()), float(rho.max())],
                       p=[float(p.min()), float(p.max())],
                       n_sup=int((np.hypot(u, v) / c > 1).sum()),
                       n_shock=int((np.abs(np.diff(p, axis=0)) / p[:-1] > 0.15).sum()))
    # wall leakage
    Uext = np.concatenate([U, np.asarray(F.ghosts(jnp.asarray(U), J))], axis=0)
    bw = M["bwall"]
    rw = Uext[M["own"][bw]]
    un = (rw[:, 1] * M["fn"][bw, 0] + rw[:, 2] * M["fn"][bw, 1]) / rw[:, 0]
    res["flow"]["v_wall_max"] = float(np.abs(un).max())

    t = time.perf_counter()
    A = F.jacobian(U, J, lam, a.lim)
    res["A"] = sigma_extremes(A.tocsr())
    res["A"]["t_jac"] = time.perf_counter() - t
    print("  A:", res["A"], flush=True)
    del A

    Lm = F.fields(U, J, M)
    fw = F.face_weights(U, J, M, a.lim)
    res["negweight_bins"], res["negweight"] = negweight(M, fw)
    res["phi"] = dict(mean=float(fw["phi"].mean()),
                      frac0=float(np.mean(fw["phi"] < 1e-12)),
                      frac1=float(np.mean(fw["phi"] > 1 - 1e-12)),
                      frac_mid=float(np.mean((fw["phi"] > 1e-12) &
                                             (fw["phi"] < 1 - 1e-12))))
    res["census"] = census(Lm, M, a.lim, TAUS)
    print("  census", [(r["tau"], r["n_event"]) for r in res["census"]], flush=True)

    idn, _ = identity(M, J, U, lam, a.lim, mmax=a.mmax)
    res["identity"] = idn
    if idn:
        print("  identity rel", idn["fro_rel_delta"], "m", idn["m"],
              "eta", idn["eta"]["eta"], flush=True)
        with open(os.path.join(a.out, f"e2_{tag}_events.csv"), "w") as fh:
            fh.write("cell,comp,k,type,r,gap\n")
            for e in idn["events"]:
                fh.write(f"{e['cell']},{e['comp']},{e['k']},{e['type']},"
                         f"{e['r']:.16e},{e['gap']:.6e}\n")
        idn.pop("d")["values"] if False else None
    res["t_total"] = time.perf_counter() - t0
    with open(os.path.join(a.out, f"e2_{tag}_analysis.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"  done in {res['t_total']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
