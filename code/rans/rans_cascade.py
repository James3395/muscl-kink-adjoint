"""E3-RANS: LS-59 single-passage cascade, 6-field RANS + k-omega SST.

The mesh / BC topology comes from fvm3_cascade.py (`make_cascade_mesh`,
one passage bounded by the suction surface and the periodic image of the
pressure surface).  The FVM kernels come from fvm_rans.py (`residual_rans`,
`stage`, `enforce`) and fvm2d_unstr.py (`gradient`, `kink_fields`, event
machinery); this module only supplies

  * the 6-field boundary ghosts for the cascade (blade no-slip + adiabatic,
    inlet total p/T + 30 deg, outlet back pressure, periodic pairing),
  * the wall distance dw (distance to the blade polygon and its periodic
    images, used by the F1/F2 blending),
  * a 6-field sparse Jacobian (one JVP per unknown, chunked vmap),
  * explicit LTS + frozen-branch Newton + epsilon-homotopy drivers,
  * the fold census / rank-sum / d-eta diagnostics on 6 components.

  python3 rans_cascade.py --nwall 200 --hw 0.006 --hmax 0.03 --stage lts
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
import fvm_rans as R6

NC = 6
GAMMA = F.GAMMA
PITCH = C.PITCH
TAU_POOL = 1e-3
CHUNK = 96


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ===========================================================================
# 1. wall distance + packing
# ===========================================================================
def wall_distance(M, nimg=1):
    """Distance from every cell centroid to the blade polygon, minimised over
    the periodic images (the upper wall of the passage is blade+1)."""
    S, P = C.blade_surfaces()
    poly = np.vstack([S, P[::-1]])
    xc = M["xc"]
    d = C._dist_to_poly(xc, poly)
    for j in range(1, nimg + 1):
        for sh in (j * PITCH, -j * PITCH):
            d = np.minimum(d, C._dist_to_poly(xc, poly + np.array([0.0, sh])))
    return np.maximum(d, 1e-9)


def pack6_casc(M, mu=5e-6, p2=0.55, k_in=1.5e-4, w_in=3.0, w_floor=None):
    J = C.pack(M, p2)
    wm = np.ones((M["nc"], NC))
    wm[M["own"][M["bwall"]], :] = 0.0       # no reconstruction at the blade
    J["phimask"] = jnp.asarray(wm)
    J["dw"] = jnp.asarray(np.asarray(M["dw"]))
    J["mu"] = float(mu)
    J["w_floor"] = float(1e-6 * w_in if w_floor is None else w_floor)
    J["nc"] = M["nc"]
    J["nb"] = M["nb"]
    J["K"] = M["K"]
    J["k_in"] = float(k_in)
    J["w_in"] = float(w_in)
    U0 = np.asarray(C.inlet_state())
    rho0 = U0[0]
    J["Uin"] = jnp.asarray(np.concatenate([U0, [rho0 * k_in, rho0 * w_in]]))
    return J


def ghosts6_casc(U, J):
    """Blade : no-slip, adiabatic, k = 0 (k_ghost = -k), omega Dirichlet
       inlet : total p/T + ALPHA1, dynamic k/omega
       outlet: fixed back pressure, zero gradient on k/omega
       periodic strips: paired owner state (see jac_rows / pair_owner)"""
    Uw = U[J["bown"]]
    rho = Uw[:, 0]
    mx, my = Uw[:, 1], Uw[:, 2]
    E = Uw[:, 3]
    k = Uw[:, 4]
    w = Uw[:, 5]
    nx, ny = J["bn"][:, 0], J["bn"][:, 1]
    mn = mx * nx + my * ny
    kw = Uw[:, 4] / rho
    ww_ = w_wall(J, rho, kw)
    Uw_ = jnp.stack([rho, mx - 2.0 * mn * nx, my - 2.0 * mn * ny, E,
                     -k, 2.0 * ww_ - w], axis=1)
    # ---- inlet from total conditions ------------------------------------
    p = (GAMMA - 1.0) * (E - 0.5 * (mx * mx + my * my) / rho)
    p = jnp.clip(p, 0.2 * C.P0_IN, 0.999 * C.P0_IN)
    T = (p / C.P0_IN) ** ((GAMMA - 1.0) / GAMMA)
    q2 = 2.0 / (GAMMA - 1.0) * (C.T0_IN / T - 1.0) * GAMMA * T
    q = jnp.sqrt(jnp.maximum(q2, 0.0))
    rho_i = p / T
    Uin = jnp.stack([rho_i, rho_i * q * np.cos(C.ALPHA1),
                     rho_i * q * np.sin(C.ALPHA1),
                     p / (GAMMA - 1.0) + 0.5 * rho_i * q2,
                     rho_i * J["k_in"], rho_i * J["w_in"]], axis=1)
    # ---- outlet: back pressure, convected turbulence ---------------------
    uo = mx / rho
    vo = my / rho
    p2 = J["p2"]
    Uout = jnp.stack([rho, mx, my,
                      p2 / (GAMMA - 1.0) + 0.5 * rho * (uo * uo + vo * vo),
                      k, w], axis=1)
    Uper = U[J["pair_owner"]]
    return jnp.where(J["bwall_b"][:, None], Uw_,
                     jnp.where(J["bin_b"][:, None], Uin,
                               jnp.where(J["bout_b"][:, None], Uout, Uper)))


def w_wall(J, rho, k):
    """Low-Re / automatic omega wall value 6 nu/(beta1 d1^2) blended with the
    log-law value (see fvm_rans.omega_wall); d1 is the normal distance from the
    wall cell centroid to the wall face."""
    d1 = jnp.abs(J["rvL"][J["bidx"], 0] * J["bn"][:, 0]
                 + J["rvL"][J["bidx"], 1] * J["bn"][:, 1])
    return R6.omega_wall(J["mu"], rho, k, d1, J.get("wall_model", "lowre"))


def init_state_casc(J, M):
    U = np.tile(np.asarray(J["Uin"]), (M["nc"], 1))
    rho0 = float(U[0, 0])
    nu = J["mu"] / rho0
    wwall = 6.0 * nu / (F.SST["b1"] * np.maximum(M["dw"], 1e-9) ** 2)
    w_in = float(J["w_in"])
    U[:, 4] = rho0 * J["k_in"]
    U[:, 5] = U[:, 0] * np.maximum(w_in, np.minimum(wwall, 1e4 * w_in))
    return jnp.asarray(U)


# ===========================================================================
# 2. 6-field Jacobian
# ===========================================================================
def cell_support(M):
    """Column support of a residual row, as a sparse boolean matrix A with
    A[i,j] = 1 if R_i can depend on cell j.

    R_i sees the face fluxes of the faces owned by i.  A face flux uses the
    reconstructed states of *both* adjacent cells, and each reconstruction uses
    that cell's WLSQ gradient, which spans that cell's stencil.  So the support
    is the 2-ring, not the 1-ring: |s2| ~ 20 cells, not 6.  A ghost entry is a
    function of its owner cell (wall/inlet/outlet) or of the paired owner cell
    (periodic strips), and a ghost gradient inherits the owner's stencil, so
    both the owner and the paired owner are folded into the 1-ring first and the
    2-ring closure then adds their stencils."""
    nc = M["nc"]
    pair, bper, bidx, own = M["pair_owner"], M["bper"], M["bidx"], M["own"]
    r, c = [], []
    for i in range(nc):
        s = {i}
        for k in range(int(M["cnt"][i])):
            j = int(M["tab"][i, k])
            if j < nc:
                s.add(j)
            else:
                g = j - nc
                s.add(int(own[bidx[g]]))
                if bper[g]:
                    s.add(int(pair[g]))
        for j in s:
            r.append(i)
            c.append(j)
    A1 = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(nc, nc))
    A1 = ((A1 + A1.T) > 0).astype(np.float64).tocsr()      # neighbours are symmetric
    A1.setdiag(1.0)
    A2 = (A1 @ A1) > 0                                      # 2-ring
    A2.setdiag(True)
    return A2.tocsr()


def color_cells(A2):
    """Greedy colouring of the *conflict* graph: two cells conflict when they
    both sit in the support of one residual row, i.e. when they are joined in
    A2^T A2.  (Colouring A2 itself would only forbid adjacent cells from sharing
    a colour and would silently merge distance-2 columns.)  One JVP per
    (colour, component) then yields exact Jacobian columns
    (Curtis-Powell-Reid)."""
    Af = A2.astype(np.float64)
    G = (Af @ Af.T) > 0
    G = G.tocsr()
    nc = G.shape[0]
    indptr, indices = G.indptr, G.indices
    deg = np.diff(indptr)
    order = np.argsort(-deg, kind="stable")
    color = -np.ones(nc, np.int64)
    for i in order:
        used = set()
        for j in indices[indptr[i]:indptr[i + 1]]:
            if j != i and color[j] >= 0:
                used.add(int(color[j]))
        c = 0
        while c in used:
            c += 1
        color[i] = c
    return color


def jac_colored(U, J, lim="bj", ov=None, M=None, A2=None, color=None,
                drop=1e-13, verbose=False):
    nc = J["nc"]
    if M is None:
        M = J["_M"]
    if A2 is None:
        A2 = cell_support(M)
    if color is None:
        color = color_cells(A2)
    ncol = int(color.max()) + 1
    f = jax.jit(lambda q: R6.residual_rans(q, J, lim, ov))
    U = jnp.asarray(U)
    pi = np.repeat(np.arange(nc), np.diff(A2.indptr))
    pj = A2.indices.astype(np.int64)
    pc = color[pj]
    rows, cols, vals = [], [], []
    for c in range(ncol):
        sel = np.nonzero(pc == c)[0]
        if sel.size == 0:
            continue
        ri, rj = pi[sel], pj[sel]
        ccells = np.nonzero(color == c)[0]
        out = {}
        for q in range(NC):
            V = np.zeros((nc, NC))
            V[ccells, q] = 1.0
            out[q] = np.asarray(jax.jvp(f, (U,), (jnp.asarray(V),))[1])
        sc = max(float(np.abs(o).max()) for o in out.values())
        if sc == 0.0:
            continue
        thr = drop * sc
        for q in range(NC):
            for p in range(NC):
                v = out[q][ri, p]
                nz = np.abs(v) > thr
                if nz.any():
                    rows.append(ri[nz] * NC + p)
                    cols.append(np.full(int(nz.sum()), rj[nz] * NC + q))
                    vals.append(v[nz])
    if verbose:
        print(f"  jacobian: {ncol} colours, {ncol * NC} JVPs", flush=True)
    if not vals:
        return sp.csr_matrix((NC * nc, NC * nc))
    return sp.csr_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(NC * nc, NC * nc))


def jacobian6(U, J, lim="bj", ov=None, chunk=CHUNK, drop=1e-13,
              colored=True, verbose=False):
    if colored:
        return jac_colored(U, J, lim, ov, M=J.get("_M"),
                           A2=J.get("_A2"), color=J.get("_color"),
                           drop=drop, verbose=verbose)
    nc = J["nc"]
    f = jax.jit(lambda q: R6.residual_rans(q, J, lim, ov))
    U = jnp.asarray(U)
    rows, cols, vals = [], [], []
    for s in range(0, nc, chunk):
        idx = np.arange(s, min(s + chunk, nc))
        b = idx.size * NC
        S = np.zeros((b, nc, NC))
        for c in range(NC):
            S[np.arange(idx.size) * NC + c, idx, c] = 1.0
        out = np.asarray(jax.vmap(lambda v: jax.jvp(f, (U,), (v,))[1])(
            jnp.asarray(S))).reshape(b, NC * nc)
        sc = np.abs(out).max()
        if sc == 0.0:
            continue
        thr = drop * sc
        for kk in range(b):
            ii = np.nonzero(np.abs(out[kk]) > thr)[0]
            if ii.size:
                rows.append(ii)
                cols.append(np.full(ii.size, NC * idx[kk // NC] + (kk % NC)))
                vals.append(out[kk, ii])
    if not vals:
        return sp.csr_matrix((NC * nc, NC * nc))
    return sp.csr_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(NC * nc, NC * nc))


def jac_rows6(U, J, lim, ov, cells, chunk=32, drop=1e-13):
    nc = J["nc"]
    f = jax.jit(lambda q: R6.residual_rans(q, J, lim, ov))
    U = jnp.asarray(U)
    cells = np.asarray(cells)
    rows, cols, vals = [], [], []
    for s in range(0, len(cells), chunk):
        idx = cells[s:s + chunk]
        b = idx.size * NC
        S = np.zeros((b, nc, NC))
        for c in range(NC):
            S[np.arange(idx.size) * NC + c, idx, c] = 1.0
        out = np.asarray(jax.vmap(lambda v: jax.jvp(f, (U,), (v,))[1])(
            jnp.asarray(S))).reshape(b, NC * nc)
        sc = np.abs(out).max()
        if sc == 0.0:
            continue
        thr = drop * sc
        for kk in range(b):
            ii = np.nonzero(np.abs(out[kk]) > thr)[0]
            if ii.size:
                rows.append(ii)
                cols.append(np.full(ii.size, NC * idx[kk // NC] + (kk % NC)))
                vals.append(out[kk, ii])
    return sp.csr_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(NC * nc, NC * nc))


def phi_columns6(U, J, lim, evs, chunk=16):
    nc = J["nc"]
    U = jnp.asarray(U)
    Z = jnp.zeros((nc, NC))
    f = jax.jit(lambda dd: R6.residual_rans(U, J, lim, None, dd))
    out = np.zeros((NC * nc, len(evs)))
    for s in range(0, len(evs), chunk):
        sub = evs[s:s + chunk]
        D = np.zeros((len(sub), nc, NC))
        for kk, ev in enumerate(sub):
            if ev["comp"] < 0:
                D[kk, ev["cell"], :] = 1.0
            else:
                D[kk, ev["cell"], ev["comp"]] = 1.0
        res = jax.vmap(lambda d: jax.jvp(f, (Z,), (d,))[1])(jnp.asarray(D))
        out[:, s:s + len(sub)] = np.asarray(res).reshape(len(sub), NC * nc).T
    return out


# ===========================================================================
# 3. drivers
# ===========================================================================
def lts(U, J, cfl):
    return cfl * jnp.asarray(np.asarray(R6.dt_lts(U, J)))


def run_explicit(U, J, R0, cfl, nsteps, tol=1e-6, every=50, tag="", lim="bj"):
    f = jax.jit(lambda q: R6.residual_rans(q, J, lim))
    t0 = time.perf_counter()
    hist = []
    dt = lts(U, J, cfl)[:, None]
    done = 0
    for n in range(nsteps):
        if n % every == 0:
            rn = float(jnp.linalg.norm(f(U))) / R0
            hist.append((n, rn))
            if n % (every * 4) == 0 or rn <= tol:
                print(f"{tag} {n:6d}  |R|/|R0|={rn:.3e}  dt={float(jnp.max(dt)):.2e}"
                      f"  {time.perf_counter() - t0:.0f}s", flush=True)
            if rn <= tol:
                break
            dt = lts(U, J, cfl)[:, None]
        u1 = R6.stage(U, f(U), dt, J)
        u2 = R6.enforce(0.75 * U + 0.25 * R6.stage(u1, f(u1), dt, J), J)
        U = R6.enforce((1.0 / 3.0) * U + (2.0 / 3.0) * R6.stage(u2, f(u2), dt, J), J)
        done = n + 1
        if n % 200 == 0 and not R6.prim_ok(U):
            print(f"{tag} non-positive state at step {n}", flush=True)
            break
    rn = float(jnp.linalg.norm(f(U))) / R0
    return U, dict(hist=hist, steps=done, r_rel=rn,
                   t=time.perf_counter() - t0)


def frozen_newton6(U, J, R0, lim="bj", tol=1e-6, nsteps=12, plus=True,
                   chunk=CHUNK, pt=5.0, grow=3.0, verbose=True, freeze=True):
    """Newton on the frozen limiter branch (F.branch_ov) with pseudo-transient
    continuation: the matrix is  A - diag(1/dt)  with dt = pt*lts(U), and pt is
    multiplied by `grow` every iteration.  The first iterations are therefore an
    implicit LTS step (robust), the last ones pure Newton (quadratic).  The
    limiter branch is re-selected from the current state each iteration, so the
    frozen side is carried along the pseudo-time path."""
    M = J["_M"]
    nc = J["nc"]
    U = np.array(U, float)
    U0 = U.copy()
    out = dict(hist=[], pt=[], t_jac=[], m=0, branch="+" if plus else "-")
    p = float(pt)
    for it in range(nsteps):
        Lm = F.fields(U, J, M)
        ev = F.event_table(Lm, M, lim, TAU_POOL, mask_cells=M["interior"])
        wins = F.select_events(ev, 64, Lm)
        ov = None
        if freeze and wins:
            ov = F.branch_ov(wins, "+" if plus else "-", Lm, M, lim)
        out["m"] = len(wins)
        f = jax.jit(lambda q: R6.residual_rans(q, J, lim, ov))
        R = np.asarray(f(jnp.asarray(U))).ravel()
        rn = float(np.linalg.norm(R) / R0)
        out["hist"].append(rn)
        out["pt"].append(p)
        if verbose:
            print(f"    newton {it}: |R|/|R0|={rn:.3e}  pt={p:.1f}  m={len(wins)}",
                  flush=True)
        if rn <= tol:
            break
        t = time.perf_counter()
        A = jacobian6(U, J, lim, ov, chunk=chunk).tocsc()
        if p > 0.0:
            dtv = np.asarray(R6.dt_lts(jnp.asarray(U), J)) * p
            dg = np.repeat(1.0 / np.maximum(dtv, 1e-30), NC)
            A = (A - sp.diags(dg)).tocsc()
        out["t_jac"].append(time.perf_counter() - t)
        t = time.perf_counter()
        try:
            lu = spla.splu(A)
        except RuntimeError as exc:
            out["fail"] = f"splu: {exc}"
            break
        out["t_lu"] = time.perf_counter() - t
        out["nnz"] = int(A.nnz)
        dU = lu.solve(-R).reshape(nc, NC)
        alpha, ok = 1.0, False
        for _ in range(18):
            cand = U + alpha * dU
            if R6.prim_ok(cand):
                r_new = float(np.linalg.norm(
                    np.asarray(f(jnp.asarray(cand)))) / R0)
                if r_new < rn * (1.0 - 1e-4 * alpha):
                    ok = True
                    break
            alpha *= 0.5
        if not ok:
            out["fail"] = f"no_descent (pt={p:.1f})"
            if p > 0.0 and it < nsteps - 1:
                p = max(p / 10.0, 1e-3)
                out["fail"] += " -> pt reduced"
                continue
            break
        U = cand
        out["alpha"] = alpha
        p = min(p * grow, 1e9)
        if verbose:
            print(f"      alpha={alpha:.3f} -> {r_new:.3e}", flush=True)
    out["du_rel"] = float(np.linalg.norm(U - U0) / max(np.linalg.norm(U0), 1e-300))
    f = jax.jit(lambda q: R6.residual_rans(q, J, lim))
    out["r_rel"] = float(np.linalg.norm(np.asarray(f(jnp.asarray(U)))) / R0)
    out["converged"] = bool(out["r_rel"] <= tol)
    return U, None, None, out


# ===========================================================================
# 4. fold diagnostics on 6 components
# ===========================================================================
def census(Lm, M, lim, taus):
    k, rmin, rsec = F.binding(Lm, lim)
    gap = np.abs(rsec - rmin)
    rows = []
    ncp = Lm["r"].shape[-1]
    for tau in taus:
        d1 = np.abs(rmin - 1.0)
        d0 = np.abs(rmin)
        m1 = (d1 <= tau) & np.isfinite(rmin)
        m0 = (d0 <= tau) & np.isfinite(rmin) & (~m1)
        if lim == "vl":                 # van Leer is C1 at r = 1: no r1 events
            m1 = np.zeros_like(m1)
            m0 = (d0 <= tau) & np.isfinite(rmin)
        msk = m1 | m0
        if not F._cw(lim):
            msk = np.repeat(msk[:, :1], ncp, axis=1)
            m1 = np.repeat(m1[:, :1], ncp, axis=1)
            m0 = np.repeat(m0[:, :1], ncp, axis=1)
        ii, cc = np.nonzero(msk)
        cells = np.unique(ii)
        fset = {(int(a), int(k[a, c])) for a, c in zip(ii, cc)}
        npair = 0
        for a, c in zip(ii, cc):
            nbx = int(M["tab"][a, k[a, c]])
            if nbx < M["nc"]:
                w = np.nonzero(M["tab"][nbx, :M["cnt"][nbx]] == a)[0]
                if w.size and (nbx, int(w[0])) in fset:
                    npair += 1
        percell = {}
        for a, c in zip(ii, cc):
            percell[int(a)] = percell.get(int(a), 0) + 1
        multi = sum(1 for v in percell.values() if v >= 2)
        rows.append(dict(
            tau=tau, n_event=int(len(ii)),
            n_event_interior=int(M["interior"][ii].sum()) if len(ii) else 0,
            n_r1=int(m1.sum()), n_r0=int(m0.sum()),
            n_face=len(fset), n_cell=len(cells),
            per_cell=len(ii) / M["nc"],
            frac_paired=(npair / len(ii)) if len(ii) else 0.0,
            n_cell_multi=multi,
            frac_cell_multi=(multi / len(cells)) if len(cells) else 0.0,
            max_per_cell=max(percell.values()) if percell else 0,
            by_comp={c: int((cc == c).sum()) for c in range(ncp)}))
    return rows


def identity6(M, J, U, lim, mmax=24, verbose=True):
    """Rank-sum factor S_e = Phi_e w_e^T vs the one-sided difference dA."""
    Lm = F.fields(U, J, M)
    nc = M["nc"]
    N = NC * nc
    ev = F.event_table(Lm, M, lim, TAU_POOL, mask_cells=M["interior"])
    pool = len(ev)
    wins = F.select_events(ev, mmax, Lm)
    if verbose:
        print(f"  identity: pool {pool}, selected {len(wins)}", flush=True)
    if len(wins) < 2:
        return None
    rs = set()
    for e in wins:
        P = e["cell"]
        rs.add(P)
        rs.update(int(q) for q in M["tab"][P, :M["cnt"][P]] if q < nc)
    cells = np.array(sorted(rs))
    ovp = F.branch_ov(wins, "+", Lm, M, lim)
    ovm = F.branch_ov(wins, "-", Lm, M, lim)
    dA = (jac_rows6(U, J, lim, ovp, cells) -
          jac_rows6(U, J, lim, ovm, cells)).tocsr()
    Phi = phi_columns6(U, J, lim, wins)
    m = len(wins)
    W = np.zeros((m, N))
    Ws = np.zeros((m, N))
    for kk, e in enumerate(wins):
        P, kx = e["cell"], e["k"]
        nbx = int(M["tab"][P, kx])
        for sd, sg in (("+", 1.0), ("-", -1.0)):
            for (q, c), v in F.phi_deriv(Lm, M, e, sd, lim).items():
                W[kk, NC * q + c] += sg * v
                if q in (P, nbx):
                    Ws[kk, NC * q + c] += sg * v
    S = sp.csr_matrix((N, N))
    for kk in range(m):
        nz = np.nonzero(Phi[:, kk])[0]
        cnz = np.nonzero(W[kk])[0]
        if nz.size == 0 or cnz.size == 0:
            continue
        blk = np.outer(Phi[nz, kk], W[kk][cnz])
        S = S + sp.csr_matrix((blk.ravel(),
                               (np.repeat(nz, cnz.size), np.tile(cnz, nz.size))),
                              shape=(N, N))
    nd = np.linalg.norm(dA.data)
    out = dict(m=m, pool=pool, n_rows=int(cells.size),
               fro_norm=float(nd),
               fro_rel_delta=float(np.linalg.norm((dA - S).data) / max(nd, 1e-300)),
               frac_support=float(dA.nnz / max(S.nnz, 1)))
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
    Qa, Ra = np.linalg.qr(Phi)
    Qb, Rb = np.linalg.qr(W.T)
    sv = np.sort(np.linalg.svd(Ra @ Rb.T, compute_uv=False))[::-1]
    out.update(rank_sum=int((sv > 1e-10 * sv[0]).sum()),
               sv_min_ratio=float(sv[-1] / sv[0]),
               sv=[float(v) for v in sv[:8]])
    rn, cn = dA.nonzero()
    rN, cN = np.unique(rn), np.unique(cn)
    if len(rN) and len(cN):
        blk = np.asarray(dA[rN][:, cN].todense())
        s2 = np.linalg.svd(blk, compute_uv=False)
        out["rank_dA"] = int((s2 > 1e-10 * max(s2[0], 1e-300)).sum())
        out["sv_dA_ratio"] = [float(s2[0] / max(v, 1e-300)) for v in s2[:6]]
    out["events"] = [dict(cell=e["cell"], comp=e["comp"], k=e["k"],
                          type=e["type"], r=e["r"], gap=e["gap"]) for e in wins]
    return out


def d_eta6(M, J, U, lim, idn, A=None, niter=20):
    """d and eta: X = A^{-1} Phi on the steady operator, d = diag(W X)."""
    nc = M["nc"]
    N = NC * nc
    Lm = F.fields(U, J, M)
    evs = idn["events"]
    Phi = phi_columns6(U, J, lim, evs)
    W = np.zeros((len(evs), N))
    for kk, e in enumerate(evs):
        for sd, sg in (("+", 1.0), ("-", -1.0)):
            for (q, c), v in F.phi_deriv(Lm, M, e, sd, lim).items():
                W[kk, NC * q + c] += sg * v
    t = time.perf_counter()
    reused = A is not None
    if A is None:
        A = jacobian6(U, J, lim).tocsc()
    t_j = time.perf_counter() - t
    t = time.perf_counter()
    lu = spla.splu(A)
    X = lu.solve(Phi)
    out = dict(m=len(evs), t_jac=t_j, t_lu=time.perf_counter() - t,
               nnz=int(A.nnz), fill=int(lu.L.nnz + lu.U.nnz), A_reused=reused,
               mem_mb=peak_mb(),
               solve_resid=float(np.linalg.norm(A @ X - Phi) / np.linalg.norm(Phi)))
    # condition estimate (power iteration, sigma_max and sigma_min)
    rng = np.random.default_rng(0)
    v = rng.standard_normal(N)
    v /= np.linalg.norm(v)
    smax, prev = 0.0, 0.0
    for it in range(niter):
        w = A @ v
        z = A.T @ w
        nz = float(np.linalg.norm(z))
        if nz == 0.0:
            break
        v = z / nz
        smax = float(np.linalg.norm(w))
        if it > 3 and abs(smax - prev) < 1e-3 * smax:
            break
        prev = smax
    v = rng.standard_normal(N)
    v /= np.linalg.norm(v)
    smin, prev = 0.0, 0.0
    for it in range(niter):
        z = lu.solve(lu.solve(v), trans="T")
        nz = float(np.linalg.norm(z))
        if nz == 0.0:
            break
        v = z / nz
        smin = float(1.0 / np.sqrt(max(nz, 1e-300)))
        if it > 3 and abs(smin - prev) < 1e-3 * smin:
            break
        prev = smin
    out["cond"] = dict(sigma_max=smax, sigma_min=smin,
                       cond=float(smax / max(smin, 1e-300)))
    Gm = W @ X
    dd = np.array([Gm[kk, kk] for kk in range(len(evs))])
    out["d"] = dict(n=len(evs), med=float(np.median(np.abs(dd))),
                    q10=float(np.percentile(np.abs(dd), 10)),
                    q90=float(np.percentile(np.abs(dd), 90)),
                    min=float(np.abs(dd).min()), max=float(np.abs(dd).max()),
                    n_gt1=int((np.abs(dd) > 1).sum()),
                    values=[float(x) for x in dd])
    out["eta"] = float(np.linalg.norm(Gm, 2))
    out["offdiag_ratio"] = float(np.linalg.norm(Gm - np.diag(np.diag(Gm))) /
                                 max(np.linalg.norm(Gm), 1e-300))
    return out


# ===========================================================================
# 5. main
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nwall", type=int, default=200)
    ap.add_argument("--hw", type=float, default=0.006)
    ap.add_argument("--hmax", type=float, default=0.03)
    ap.add_argument("--growth", type=float, default=0.11)
    ap.add_argument("--jitter", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--p2", type=float, default=0.55)
    ap.add_argument("--mu", type=float, default=5e-6)
    ap.add_argument("--wall", default="lowre", choices=["lowre", "auto"],
                    help="omega wall condition: y+~1 low-Re or y+-insensitive")
    ap.add_argument("--k-in", type=float, default=1.5e-4)
    ap.add_argument("--w-in", type=float, default=3.0)
    ap.add_argument("--w-floor", type=float, default=1e-6,
                    help="omega floor as a fraction of omega_in")
    ap.add_argument("--stage", default="lts", help="lts|eps|newton|all")
    ap.add_argument("--lts", type=int, default=2000)
    ap.add_argument("--cfl", type=float, default=0.6)
    ap.add_argument("--newton", type=int, default=10)
    ap.add_argument("--pt", type=float, default=5.0,
                    help="initial pseudo-transient CFL for Newton")
    ap.add_argument("--freeze", type=int, default=0,
                    help="1 = branch_ov on the event set, 0 = exact limiter")
    ap.add_argument("--eps", type=str, default="1e-2,1e-3,1e-4")
    ap.add_argument("--eps-lts", type=int, default=600)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--mmax", type=int, default=24)
    ap.add_argument("--skip-diag", action="store_true")
    ap.add_argument("--load", default="", help="resume from a state .npz")
    ap.add_argument("--out", default="ranscasc_out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.perf_counter()
    M = C.make_cascade_mesh(n_wall=args.nwall, h_wall=args.hw, h_max=args.hmax,
                            growth=args.growth, jitter=args.jitter,
                            seed=args.seed, verbose=True)
    M["dw"] = wall_distance(M)
    J = pack6_casc(M, mu=args.mu, p2=args.p2, k_in=args.k_in, w_in=args.w_in,
                   w_floor=args.w_floor * args.w_in)
    J["wall_model"] = args.wall
    J["_M"] = M
    J["_A2"] = cell_support(M)
    J["_color"] = color_cells(J["_A2"])
    print(f"jacobian colouring: {int(J['_color'].max()) + 1} colours, "
          f"{int(J['_color'].max()) + 1}*{NC} JVPs, "
          f"{J['_A2'].nnz / M['nc']:.1f} cells/row support", flush=True)
    F.ghosts = ghosts6_casc
    R6.ghosts6 = ghosts6_casc
    ms = C.mesh_stats(M)
    ms["dw_min"] = float(M["dw"].min())
    ms["t_mesh"] = time.perf_counter() - t0
    print(f"mesh {ms}", flush=True)
    U_init = init_state_casc(J, M)
    J["smeps"] = 1e-2
    f = jax.jit(lambda q: R6.residual_rans(q, J, "bj"))
    R0 = float(jnp.linalg.norm(f(U_init)))
    U = U_init
    if args.load:
        U = jnp.asarray(np.load(args.load)["U"])
        print(f"loaded {args.load}", flush=True)
    print(f"R0 {R0:.4e}  prim_ok {R6.prim_ok(U)}", flush=True)
    res = dict(mesh=ms, R0=R0, p2=args.p2, mu=args.mu, k_in=args.k_in,
               w_in=args.w_in, ncell=M["nc"], wall=args.wall)
    np.savez_compressed(os.path.join(args.out, "state0.npz"),
                        U=np.asarray(U), xc=M["xc"], dw=M["dw"])

    def save(name, U, **extra):
        res[name] = extra
        np.savez_compressed(os.path.join(args.out, f"state_{name}.npz"),
                            U=np.asarray(U))
        with open(os.path.join(args.out, "rans_casc.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=float)

    st = args.stage
    if st in ("lts", "all"):
        U, o = run_explicit(U, J, R0, args.cfl, args.lts, args.tol, tag="lts")
        save("lts", U, **o)
        print(f"LTS: {o['steps']} steps  |R|/|R0|={o['r_rel']:.3e}  "
              f"{o['t']:.0f}s", flush=True)
        if not R6.prim_ok(U):
            print("LTS produced a non-positive state; stopping before Newton",
                  flush=True)
            return
    if st in ("eps", "all"):
        for eps in [float(e) for e in args.eps.split(",")]:
            J["smeps"] = eps
            print(f"--- eps = {eps:g} ---", flush=True)
            U, o = run_explicit(U, J, R0, args.cfl, args.eps_lts, args.tol,
                                tag=f"eps{eps:g}", lim="sm")
            save(f"eps{eps:g}", U, **o)
            print(f"eps {eps:g}: |R|/|R0|={o['r_rel']:.3e}  {o['t']:.0f}s",
                  flush=True)
        J["smeps"] = 1e-2
    if st in ("newton", "all"):
        for keep in (True, False):
            Jl = dict(J)
            Jl["smeps"] = 1e-2
            try:
                U2, A, lu, o = frozen_newton6(U, Jl, R0, "bj", args.tol,
                                              args.newton, True, args.chunk,
                                              pt=args.pt,
                                              freeze=bool(args.freeze))
            except Exception as exc:
                print(f"newton (+): {type(exc).__name__}: {exc}", flush=True)
                continue
            save("newton_plus" if keep else "newton_minus", U2, **o)
            if o["converged"]:
                U = U2
                break
    # ---- diagnostics on the final state -------------------------------
    if not args.skip_diag:
        Lm = F.fields(U, J, M)
        cns = census(Lm, M, "bj", [1e-2, 1e-3, 1e-4])
        for r in cns:
            print(f"  census tau={r['tau']:g}: {r['n_event']} events, "
                  f"paired {r['frac_paired']:.3f}, multi-cell "
                  f"{r['frac_cell_multi']:.3f}", flush=True)
        res["census"] = cns
        idn = identity6(M, J, U, "bj", args.mmax)
        if idn is not None:
            res["identity"] = idn
            print(f"  identity: m={idn['m']} rank_sum={idn['rank_sum']} "
                  f"rank_dA={idn.get('rank_dA')} "
                  f"fro_rel={idn['fro_rel_delta']:.3e}", flush=True)
            try:
                res["d_eta"] = d_eta6(M, J, U, "bj", idn)
                print(f"  d/eta: eta={res['d_eta']['eta']:.3f} "
                      f"cond={res['d_eta']['cond']['cond']:.3e}", flush=True)
            except Exception as exc:
                res["d_eta_error"] = f"{type(exc).__name__}: {exc}"
        res["cons"] = mass_balance(U, J, M)
        res["diag"] = field_diag(U, J, M)
    res["wall_s"] = time.perf_counter() - t0
    res["peak_mb"] = peak_mb()
    with open(os.path.join(args.out, "rans_casc.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    np.savez_compressed(os.path.join(args.out, "state_final.npz"),
                        U=np.asarray(U))
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("census", "identity")}, indent=1,
                     default=float), flush=True)


def field_diag(U, J, M):
    rho, u, v, p, T, k, w = F.prim6(np.asarray(U))
    mu = J["mu"]
    Uext = np.concatenate([np.asarray(U), np.asarray(ghosts6_casc(U, J))], axis=0)
    d = Uext[np.asarray(J["tab"])] - Uext[:M["nc"]][:, None, :]
    g = np.einsum("nkx,nkc->nxc", np.asarray(J["cvec"]), d)
    gu = (g[:, :, 1] - u[:, None] * g[:, :, 0]) / rho[:, None]
    tauw = mu * gu[:, 1]
    fw = np.asarray(M["bwall"])
    own = np.asarray(M["own"])[fw]
    fa = np.asarray(M["fa"])[fw]
    nrm = np.asarray(M["fn"])[fw]
    pb = p[own]
    fvec = np.stack([pb * nrm[:, 0] + tauw[own] * nrm[:, 1],
                     pb * nrm[:, 1] + tauw[own] * nrm[:, 0]], 1)
    Fx, Fy = float(np.sum(fvec[:, 0] * fa)), float(np.sum(fvec[:, 1] * fa))
    ut = float(np.sqrt(np.abs(np.mean(tauw[own])) / np.mean(rho[own])))
    y1 = float(np.min(np.asarray(M["dw"])[own]))
    return dict(mach_max=float(np.max(np.hypot(u, v) / np.sqrt(GAMMA * p / rho))),
                mach_out=C.outlet_mach(np.asarray(U), M)[:2],
                k=[float(k.min()), float(k.max())],
                w=[float(w.min()), float(w.max())],
                T=[float(T.min()), float(T.max())],
                p=[float(p.min()), float(p.max())],
                Fx=Fx, Fy=Fy, u_tau=ut, y1=y1, yplus=y1 * ut * float(np.mean(rho)) / mu,
                mut_max=float(np.max(np.asarray(R6._mut(U, J)))))


def mass_balance(U, J, M):
    """sum_cells R*vol = -(boundary fluxes); the 4 flow equations have no
    volumetric source so their identity must close to machine zero."""
    Ug = jnp.asarray(U)          # jnp clamps ghost indices, numpy does not
    Ft = np.asarray(R6.face_flux(Ug, J, "bj"))
    b = np.asarray(J["bidx"])
    fa = np.asarray(M["fa"])[b]
    net = np.sum(Ft[b] * fa[:, None], axis=0)
    R = np.asarray(R6.residual_rans(Ug, J, "bj"))
    tot = np.sum(R * np.asarray(M["vol"])[:, None], axis=0)
    scale = max(float(np.sum(np.abs(Ft[b]) * fa[:, None])), 1e-30)
    return dict(net=[float(x) for x in net], res_sum=[float(x) for x in tot],
                ident_rel_flow=float(np.max(np.abs(tot[:4] + net[:4])) / scale),
                mass_imbalance=float(net[0]),
                momentum_imbalance=float(np.hypot(net[1], net[2])),
                src_k=float(tot[4] + net[4]), src_w=float(tot[5] + net[5]))


if __name__ == "__main__":
    main()
