"""E1: non-periodic channel (inflow / outflow / slip walls).

Stage solve    : pseudo-transient continuation to a steady state, record cost
Stage analyse  : limiter census (tau sweep), rank-sum identity by event index,
                 d distribution, eta(m), cond(A) / sigma_min
Stage all      : both, in one process (state kept in memory)

The flow: supersonic M=2 channel flow (Lx=Ly=1) with a transverse pressure bump
imposed at the inlet.  The bump generates an oblique shock that reflects between
the two slip walls, so the steady field is genuinely 2D and limiter-active.
The inlet is Dirichlet, hence A = dR/dU has no conservation null mode.
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import jax
import jax.numpy as jnp

sys.path.insert(0, "/workspace/d1p_2d")
import fvm2d as F

GAMMA = F.GAMMA
NPROC = int(os.environ.get("NPROC_E1", "5"))


# ===========================================================================
# experiment 2: local spectral radius on every face
#
#   lambda_f = max( |u_n,L| + c_L , |u_n,R| + c_R )
#
# instead of the global constant lambda = 1.5 max(|u|+c).  Everything else
# (MUSCL slopes, limiter, BCs, Jacobian machinery, analysis) is untouched: the
# residual below is fvm2d.residual_np with lam replaced, and it is installed
# into the fvm2d module *before* the first JVP is traced, so jac_blocks_np and
# every analysis routine see the same operator.
# ===========================================================================
def _srad(W, axis):
    rho, u, v, p = F.prim(W)
    c = jnp.sqrt(GAMMA * p / rho)
    s = jnp.abs(u) + c if axis == 0 else jnp.abs(v) + c
    return s[..., None]


def residual_np_local(U, dx, dy, lam, lim, bc, ovx=None, ovy=None,
                      sx=None, sy=None):
    """fvm2d.residual_np with lambda_f per face.  `lam` is ignored."""
    if sx is None or sy is None:
        Up, sxc, syc = F.slopes_np(U, lim, bc, ovx, ovy)
        sx = sxc if sx is None else sx
        sy = syc if sy is None else sy
    else:
        Up = F.pad_state(U, bc)
    ULx = Up + 0.5 * sx
    URx = jnp.roll(Up, -1, axis=0) - 0.5 * jnp.roll(sx, -1, axis=0)
    lx = jnp.maximum(_srad(ULx, 0), _srad(URx, 0))
    Fx = 0.5 * (F.flux(ULx, 0) + F.flux(URx, 0)) - 0.5 * lx * (URx - ULx)
    ULy = Up + 0.5 * sy
    URy = jnp.roll(Up, -1, axis=1) - 0.5 * jnp.roll(sy, -1, axis=1)
    ly = jnp.maximum(_srad(ULy, 1), _srad(URy, 1))
    Fy = 0.5 * (F.flux(ULy, 1) + F.flux(URy, 1)) - 0.5 * ly * (URy - ULy)
    R = -(Fx - jnp.roll(Fx, 1, axis=0)) / dx - (Fy - jnp.roll(Fy, 1, axis=1)) / dy
    return R[1:-1, 1:-1]


F.residual_np = residual_np_local


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------------------------
def inlet_state(ny, M=2.0, d0=0.45, p0=1.0):
    """Supersonic inlet, uniform p and rho (so c = 1, M = |u|), with a transverse
    deflection delta(y) = -d0 sin(2 pi y).  delta vanishes at both walls, so the
    inlet data are consistent with the slip walls; the compression/expansion fan
    it launches reflects between the walls and steepens into an oblique shock
    train.  Steady, genuinely 2D, and A = dR/dU is non-singular (Dirichlet inlet
    removes the conservation null mode of the periodic operator)."""
    y = (np.arange(ny) + 0.5) / ny
    d = -d0 * np.sin(2 * np.pi * y)
    p = np.full(ny, p0)
    rho = 1.4 * p
    U = np.zeros((ny, 4))
    U[:, 0] = rho
    U[:, 1] = rho * M * np.cos(d)
    U[:, 2] = rho * M * np.sin(d)
    U[:, 3] = p / (GAMMA - 1.0) + 0.5 * rho * M * M
    return U


def prim_np(U):
    rho = U[..., 0]
    u = U[..., 1] / rho
    v = U[..., 2] / rho
    p = (GAMMA - 1.0) * (U[..., 3] - 0.5 * rho * (u * u + v * v))
    return rho, u, v, p


def lam_of(U):
    rho, u, v, p = prim_np(np.asarray(U))
    return float(np.max(np.sqrt(u * u + v * v) + np.sqrt(GAMMA * p / rho)))


def pos_ok(Un):
    rho, u, v, p = prim_np(np.asarray(Un))
    return bool(np.all(rho > 1e-9) and np.all(p > 1e-9))


# ---------------------------------------------------------------------------
def solve_steady(nx, ny, lim, Uin, cfl=0.4, lts_max=20000, newton_max=8,
                 tol_exp=1e-6, tol=1e-10, verbose=True):
    """Two phases, both reported separately:
      A explicit SSP-RK3 with *local* time stepping (per-cell dt from the local
        spectral radius) to drive ||R||/||R0|| down to tol_exp;
      B Newton on R(U)=0 (dt = infinity) from that state, cost = one Jacobian +
        one sparse LU per iteration -- these are the numbers the cost model uses.
    Local time stepping is used only as a steady-state accelerator; the steady
    state solves R=0 and does not depend on the pseudo-time path."""
    dx = dy = 1.0 / nx
    bc = dict(left=jnp.asarray(Uin), right=None)
    U = jnp.asarray(np.repeat(Uin[None, :, :], nx, axis=0))
    lam = 1.2 * lam_of(U)
    R = jax.jit(lambda q, lm: F.residual_np(q, dx, dy, lm, lim, bc))
    R0 = float(jnp.linalg.norm(R(U, lam)))
    R(U, lam).block_until_ready()

    st = dict(nx=nx, ny=ny, lim=lim, lam0=lam, R0=R0, newton_steps=[],
              n_lts=0, t_jac=0.0, t_lu=0.0, t_exp=0.0)
    t0 = time.perf_counter()

    # ---------------- phase A: explicit LTS -------------------------------
    dt = jnp.zeros((nx, ny, 1))
    hist = []
    for n in range(lts_max):
        if n % 100 == 0:
            lam = 1.2 * lam_of(U)
            rho, u, v, p = (np.asarray(z) for z in prim_np(np.asarray(U)))
            spd = np.sqrt(u * u + v * v) + np.sqrt(GAMMA * p / rho)
            dt = jnp.asarray(cfl * dx / (2.0 * spd))[..., None]
            rn = float(jnp.linalg.norm(R(U, lam))) / R0
            hist.append((n, rn))
            if rn <= tol_exp:
                break
        k1 = R(U, lam)
        k2 = R(U + dt * k1, lam)
        k3 = R(U + 0.25 * dt * (k1 + k2), lam)
        U = U + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3)
        st["n_lts"] = n + 1
    st["t_exp"] = time.perf_counter() - t0
    tau_pt = float(jnp.max(dt)) if hasattr(dt, "shape") else 0.0
    st["tau_pt"] = tau_pt
    st["lts_hist"] = hist
    st["r_after_lts"] = float(jnp.linalg.norm(R(U, lam))) / R0

    # ---------------- phase B: Newton on R = 0 ----------------------------
    rn = st["r_after_lts"]
    for it in range(newton_max):
        if rn <= tol:
            break
        t = time.perf_counter()
        Rv = np.asarray(R(U, lam)).ravel()
        t_res = time.perf_counter() - t
        t = time.perf_counter()
        blk = F.jac_blocks_np(U, dx, dy, lam, lim, bc)
        A = F.blocks_to_csr_np(blk, nx, ny)
        del blk
        t_jac = time.perf_counter() - t
        t = time.perf_counter()
        lu = spla.splu(A.tocsc())
        dU = lu.solve(-Rv)
        del lu
        t_lu = time.perf_counter() - t
        tau = None                       # pure Newton first
        if not np.all(np.isfinite(dU)):
            st["newton_fail"] = True
            break
        def _try(dvec, alpha0=1.0):
            a = alpha0
            for _ in range(14):
                Ut = U + a * jnp.asarray(dvec.reshape(nx, ny, 4))
                if pos_ok(Ut) and float(jnp.linalg.norm(R(Ut, lam))) < rn * R0:
                    return a, Ut
                a *= 0.5
            return 0.0, None
        alpha, Ut = _try(dU)
        tau = None
        if alpha == 0.0:                 # pseudo-transient fallback: (A + I/tau)
            tau = tau_pt
            for _ in range(8):
                lu2 = spla.splu((A + sp.identity(A.shape[0], format="csr")
                                 / tau).tocsc())
                dU2 = lu2.solve(-Rv)
                del lu2
                alpha, Ut = _try(dU2)
                if alpha > 0.0:
                    break
                tau *= 0.1
        if alpha == 0.0:
            st["newton_fail"] = True
            break
        U = Ut
        rn_new = float(jnp.linalg.norm(R(U, lam))) / R0
        st["newton_steps"].append(dict(it=it, r_before=rn, r_after=rn_new,
                                       alpha=alpha, tau=tau, t_jac=t_jac,
                                       t_lu=t_lu, t_res=t_res))
        st["t_jac"] += t_jac
        st["t_lu"] += t_lu
        if verbose:
            print(f"  newton {it} |R|/|R0| {rn:.3e} -> {rn_new:.3e} "
                  f"alpha={alpha:.2f} jac={t_jac:.2f}s lu={t_lu:.2f}s", flush=True)
        rn = rn_new
    st["r_rel"] = rn
    st["newton_total"] = len(st["newton_steps"])
    st["t_wall"] = time.perf_counter() - t0
    st["mem_peak_mb"] = peak_mb()
    st["U"] = np.asarray(U)
    st["lam"] = lam
    st["bc"] = bc
    return st


# ---------------------------------------------------------------------------
# events
# ---------------------------------------------------------------------------
def event_list(rf, lim, tau, interior_only=False, nx=None, ny=None):
    """Kink events as (dir, comp, i, j, type).  rinf (b=0, a>0) is kept as its own
    class and *includes* the exact polar b=0 (r=+-inf), unlike the pilot."""
    out = []
    for name in ("x", "y"):
        r, a, b = rf[name]["r"], rf[name]["a"], rf[name]["b"]
        ok = np.isfinite(r)
        m0 = ok & (np.abs(r) <= tau) & (b > 0.0)
        mi = (np.abs(b) <= tau * np.abs(a)) & (a > 0.0)
        ms = {"r0": m0, "rinf": mi}
        if lim == "minmod":
            ms["r1"] = ok & (np.abs(r - 1.0) <= tau) & (a * b > 0.0) & (b > 0.0)
        for tname, m in ms.items():
            ii, jj, cc = np.nonzero(np.asarray(m, dtype=bool))
            for i, j, c in zip(ii, jj, cc):
                if interior_only and (i < 1 or i > nx - 2 or j < 1 or j > ny - 2):
                    continue
                rv = r[i, j, c]
                kap = {"r0": 0.0, "r1": 1.0, "rinf": np.inf}[tname]
                dist = np.inf if tname == "rinf" else abs(rv - kap)
                out.append(dict(dir=name, comp=int(c), i=int(i), j=int(j),
                                type=tname, r=float(rv), a=float(a[i, j, c]),
                                b=float(b[i, j, c]), dist=float(dist)))
    return out


def census(rf, lim, tau_list, nx, ny, interior_only=False):
    rows = []
    for tau in tau_list:
        ev = event_list(rf, lim, tau, interior_only, nx, ny)
        cnt = {"r0": 0, "r1": 0, "rinf": 0}
        percell = np.zeros((nx, ny), np.int32)
        faces = {}
        for e in ev:
            cnt[e["type"]] += 1
            percell[e["i"], e["j"]] += 1
            faces[(e["dir"], e["comp"], e["i"], e["j"])] = True
        # pairing: two events in the same (dir,comp) on adjacent cells share a face
        npaired = 0
        for e in ev:
            i, j = e["i"], e["j"]
            if e["dir"] == "x":
                nb = [(i - 1, j), (i + 1, j)]
            else:
                nb = [(i, j - 1), (i, j + 1)]
            if any((e["dir"], e["comp"], a, b) in faces for a, b in nb):
                npaired += 1
        # faces touched: each event touches the two faces normal to its direction
        fset = set()
        for e in ev:
            i, j = e["i"], e["j"]
            if e["dir"] == "x":
                fset.add(("x", i, j)); fset.add(("x", i + 1, j))
            else:
                fset.add(("y", i, j)); fset.add(("y", i, j + 1))
        ncell_ev = int((percell > 0).sum())
        hist = {str(k): int(v) for k, v in zip(*np.unique(percell[percell > 0],
                                                         return_counts=True))}
        ncell_tot = (nx - 2) * (ny - 2) if interior_only else nx * ny
        rows.append(dict(tau=tau, n_event=len(ev), by_type=cnt,
                         per_cell=len(ev) / ncell_tot,
                         per_face=len(ev) / (2.0 * ncell_tot),
                         n_face=len(fset), n_cell_ev=ncell_ev,
                         hist=hist,
                         frac_cell1=(hist.get("1", 0) / ncell_ev if ncell_ev else 0.0),
                         frac_cell_multi=((ncell_ev - hist.get("1", 0)) / ncell_ev
                                          if ncell_ev else 0.0),
                         frac_paired=(npaired / len(ev) if ev else 0.0),
                         n_cell_ge2=int((percell >= 2).sum()),
                         max_per_cell=int(percell.max()) if len(ev) else 0,
                         boundary_frac=float(np.mean(
                             [(e["i"] in (0, nx - 1)) or (e["j"] in (0, ny - 1))
                              for e in ev])) if ev else 0.0))
    return rows


# ---------------------------------------------------------------------------
def snap_events(U, ev_sel, nx, ny, niter=10):
    """Drive each selected event exactly onto its kink (a=0 for r0, a=b for r1,
    b=0 for rinf) by Gauss-Seidel sweeps of minimum-norm single-constraint
    steps.  The selected events are stencil-disjoint within each (direction,
    component), so one sweep satisfies each constraint to first order; a few
    sweeps converge.  No global normal equations are formed, so one near-pole
    event cannot poison the whole set."""
    U0 = np.array(U, dtype=float)
    U = U0.copy()
    bc = dict(left=jnp.asarray(BCREF["left"]), right=None)
    for _ in range(niter):
        rf = F.r_fields_np(U, bc)
        for e in ev_sel:
            d, i, j, c = e["dir"], e["i"], e["j"], e["comp"]
            a = rf[d]["a"][i, j, c]
            b = rf[d]["b"][i, j, c]
            if e["type"] == "rinf":
                g = (-1.0, 1.0)                       # grad of b = U_{i+1}-U_i
                tgt = -b
                cells = ((i, j), (i + 1, j)) if d == "x" else ((i, j), (i, j + 1))
            else:
                tgt = {"r0": 0.0, "r1": 1.0}[e["type"]] - a / b
                g = (1.0 / b + a / (b * b), -1.0 / b, -a / (b * b))
                cells = (((i, j), (i - 1, j), (i + 1, j)) if d == "x"
                         else ((i, j), (i, j - 1), (i, j + 1)))
            gg = sum(v * v for v in g)
            if not np.isfinite(gg) or gg == 0.0:
                continue
            k = tgt / gg
            for (ci, cj), gv in zip(cells, g):
                U[ci, cj, c] += k * gv
    rf = F.r_fields_np(U, bc)
    dist = []
    for e in ev_sel:
        if e["type"] == "rinf":
            dist.append(abs(rf[e["dir"]]["b"][e["i"], e["j"], e["comp"]]))
        else:
            dist.append(abs(rf[e["dir"]]["r"][e["i"], e["j"], e["comp"]]
                            - {"r0": 0.0, "r1": 1.0}[e["type"]]))
    return U, float(np.linalg.norm(U - U0) / np.linalg.norm(U)), (max(dist) if dist else 0.0)


def select_events(ev, mmax):
    """Greedy, closest-first, with two filters:
    i) conditioning: cells whose |b| is tiny make grad r ~ 1/b and poison the
       minimum-norm snap (a near-pole behaves like r=inf, not like r=kappa);
    ii) separation: two events of the same (direction, component) closer than 3
       cells impose contradictory constraints (a_i=0 forces b_{i-1}=0, which
       forbids r_{i-1}=1), so they cannot both be snapped.  Different components
       and directions are independent."""
    bs = np.median([abs(e["b"]) for e in ev]) if ev else 1.0
    thr = 1e-2 * bs
    seen_ok = {}
    out = []
    ninf = [e for e in ev if e["type"] == "rinf"]
    ninf.sort(key=lambda z: z["dist"] if np.isfinite(z["dist"]) else 0.0)
    rest = sorted([e for e in ev if e["type"] != "rinf"], key=lambda z: z["dist"])
    # reserve a few slots for the r=inf family so that it is always represented
    order = rest[:max(mmax - 4, 1)] + ninf[:4]
    n_inf = 0
    for e in order:
        if e["type"] == "rinf":
            if abs(e["a"]) < thr:
                continue
        elif abs(e["b"]) < thr:
            continue
        if e["type"] == "rinf":
            if n_inf >= 4:
                continue
        key = (e["dir"], e["comp"])
        pos = e["i"] if e["dir"] == "x" else e["j"]
        acc = seen_ok.setdefault(key, [])
        if any(abs(pos - q) < 3 for q in acc):
            continue
        acc.append(pos)
        if e["type"] == "rinf":
            n_inf += 1
        out.append(e)
        if len(out) >= mmax:
            break
    return out


BCREF = {}


def build_ov(ev, nx, ny, side, lim):
    """Return (ovx, ovy): padded (mask, ca, cb) triples per direction."""
    out = []
    for d in ("x", "y"):
        m = np.zeros((nx + 2, ny + 2, 4), bool)
        ca = np.zeros((nx + 2, ny + 2, 4))
        cb = np.zeros((nx + 2, ny + 2, 4))
        for e in ev:
            if e["dir"] != d:
                continue
            cp, cm = F.KINK_COEF[(lim, e["type"])]
            c = cp if side == "+" else cm
            m[e["i"] + 1, e["j"] + 1, e["comp"]] = True
            ca[e["i"] + 1, e["j"] + 1, e["comp"]] = c[0]
            cb[e["i"] + 1, e["j"] + 1, e["comp"]] = c[1]
        out.append((jnp.asarray(m), jnp.asarray(ca), jnp.asarray(cb)))
    return out[0], out[1]


def sigma_extremes(A, both_lu=True):
    """sigma_max by power iteration on A^T A (matvec only); sigma_min by inverse
    iteration on A^T A when two factorisations fit."""
    n = A.shape[0]
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n)
    x /= np.linalg.norm(x)
    for _ in range(60):
        y = A.T @ (A @ x)
        ny = np.linalg.norm(y)
        x = y / ny
    smax = float(np.sqrt(ny))
    out = dict(smax=smax, norm1=float(np.abs(A).sum(axis=0).max()),
               norminf=float(np.abs(A).sum(axis=1).max()), nnz=int(A.nnz))
    if both_lu:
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
        out.update(smin=smin, cond2=smax / smin if smin > 0 else np.inf,
                   method="ATA inverse iteration (2 LU)")
    else:
        lu = spla.splu(A.tocsc())
        y = rng.standard_normal(n)
        y /= np.linalg.norm(y)
        ny = 1.0
        for _ in range(60):
            z = lu.solve(y)
            ny = np.linalg.norm(z)
            if not np.isfinite(ny) or ny == 0:
                break
            y = z / ny
        out.update(lam_min_est=float(1.0 / ny),
                   method="eigenvalue inverse iteration (1 LU)")
    return out


# ---------------------------------------------------------------------------
# same physical field on a different grid type (bilinear remap, no re-solve)
# ---------------------------------------------------------------------------
def remap(U, nx, ny, nx2, ny2, stretch=None):
    """Tabulate the same physical field at the cell centres of another grid, using
    a bicubic spline (a bilinear one would make the data piecewise linear, i.e.
    a=b inside every cell, and would fabricate r=1 events)."""
    from scipy.interpolate import RectBivariateSpline
    xo = (np.arange(nx) + 0.5) / nx
    yo = (np.arange(ny) + 0.5) / ny
    xn = (np.arange(nx2) + 0.5) / nx2
    yn = (np.arange(ny2) + 0.5) / ny2
    if stretch:
        ax, a = stretch
        f = lambda t: (np.exp(a * t) - 1.0) / (np.exp(a) - 1.0)
        if ax == "y":
            yn = f(yn)
        else:
            xn = f(xn)
    out = np.zeros((nx2, ny2, 4))
    for c in range(4):
        sp = RectBivariateSpline(xo, yo, U[..., c], kx=3, ky=3, s=0)
        out[..., c] = sp(xn, yn)
    return out


def census_of(U, nx, ny, lim, tau_list):
    bc = dict(left=jnp.asarray(U[0, :, :]), right=None)
    rf = F.r_fields_np(U, bc)
    return (rf, census(rf, lim, tau_list, nx, ny),
            census(rf, lim, tau_list, nx, ny, True))


def zero_controls(nx, ny, lim, tau_list, Uin):
    """Two fields that must carry *no* exact kink:
      (i) a genuinely uniform state -> all a=b=0 -> 0 events at every tau;
      (ii) a smooth analytic field with incommensurate phases, so no grid point
           lands exactly on an extremum -> 0 events as tau -> 0."""
    out = {}
    u0 = np.array([1.4, 1.4 * 2.0, 0.0, 1.0 / 0.4 + 0.5 * 1.4 * 4.0])
    Uu = np.broadcast_to(u0.reshape(1, 1, 4), (nx, ny, 4)).copy()
    _, c1, c1i = census_of(Uu, nx, ny, lim, tau_list)
    out["uniform"] = [(r["tau"], r["n_event"], c1i[k]["n_event"])
                      for k, r in enumerate(c1)]
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    s = np.sin(2 * np.pi * x + 0.317)[:, None] * np.cos(2 * np.pi * y + 0.713)[None, :]
    U = np.broadcast_to(u0, (nx, ny, 4)).copy()
    amp = 0.05
    for c in (0, 1, 3):
        U[..., c] *= 1 + amp * s
    U[..., 2] = U[..., 0] * amp * s
    _, c2, c2i = census_of(U, nx, ny, lim, tau_list)
    out["smooth_analytic"] = [(r["tau"], r["n_event"], c2i[k]["n_event"],
                               c2i[k]["by_type"]) for k, r in enumerate(c2)]
    return out


# ---------------------------------------------------------------------------
def analyse(st, tau_list, mmax=96, two_lu=True, verbose=True):
    U = st["U"]
    nx, ny, lim, lam = st["nx"], st["ny"], st["lim"], st["lam"]
    bc = dict(left=jnp.asarray(st["Uin"]), right=None)
    bcrf = dict(left=jnp.asarray(st["Uin"]), right=None)
    dx = dy = 1.0 / nx
    Uj = jnp.asarray(U)
    res = dict(nx=nx, ny=ny, lim=lim, lam=lam)

    # ---- flow diagnostics ------------------------------------------------
    rho, u, v, p = prim_np(U)
    c = np.sqrt(GAMMA * p / rho)
    dpx = np.abs(np.diff(p, axis=0)) / np.minimum(p[1:], p[:-1])
    dpy = np.abs(np.diff(p, axis=1)) / np.minimum(p[:, 1:], p[:, :-1])
    res["flow"] = dict(mach_min=float((np.hypot(u, v) / c).min()),
                       mach_max=float((np.hypot(u, v) / c).max()),
                       rho=(float(rho.min()), float(rho.max())),
                       p=(float(p.min()), float(p.max())),
                       n_strong_jump=int((dpx > 0.2).sum() + (dpy > 0.2).sum()),
                       v_wall_max=float(max(np.abs(v[:, 0]).max(), np.abs(v[:, -1]).max())),
                       mass_flux_in=float(np.mean(rho[0, :] * u[0, :])),
                       mass_flux_out=float(np.mean(rho[-1, :] * u[-1, :])),
                       mom_flux_in=float(np.mean(rho[0, :] * u[0, :] ** 2 + p[0, :])),
                       mom_flux_out=float(np.mean(rho[-1, :] * u[-1, :] ** 2 + p[-1, :])))

    # discrete flux balance (exact statement of conservation on the scheme)
    Ub, sxb, syb = F.slopes_np(Uj, lim, bc)
    ULx = Ub + 0.5 * sxb
    URx = jnp.roll(Ub, -1, axis=0) - 0.5 * jnp.roll(sxb, -1, axis=0)
    Fxb = 0.5 * (F.flux(ULx, 0) + F.flux(URx, 0)) - 0.5 * lam * (URx - ULx)
    Fin = np.asarray(Fxb[0, 1:-1, :]).sum(axis=0)
    Fout = np.asarray(Fxb[nx, 1:-1, :]).sum(axis=0)
    res["flux_balance"] = dict(
        inlet=[float(v) for v in Fin], outlet=[float(v) for v in Fout],
        rel=[float(abs(Fin[i] - Fout[i]) / max(abs(Fin[i]), 1e-30)) for i in range(4)])

    # ---- cond(A) and sigma_min on the steady state -----------------------
    A = F.blocks_to_csr_np(F.jac_blocks_np(Uj, dx, dy, lam, lim, bc), nx, ny)
    res["A"] = sigma_extremes(A.tocsr(), both_lu=two_lu)
    if verbose:
        print("  A:", {k: v for k, v in res["A"].items()}, flush=True)
    del A

    # ---- census ----------------------------------------------------------
    rf = F.r_fields_np(U, bcrf)
    res["census"] = census(rf, lim, tau_list, nx, ny)
    res["census_interior"] = census(
        F.r_fields_np(U, bcrf), lim, tau_list, nx, ny)  # placeholder replaced below
    rows_i = []
    for tau in tau_list:
        ev = event_list(rf, lim, tau, True, nx, ny)
        n_int = (nx - 2) * (ny - 2)
        cnt = {"r0": 0, "r1": 0, "rinf": 0}
        for e in ev:
            cnt[e["type"]] += 1
        rows_i.append(dict(tau=tau, n_event=len(ev), by_type=cnt,
                           per_cell=len(ev) / n_int))
    res["census_interior"] = rows_i
    act = {}
    for d in ("x", "y"):
        a, b = rf[d]["a"], rf[d]["b"]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = a / b
        ok = np.isfinite(r)
        act[d] = float(np.mean(((r > 1e-9) & ((r < 1 - 1e-9) if lim == "minmod"
                                              else (r > 1e-9))) & ok))
    res["limiter_active"] = act

    # ---- grid type discrimination + zero control -------------------------
    gt = {}
    for tag, (nx2, ny2, stc) in {
            "uniform_64": (64, 64, None),
            "uniform_64x128": (64, 128, None),
            "uniform_128x64": (128, 64, None),
            "stretched_y": (64, 64, ("y", 1.0)),
            "stretched_x": (64, 64, ("x", 1.0))}.items():
        Ur = remap(U, nx, ny, nx2, ny2, stc)
        _, cc, ci = census_of(Ur, nx2, ny2, lim, tau_list)
        gt[tag] = [(r["tau"], r["n_event"], r["per_cell"], r["by_type"],
                    ci[k]["n_event"], ci[k]["by_type"], ci[k]["per_cell"])
                   for k, r in enumerate(cc)]
    res["gridtype"] = gt
    res["zero_control"] = zero_controls(nx, ny, lim, tau_list, st["Uin"])

    # ---- events for the identity -----------------------------------------
    pool = event_list(rf, lim, 1e-2, True, nx, ny)
    res["n_event_pool"] = len(pool)
    res["pool_by_type"] = {t: sum(e["type"] == t for e in pool)
                           for t in ("r0", "r1", "rinf")}
    if not pool:
        res["identity"] = None
        return res

    BCREF["left"] = st["Uin"]
    ev_sel = select_events(pool, mmax)
    Us, pert, dmax = snap_events(U, ev_sel, nx, ny, niter=20)
    rf2 = F.r_fields_np(Us, bcrf)

    def _dist(e):
        if e["type"] == "rinf":
            return abs(rf2[e["dir"]]["b"][e["i"], e["j"], e["comp"]])
        return abs(rf2[e["dir"]]["r"][e["i"], e["j"], e["comp"]]
                   - {"r0": 0.0, "r1": 1.0}[e["type"]])
    good = [e for e in ev_sel if _dist(e) <= 1e-10]
    if len(good) < len(ev_sel):
        ev_sel = good
        Us, pert, dmax = snap_events(Us, ev_sel, nx, ny, niter=20)
        rf2 = F.r_fields_np(Us, bcrf)
    for e in ev_sel:
        d, i, j, cc_ = e["dir"], e["i"], e["j"], e["comp"]
        e["a"] = float(rf2[d]["a"][i, j, cc_])
        e["b"] = float(rf2[d]["b"][i, j, cc_])
        e["r"] = float(rf2[d]["r"][i, j, cc_])
        e["dist"] = _dist(e)
    res["snap"] = dict(pert_rel=pert, max_dist_after=dmax, n=len(ev_sel),
                       n_dropped=len(select_events(pool, mmax)) - len(ev_sel),
                       pos_ok=pos_ok(Us),
                       dist_before=[float(e["dist"]) for e in ev_sel][:12])
    if verbose:
        print("  snap:", res["snap"], flush=True)
    U = jnp.asarray(Us)
    m = len(ev_sel)

    _, sxp, syp = F.slopes_np(U, lim, bc)
    Phi = np.zeros((4 * nx * ny, m))
    for k, e in enumerate(ev_sel):
        one = jnp.zeros_like(sxp).at[e["i"] + 1, e["j"] + 1, e["comp"]].set(1.0)
        if e["dir"] == "x":
            g = lambda t: F.residual_np(U, dx, dy, lam, lim, bc,
                                        sx=sxp + t * one, sy=syp)
        else:
            g = lambda t: F.residual_np(U, dx, dy, lam, lim, bc,
                                        sx=sxp, sy=syp + t * one)
        Phi[:, k] = np.asarray(jax.jvp(g, (0.0,), (1.0,))[1]).reshape(-1)

    dlt = np.array([F.KINK_DELTA[(lim, e["type"])] for e in ev_sel])
    Wd = np.zeros((m, 4 * nx * ny))     # delta_e * w_e with w_e = b_e grad r_e
    Wg = np.zeros((m, 4 * nx * ny))     # general jump of (c_a a + c_b b)
    for k, e in enumerate(ev_sel):
        i, j, cc_, d = e["i"], e["j"], e["comp"], e["dir"]
        r = e["r"]
        cp, cm = F.KINK_COEF[(lim, e["type"])]
        dca, dcb = cp[0] - cm[0], cp[1] - cm[1]
        if np.isfinite(r):
            sl_d = (((i, j), 1.0 + r), ((i - 1, j) if d == "x" else (i, j - 1), -1.0),
                    ((i + 1, j) if d == "x" else (i, j + 1), -r))
        else:
            sl_d = (((i, j), 1.0), ((i - 1, j) if d == "x" else (i, j - 1), -1.0),
                    ((i + 1, j) if d == "x" else (i, j + 1), 0.0))
        sl_g = (((i, j), dca - dcb), ((i - 1, j) if d == "x" else (i, j - 1), -dca),
                ((i + 1, j) if d == "x" else (i, j + 1), dcb))
        for (ci, cj), val in sl_d:
            Wd[k, 4 * (ci * ny + cj) + cc_] += dlt[k] * val
        for (ci, cj), val in sl_g:
            Wg[k, 4 * (ci * ny + cj) + cc_] += val

    def jac_pair(evs):
        ovpx, ovpy = build_ov(evs, nx, ny, "+", lim)
        ovmx, ovmy = build_ov(evs, nx, ny, "-", lim)
        Ap = F.blocks_to_csr_np(F.jac_blocks_np(U, dx, dy, lam, lim, bc,
                                                ovpx, ovpy), nx, ny)
        Am = F.blocks_to_csr_np(F.jac_blocks_np(U, dx, dy, lam, lim, bc,
                                                ovmx, ovmy), nx, ny)
        Rp = np.asarray(F.residual_np(U, dx, dy, lam, lim, bc,
                                      ovx=ovpx, ovy=ovpy)).ravel()
        Rm = np.asarray(F.residual_np(U, dx, dy, lam, lim, bc,
                                      ovx=ovmx, ovy=ovmy)).ravel()
        R0v = np.asarray(F.residual_np(U, dx, dy, lam, lim, bc)).ravel()
        return (Ap - Am).tocsr(), float(np.linalg.norm(Rp - Rm)
                                        / max(np.linalg.norm(R0v), 1e-300))

    def rank_sum_s(W, dA, Phi_):
        Sr, Sc, Sv = [], [], []
        for k in range(Phi_.shape[1]):
            nz = np.nonzero(Phi_[:, k])[0]
            cnz = np.nonzero(W[k])[0]
            if nz.size == 0 or cnz.size == 0:
                continue
            Sr.append(np.repeat(nz, cnz.size))
            Sc.append(np.tile(cnz, nz.size))
            Sv.append((Phi_[nz, k][:, None] * W[k][cnz][None, :]).ravel())
        return sp.csr_matrix((np.concatenate(Sv), (np.concatenate(Sr),
                                                   np.concatenate(Sc))),
                             shape=dA.shape)

    # (a) main identity: genuine phi kinks only (delta != 0)
    keep = [k for k in range(m) if dlt[k] != 0.0]
    evD = [ev_sel[k] for k in keep]
    dAD, same_rel_D = jac_pair(evD)
    PhD, WdD, WgD = Phi[:, keep], Wd[keep], Wg[keep]
    nD = np.linalg.norm(dAD.data)
    relD_delta = float(np.linalg.norm((dAD - rank_sum_s(WdD, dAD, PhD)).data) / nD)
    relD_gen = float(np.linalg.norm((dAD - rank_sum_s(WgD, dAD, PhD)).data) / nD)
    rat = []          # second singular value of the single-event term, relative
    for k in range(PhD.shape[1]):
        nz = np.nonzero(PhD[:, k])[0]
        cnz = np.nonzero(WgD[k])[0]
        if nz.size == 0 or cnz.size == 0:
            continue
        M = PhD[nz, k][:, None] * WgD[k][cnz][None, :]
        sv1 = np.linalg.svd(M, compute_uv=False)
        rat.append(sv1[1] / sv1[0] if sv1.size > 1 and sv1[0] > 0 else 0.0)
    Qa, Ra = np.linalg.qr(PhD)
    Qb, Rb = np.linalg.qr(WgD.T)
    sv = np.sort(np.linalg.svd(Ra @ Rb.T, compute_uv=False))[::-1]
    res["identity"] = dict(
        m=len(keep), fro_rel_delta=relD_delta, fro_rel_general=relD_gen,
        scale=float(np.abs(dAD).max()),
        rank_sum=int((sv > 1e-10 * sv[0]).sum()), m_full=len(keep),
        sv_ratio=[float(sv[0] / max(s_, 1e-300)) for s_ in sv[:8]],
        sv_min_ratio=float(sv[-1] / sv[0]),
        single_rank_dev=float(np.max(rat)),
        same_state_rel=same_rel_D,
        types=[e["type"] for e in evD],
        dist=[float(e["dist"]) for e in evD])

    # (b) rinf family (delta = 0) on its own, plus the mixed-set check
    kinf = [k for k in range(m) if dlt[k] == 0.0]
    res["identity_rinf"] = None
    if kinf:
        dAS, same_rel_S = jac_pair(ev_sel)
        nS = np.linalg.norm(dAS.data)
        res["identity_rinf"] = dict(
            m=len(kinf),
            fro_rel_general=float(np.linalg.norm(
                (dAS - rank_sum_s(Wg, dAS, Phi)).data) / nS),
            fro_rel_delta=float(np.linalg.norm(
                (dAS - rank_sum_s(Wd, dAS, Phi)).data) / nS),
            delta_form_deficit=float(np.linalg.norm(
                rank_sum_s(Wg - Wd, dAS, Phi).data) / nS),
            same_state_rel=same_rel_S,
            frac_rinf=len(kinf) / m)
        del dAS

    # ---- d and eta on the non-singular steady operator --------------------
    As = F.blocks_to_csr_np(F.jac_blocks_np(U, dx, dy, lam, lim, bc), nx, ny).tocsc()
    lu = spla.splu(As)
    X = lu.solve(PhD)
    solve_res = float(np.linalg.norm(As @ X - PhD) / max(np.linalg.norm(PhD), 1e-300))
    dd = np.array([(WgD[k] @ X[:, k]) / dlt[keep[k]] for k in range(len(keep))])
    Gm = WdD @ X
    eta = float(np.linalg.norm(Gm, 2))
    eta_m = [dict(m=mm, eta=float(np.linalg.norm(Gm[:mm, :mm], 2)))
             for mm in (1, 2, 4, 8, 16, 32, 64, 96) if mm <= len(keep)]
    res["d"] = dict(n=len(dd), values=[float(v) for v in dd],
                    med=float(np.median(np.abs(dd))),
                    q10=float(np.percentile(np.abs(dd), 10)),
                    q90=float(np.percentile(np.abs(dd), 90)),
                    min=float(np.abs(dd).min()), max=float(np.abs(dd).max()),
                    n_abs_gt1=int((np.abs(dd) > 1).sum()))
    res["eta"] = dict(eta=eta, m=len(keep), eta_vs_m=eta_m,
                      solve_resid=solve_res,
                      diag=[float(Gm[i, i]) for i in range(min(len(keep), 8))])
    res["events"] = [dict(**{k: v for k, v in e.items() if k != "dist"},
                          delta=float(dlt[j]))
                     for j, e in enumerate(ev_sel)]
    del As, lu
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=64)
    ap.add_argument("--lim", default="minmod")
    ap.add_argument("--d0", type=float, default=0.45)
    ap.add_argument("--lts-max", type=int, default=20000)
    ap.add_argument("--newton-max", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--out", default=".")
    ap.add_argument("--one-lu", action="store_true")
    ap.add_argument("--from-state", action="store_true")
    args = ap.parse_args()
    nx = ny = args.nx
    lim = args.lim
    Uin = inlet_state(ny, d0=args.d0)
    tag = f"e1_{nx}_{lim}"
    os.makedirs(args.out, exist_ok=True)
    print(f"== E1 {tag} ==", flush=True)
    t0 = time.perf_counter()
    if args.from_state:
        U = np.load(os.path.join(args.out, f"{tag}_state.npz"))["U"]
        with open(os.path.join(args.out, f"{tag}_solve.json")) as fh:
            meta0 = json.load(fh)
        st = dict(nx=nx, ny=ny, lim=lim, U=U, Uin=Uin, lam=meta0["lam"],
                  t_wall=meta0["t_wall"], mem_peak_mb=meta0["mem_peak_mb"],
                  n_lts=meta0["n_lts"], newton_total=meta0["newton_total"],
                  t_jac=meta0["t_jac"], t_lu=meta0["t_lu"],
                  t_exp=meta0["t_exp"], r_rel=meta0["r_rel"],
                  r_after_lts=meta0.get("r_after_lts"),
                  newton_steps=meta0.get("newton_steps", []),
                  lts_hist=meta0.get("lts_hist", []))
    else:
        st = solve_steady(nx, ny, lim, Uin, lts_max=args.lts_max,
                          newton_max=args.newton_max, tol=args.tol)
        st["Uin"] = Uin
    if not args.from_state:
        np.savez_compressed(os.path.join(args.out, f"{tag}_state.npz"), U=st["U"])
        meta = {k: v for k, v in st.items() if k not in ("U", "bc", "Uin")}
        with open(os.path.join(args.out, f"{tag}_solve.json"), "w") as fh:
            json.dump(meta, fh, indent=1, default=float)
    else:
        meta = json.load(open(os.path.join(args.out, f"{tag}_solve.json")))
    print(f"solve: wall={st['t_wall']:.1f}s lts={st['n_lts']} "
          f"newton={st['newton_total']} |R|/|R0|={st['r_rel']:.2e} "
          f"peak={st['mem_peak_mb']:.0f}MB", flush=True)
    if args.stage == "solve":
        return
    tau_list = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    two = (not args.one_lu) and nx <= 128
    res = analyse(st, tau_list, mmax=96, two_lu=two)
    res["solve"] = meta
    res["t_total"] = time.perf_counter() - t0
    with open(os.path.join(args.out, f"{tag}_analysis.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("events", "gridtype", "census")},
                     indent=1, default=float)[:4000], flush=True)


if __name__ == "__main__":
    main()
