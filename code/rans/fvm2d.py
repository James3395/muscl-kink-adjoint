"""2D differentiable FVM pilot (structured Cartesian, Euler, MUSCL + limiter, JAX).

Conventions follow d1p/code/d1p_fv.py (1D) so that the 2D pilot can be compared
with numerics_v1.md:
  * cell-centred finite volume, periodic both directions, uniform grid
  * R_i = -(Fx_{i+1/2}-Fx_{i-1/2})/dx - (Fy_{j+1/2}-Fy_{j-1/2})/dy
  * U_L(i+1/2) = U_i + 0.5*s_i ,  U_R(i+1/2) = U_{i+1} - 0.5*s_{i+1}
  * s_i = phi(r_i) * (U_{i+1}-U_i),  r_i = (U_i-U_{i-1})/(U_{i+1}-U_i)
        minmod  s = max(0,min(a,b))
        vanleer s = 2ab/(a+b) if ab>0 else 0
  * numerical flux: Rusanov (local Lax-Friedrichs) with a *global constant*
    lam = 1.5*max(|u|+c) from the initial data.  Using a global constant is a
    deliberate choice: it removes the max() kinks of a local LF speed so that
    every non-smooth point of R comes from the limiter, which is the object of
    study.  (Cost: extra diffusion; shocks are smeared over ~4 cells.)
"""
import functools

import numpy as np
import scipy.sparse as sp

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

GAMMA = 1.4


# ---------------------------------------------------------------------------
# thermodynamics and physical fluxes
# ---------------------------------------------------------------------------
def prim(U):
    rho = U[..., 0]
    u = U[..., 1] / rho
    v = U[..., 2] / rho
    p = (GAMMA - 1.0) * (U[..., 3] - 0.5 * rho * (u * u + v * v))
    return rho, u, v, p


def flux(U, axis):
    rho, u, v, p = prim(U)
    E = U[..., 3]
    if axis == 0:
        return jnp.stack([rho * u, rho * u * u + p, rho * u * v, u * (E + p)], axis=-1)
    return jnp.stack([rho * v, rho * u * v, rho * v * v + p, v * (E + p)], axis=-1)


def soundspeed(U):
    rho, u, v, p = prim(U)
    return jnp.sqrt(GAMMA * p / rho)


# ---------------------------------------------------------------------------
# limiter slopes.  `ov` = (mask, ca, cb) overrides the derivative on a chosen
# event set:  s -> ca*a + cb*b  at masked entries.  On an exact kink the two
# linear one-sided extensions coincide with s, so the *value* of R is unchanged
# and only the derivative picks a branch.
# ---------------------------------------------------------------------------
def _slope_value(a, b, lim):
    if lim == "minmod":
        return jnp.maximum(0.0, jnp.minimum(a, b))
    if lim == "vanleer":
        den = a + b
        safe = jnp.where(den == 0.0, 1.0, den)
        return jnp.where(a * b > 0.0, 2.0 * a * b / safe, 0.0)
    if lim == "none":
        return jnp.zeros_like(a)
    raise ValueError(lim)


def slope(a, b, lim, ov=None):
    s = _slope_value(a, b, lim)
    if ov is None:
        return s
    m, ca, cb = ov
    return jnp.where(m, ca * a + cb * b, s)


# one-sided linear coefficients at the three kink types (positives side only;
# for a,b <= 0 the limiter is identically 0 and there is no kink)
#   type 'r0'   : a = 0, b > 0     minmod (1,0)/(0,0)      vanleer (2,0)/(0,0)
#   type 'rinf' : b = 0, a > 0     minmod (0,1)/(0,0)      vanleer (0,2)/(0,0)
#   type 'r1'   : a = b > 0        minmod (1,0)/(0,1)      vanleer  none (C1)
KINK_COEF = {
    ("minmod", "r0"): ((1.0, 0.0), (0.0, 0.0)),
    ("minmod", "rinf"): ((0.0, 1.0), (0.0, 0.0)),
    ("minmod", "r1"): ((0.0, 1.0), (1.0, 0.0)),
    ("vanleer", "r0"): ((2.0, 0.0), (0.0, 0.0)),
    ("vanleer", "rinf"): ((0.0, 2.0), (0.0, 0.0)),
}
# jump of phi' across the kink (right minus left, matching numerics_v1 right-minus-left)
# note: at r=inf the phi-jump vanishes (delta=0): that kink lives in the b=0 factor
KINK_DELTA = {
    ("minmod", "r0"): +1.0,
    ("minmod", "rinf"): 0.0,
    ("minmod", "r1"): -1.0,
    ("vanleer", "r0"): +2.0,
    ("vanleer", "rinf"): 0.0,
}
KINK_KAPPA = {"r0": 0.0, "r1": 1.0, "rinf": np.inf}


# ---------------------------------------------------------------------------
# residual
# ---------------------------------------------------------------------------
def residual(U, dx, dy, lam, lim, ovx=None, ovy=None, sx_ext=None, sy_ext=None):
    ax = U - jnp.roll(U, 1, axis=0)
    bx = jnp.roll(U, -1, axis=0) - U
    sx = slope(ax, bx, lim, ovx) if sx_ext is None else sx_ext
    ULx = U + 0.5 * sx
    URx = jnp.roll(U, -1, axis=0) - 0.5 * jnp.roll(sx, -1, axis=0)
    Fx = 0.5 * (flux(ULx, 0) + flux(URx, 0)) - 0.5 * lam * (URx - ULx)

    ay = U - jnp.roll(U, 1, axis=1)
    by = jnp.roll(U, -1, axis=1) - U
    sy = slope(ay, by, lim, ovy) if sy_ext is None else sy_ext
    ULy = U + 0.5 * sy
    URy = jnp.roll(U, -1, axis=1) - 0.5 * jnp.roll(sy, -1, axis=1)
    Fy = 0.5 * (flux(ULy, 1) + flux(URy, 1)) - 0.5 * lam * (URy - ULy)

    return -(Fx - jnp.roll(Fx, 1, axis=0)) / dx - (Fy - jnp.roll(Fy, 1, axis=1)) / dy


# ---------------------------------------------------------------------------
# exact Jacobian by graph colouring (5x5 spread, stencil is a 9-point cross)
# ---------------------------------------------------------------------------
def _color_masks(nx, ny, radius=2, cmax=12):
    """Choose a colour period c with no aliasing under periodic wrap, i.e. no two
    cells of the same colour can both lie in one stencil (offsets -r..r with
    wrap-around).  c must not divide (o1-o2), (o1-o2+nx) or (o1-o2-ny)."""
    offs = range(-radius, radius + 1)
    c = None
    for cand in range(2 * radius + 1, cmax + 1):
        bad = False
        for o1 in offs:
            for o2 in offs:
                if o1 == o2:
                    continue
                d = o1 - o2
                for n in (nx, ny):
                    if d % cand == 0 or (d + n) % cand == 0 or (d - n) % cand == 0:
                        bad = True
        if not bad:
            c = cand
            break
    if c is None:
        raise RuntimeError("no safe colour period")
    ii = np.arange(nx)[:, None] % c
    jj = np.arange(ny)[None, :] % c
    masks = np.zeros((c * c, nx, ny), dtype=bool)
    for ci in range(c):
        for cj in range(c):
            masks[ci * c + cj] = (ii == ci) & (jj == cj)
    return masks, c


_SEED_CACHE = {}
_JVP_CACHE = {}


def seeds_for(nx, ny):
    key = (nx, ny)
    if key not in _SEED_CACHE:
        masks, c = _color_masks(nx, ny, 2)
        ncol = masks.shape[0]
        S = np.zeros((ncol * 4, nx, ny, 4))
        for k in range(ncol):
            for comp in range(4):
                S[k * 4 + comp, ..., comp] = masks[k]
        K = np.zeros((nx, ny), dtype=np.int64)
        for k in range(ncol):
            K[masks[k]] = k
        _SEED_CACHE[key] = (jnp.asarray(S), K, ncol, c)
    return _SEED_CACHE[key]


def _jvp_all(U, seeds, dx, dy, lam, ovx, ovy, lim):
    f = functools.partial(residual, dx=dx, dy=dy, lam=lam, lim=lim, ovx=ovx, ovy=ovy)
    return jax.vmap(lambda v: jax.jvp(f, (U,), (v,))[1])(seeds)


def _jvp_cached(lim, nx, ny):
    key = (lim, nx, ny)
    if key not in _JVP_CACHE:
        _JVP_CACHE[key] = jax.jit(functools.partial(_jvp_all, lim=lim))
    return _JVP_CACHE[key]


ZERO_OV = None


def jac_blocks(U, dx, dy, lam, lim, ovx=None, ovy=None, drop=1e-13):
    """Return block dict {(dxo,dyo,comp): (nx,ny,4)} with
    block[dxo,dyo,c][i,j,a] = dR_a(i,j)/dU_c(i+dxo, j+dyo).  Exact AD."""
    nx, ny, _ = U.shape
    seeds, K, ncol, c = seeds_for(nx, ny)
    if ovx is None:
        ovx = (jnp.zeros((nx, ny, 4), bool), jnp.zeros((nx, ny, 4)), jnp.zeros((nx, ny, 4)))
    if ovy is None:
        ovy = (jnp.zeros((nx, ny, 4), bool), jnp.zeros((nx, ny, 4)), jnp.zeros((nx, ny, 4)))
    out = _jvp_cached(lim, nx, ny)(U, seeds, dx, dy, lam, ovx, ovy)
    out = np.asarray(out).reshape(ncol, 4, nx, ny, 4)
    ib = np.arange(nx)[:, None]
    jb = np.arange(ny)[None, :]
    blocks = {}
    for comp in range(4):
        # (nx,ny,ncol,4):  value of JVP seeded at class k, evaluated at (i,j)
        out2 = np.ascontiguousarray(np.transpose(out[:, comp], (1, 2, 0, 3)))
        for dxo in range(-2, 3):
            ii = np.broadcast_to((ib + dxo) % nx, (nx, ny))
            for dyo in range(-2, 3):
                jj = np.broadcast_to((jb + dyo) % ny, (nx, ny))
                blocks[(dxo, dyo, comp)] = out2[ii, jj, K, :]
    return blocks


def blocks_to_csr(blocks, nx, ny, drop=0.0):
    """Assemble scipy CSR from the coloured blocks."""
    scale = max(np.abs(b).max() for b in blocks.values())
    thr = drop * scale
    rows, cols, vals = [], [], []
    lin = (np.arange(nx)[:, None] * ny + np.arange(ny)[None, :])
    for (dxo, dyo, comp), blk in blocks.items():
        ii = (np.arange(nx)[:, None] + dxo) % nx
        jj = (np.arange(ny)[None, :] + dyo) % ny
        row_lin = ii * ny + jj            # row cell = (i+dxo, j+dyo)
        col = 4 * lin + comp              # column cell = (i, j)
        for a in range(4):
            v = blk[..., a]
            if thr > 0.0:
                keep = np.abs(v) > thr
            else:
                keep = v != 0.0
            if not keep.any():
                continue
            rows.append((4 * row_lin + a)[keep])
            cols.append(col[keep])
            vals.append(v[keep])
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    return sp.csr_matrix((vals, (rows, cols)), shape=(4 * nx * ny, 4 * nx * ny))


# ---------------------------------------------------------------------------
# limiter census: r, kink types, limiter activity
# ---------------------------------------------------------------------------
def r_fields(U):
    """r for both directions, componentwise.  Returns dict of numpy arrays."""
    U = np.asarray(U)
    out = {}
    for ax, name in ((0, "x"), (1, "y")):
        a = U - np.roll(U, 1, axis=ax)
        b = np.roll(U, -1, axis=ax) - U
        with np.errstate(divide="ignore", invalid="ignore"):
            r = a / b
        r = np.where(np.isfinite(r), r, np.nan)
        out[name] = dict(a=a, b=b, r=r)
    return out


def classify(rf, lim, tau):
    """Boolean event masks for kink types at tolerance tau (relative measure)."""
    r, a, b = rf["r"], rf["a"], rf["b"]
    r0 = np.abs(r) <= tau
    rinf = (np.abs(r) > 1.0 / tau) & (a > 0.0) & (b != 0.0)  # |b/a| < tau, a>0
    rinf = rinf | ((np.abs(b) <= tau * np.abs(a)) & (a > 0.0))
    if lim == "minmod":
        r1 = (np.abs(r - 1.0) <= tau) & (a * b > 0.0)
    else:
        r1 = np.zeros_like(r0)
    return {"r0": r0 & ~np.isnan(r), "r1": r1 & ~np.isnan(r), "rinf": rinf & ~np.isnan(r)}


def limiter_active(rf, lim, eps=1e-9):
    """Cells where the limiter is genuinely active (0 < s < b, i.e. 0<phi<1)."""
    a, b = rf["a"], rf["b"]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    ok = np.isfinite(r)
    if lim == "minmod":
        act = (r > 1e-9) & (r < 1.0 - 1e-9)
    else:
        act = (r > 1e-9)  # van Leer: phi = 2r/(1+r) in (0,2)
    return act & ok


def grad_r(rf, name):
    """Analytic grad_U r for a kink event, returned as a sparse (3 slots) spec.
    Returns coefficient triple (cell offsets, coefficients) for the direction."""
    a, b = rf["a"], rf["b"]
    with np.errstate(divide="ignore", invalid="ignore"):
        c_center = 1.0 / b + a / (b * b)
        c_prev = -1.0 / b
        c_next = -a / (b * b)
    if name == "x":
        offs = ((0, 0), (-1, 0), (1, 0))
    else:
        offs = ((0, 0), (0, -1), (0, 1))
    return offs, (c_center, c_prev, c_next)


# ===========================================================================
# E1: non-periodic channel.  One ghost layer; inflow Dirichlet (fixed primitive
# state), outflow zero gradient, top/bottom inviscid slip walls by mirroring the
# wall-normal momentum.  Same MUSCL/Rusanov core, so R is still one definition.
#
# Why this makes A = dR/dU non-singular: with a Dirichlet inflow the ghost state
# carries no derivative w.r.t. the unknowns, so the conservation null mode of the
# periodic operator (R invariant to a uniform shift of the whole field) is
# removed; the steady problem then has as many conditions as unknowns.
#
# Wall treatment: the y-slope is forced to zero on the two rows adjacent to each
# wall (and on the ghost rows).  With mirror ghosts this makes the reconstructed
# left/right states at the wall face exact mirrors, hence the mass flux through
# the wall is identically zero (no leakage); the price is first-order
# reconstruction in the wall-normal direction on those two rows only.
# ===========================================================================
_MIRROR = jnp.array([1.0, 1.0, -1.0, 1.0])      # flip wall-normal momentum


def pad_state(U, bc):
    """(nx,ny,4) -> (nx+2,ny+2,4) with one ghost layer per boundary."""
    ny = U.shape[1]
    left = jnp.broadcast_to(jnp.asarray(bc["left"])[None, :, :], (1, ny, 4))
    r = bc["right"]
    right = U[-1:, :, :] if r is None \
        else jnp.broadcast_to(jnp.asarray(r)[None, :, :], (1, ny, 4))
    mid = jnp.concatenate([left, U, right], axis=0)          # (nx+2, ny, 4)
    bot = mid[:, 0, :] * _MIRROR
    top = mid[:, -1, :] * _MIRROR
    return jnp.concatenate([bot[:, None, :], mid, top[:, None, :]], axis=1)


_WMASK = {}


def wall_mask(nx, ny):
    """y-slope mask: the two rows next to each wall plus both ghost rows."""
    key = (nx, ny)
    if key not in _WMASK:
        m = np.zeros((nx + 2, ny + 2, 4), dtype=bool)
        m[:, [0, 1, ny, ny + 1], :] = True
        _WMASK[key] = m
    return jnp.asarray(_WMASK[key])


_XMASK = {}


def ghost_x_mask(nx, ny):
    """x-slope mask on the two ghost columns: otherwise the roll-based stencil
    wraps around and the inlet face would see the outlet ghost."""
    key = (nx, ny)
    if key not in _XMASK:
        m = np.zeros((nx + 2, ny + 2, 4), dtype=bool)
        m[[0, nx + 1], :, :] = True
        _XMASK[key] = m
    return jnp.asarray(_XMASK[key])


def slopes_np(U, lim, bc, ovx=None, ovy=None):
    """Padded state plus the two slope fields (padded shape), with the ghost /
    wall rows zeroed so that no stencil wraps across the boundary."""
    Up = pad_state(U, bc)
    nx, ny = U.shape[0], U.shape[1]
    ax = Up - jnp.roll(Up, 1, axis=0)
    bx = jnp.roll(Up, -1, axis=0) - Up
    sx = slope(ax, bx, lim, ovx)
    sx = jnp.where(ghost_x_mask(nx, ny), 0.0, sx)
    ay = Up - jnp.roll(Up, 1, axis=1)
    by = jnp.roll(Up, -1, axis=1) - Up
    sy = slope(ay, by, lim, ovy)
    sy = jnp.where(wall_mask(nx, ny), 0.0, sy)
    return Up, sx, sy


def residual_np(U, dx, dy, lam, lim, bc, ovx=None, ovy=None, sx=None, sy=None):
    if sx is None or sy is None:
        Up, sxc, syc = slopes_np(U, lim, bc, ovx, ovy)
        sx = sxc if sx is None else sx
        sy = syc if sy is None else sy
    else:
        Up = pad_state(U, bc)
    ULx = Up + 0.5 * sx
    URx = jnp.roll(Up, -1, axis=0) - 0.5 * jnp.roll(sx, -1, axis=0)
    Fx = 0.5 * (flux(ULx, 0) + flux(URx, 0)) - 0.5 * lam * (URx - ULx)
    ULy = Up + 0.5 * sy
    URy = jnp.roll(Up, -1, axis=1) - 0.5 * jnp.roll(sy, -1, axis=1)
    Fy = 0.5 * (flux(ULy, 1) + flux(URy, 1)) - 0.5 * lam * (URy - ULy)
    R = -(Fx - jnp.roll(Fx, 1, axis=0)) / dx - (Fy - jnp.roll(Fy, 1, axis=1)) / dy
    return R[1:-1, 1:-1]


# ---- non-periodic exact Jacobian (colour period 5, 25 classes, 100 JVPs) ----
_SEED_NP = {}
_JVP_NP = {}


def seeds_for_np(nx, ny, c=5):
    key = (nx, ny, c)
    if key not in _SEED_NP:
        ii = np.arange(nx)[:, None] % c
        jj = np.arange(ny)[None, :] % c
        masks = np.zeros((c * c, nx, ny), dtype=bool)
        for ci in range(c):
            for cj in range(c):
                masks[ci * c + cj] = (ii == ci) & (jj == cj)
        ncol = c * c
        S = np.zeros((ncol * 4, nx, ny, 4))
        for k in range(ncol):
            for comp in range(4):
                S[k * 4 + comp, ..., comp] = masks[k]
        K = np.zeros((nx, ny), dtype=np.int64)
        for k in range(ncol):
            K[masks[k]] = k
        _SEED_NP[key] = (jnp.asarray(S), K, ncol)
    return _SEED_NP[key]


def _jvp_np(U, seeds, dx, dy, lam, bc, ovx, ovy, lim):
    f = functools.partial(residual_np, dx=dx, dy=dy, lam=lam, lim=lim,
                          bc=bc, ovx=ovx, ovy=ovy)
    return jax.vmap(lambda v: jax.jvp(f, (U,), (v,))[1])(seeds)


def _jvp_np_cached(lim, nx, ny):
    key = (lim, nx, ny)
    if key not in _JVP_NP:
        _JVP_NP[key] = jax.jit(functools.partial(_jvp_np, lim=lim))
    return _JVP_NP[key]


def _zero_ov(nx, ny):
    z = jnp.zeros((nx + 2, ny + 2, 4))
    return (jnp.zeros((nx + 2, ny + 2, 4), bool), z, jnp.zeros_like(z))


def jac_blocks_np(U, dx, dy, lam, lim, bc, ovx=None, ovy=None):
    """Blocks (dxo,dyo,comp) -> (nx,ny,4); block[i,j,a] = dR_a(i,j)/dU_c(i+dxo,j+dyo),
    entries whose row falls outside the domain are left at 0 (and are skipped by
    blocks_to_csr_np)."""
    nx, ny, _ = U.shape
    seeds, K, ncol = seeds_for_np(nx, ny)
    if ovx is None:
        ovx = _zero_ov(nx, ny)
    if ovy is None:
        ovy = _zero_ov(nx, ny)
    out = _jvp_np_cached(lim, nx, ny)(U, seeds, dx, dy, lam, bc, ovx, ovy)
    out = np.asarray(out).reshape(ncol, 4, nx, ny, 4)
    blocks = {}
    for comp in range(4):
        A = np.ascontiguousarray(np.transpose(out[:, comp], (1, 2, 0, 3)))
        for dxo in range(-2, 3):
            si = slice(max(0, -dxo), nx - max(0, dxo))
            ri = slice(max(0, dxo), nx + min(0, dxo))
            for dyo in range(-2, 3):
                sj = slice(max(0, -dyo), ny - max(0, dyo))
                rj = slice(max(0, dyo), ny + min(0, dyo))
                sub = np.take_along_axis(A[ri, rj], K[si, sj][..., None, None],
                                         axis=2)[..., 0, :]
                b = np.zeros((nx, ny, 4))
                b[si, sj, :] = sub
                blocks[(dxo, dyo, comp)] = b
    return blocks


def blocks_to_csr_np(blocks, nx, ny, drop=0.0):
    scale = max(np.abs(b).max() for b in blocks.values())
    thr = drop * scale
    rows, cols, vals = [], [], []
    lin = (np.arange(nx)[:, None] * ny + np.arange(ny)[None, :])
    for (dxo, dyo, comp), blk in blocks.items():
        si = slice(max(0, -dxo), nx - max(0, dxo))
        ri = slice(max(0, dxo), nx + min(0, dxo))
        sj = slice(max(0, -dyo), ny - max(0, dyo))
        rj = slice(max(0, dyo), ny + min(0, dyo))
        sub = blk[si, sj, :]
        row_lin = lin[ri, rj]
        col_lin = lin[si, sj]
        for a in range(4):
            v = sub[..., a]
            keep = (np.abs(v) > thr) if thr > 0.0 else (v != 0.0)
            if not keep.any():
                continue
            rows.append((4 * row_lin + a)[keep])
            cols.append((4 * col_lin + comp)[keep])
            vals.append(v[keep])
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    return sp.csr_matrix((vals, (rows, cols)), shape=(4 * nx * ny, 4 * nx * ny))


def r_fields_np(U, bc):
    """Same a, b, r as the scheme, using the ghost states."""
    Up = np.asarray(pad_state(jnp.asarray(U), bc))
    out = {}
    for ax, name in ((0, "x"), (1, "y")):
        a = Up - np.roll(Up, 1, axis=ax)
        b = np.roll(Up, -1, axis=ax) - Up
        with np.errstate(divide="ignore", invalid="ignore"):
            r = a / b
        r = np.where(np.isfinite(r), r, np.nan)
        out[name] = dict(a=a[1:-1, 1:-1], b=b[1:-1, 1:-1], r=r[1:-1, 1:-1])
    return out
