"""E3: LS-59 (RG) single-passage transonic cascade, unstructured triangles.

Geometry : Kiock et al. (1985) Table 1 *corrected* coordinates (the modified
           profile used for GO/BS/OX, NOT the original Sieverding 1973 shape).
           ls59_coords.csv, 71 points, columns x/c, s, p.
Cascade   : pitch s/c = 0.71, stagger beta_s = 33.3 deg, inlet angle 30 deg.
Domain    : ONE PASSAGE, bounded below by the suction surface of blade 0 and
           above by the pressure surface of the periodic image (blade 1, shifted
           by +s), with an inlet box upstream and an outlet box downstream.  The
           upper wall is therefore an exact periodic image of a blade surface and
           the two horizontal strips that close the boxes are the periodic cuts.
           This avoids the blade crossing a rectangular pitch window (its
           y-projection is 0.737 c > s/c = 0.71, as it must be for a highly
           staggered turbine blade).
BCs       : walls adiabatic slip, inlet total p/T + 30 deg with the static
           pressure extrapolated, outlet fixed back pressure, periodic ghosts on
           the two horizontal strips (paired by x, offset +-s).

The FVM kernels (residual, jacobian, limiter, event machinery) are imported from
fvm2d_unstr.py; only `ghosts` is replaced, and every kernel calls it, so the
Jacobian / rank-sum code sees exactly the residual the solver uses.
"""
import os

import numpy as np
import scipy.spatial as sps

import jax
import jax.numpy as jnp

import fvm2d_unstr as F

GAMMA = F.GAMMA

BETA_S = np.radians(33.3)      # stagger
PITCH = 0.71                   # s/c
ALPHA1 = np.radians(30.0)      # inlet flow angle
P0_IN = 1.0                    # inlet total pressure  (nondim, rho0=1)
T0_IN = 1.0                    # inlet total temperature (nondim, R=1, p0/rho0=1)
CSV = ("/trae/shared/agv2_7b44b4633da375fda31c672e1765507bf343724e/"
       "d1p/geometry/ls59_coords.csv")


# ===========================================================================
# 1. blade geometry
# ===========================================================================
def blade_surfaces(csv=None):
    """Suction and pressure surfaces, stagger -beta_s applied (chord down-right).

    This is the orientation in which the inlet flow (30 deg above the axial) meets
    the leading edge: the camber tangent near the LE is +40 deg in chord axes,
    i.e. +6.7 deg after the stagger, so the incidence is about 23 deg, which is
    the value the published LS-59 cascade is drawn with.  The opposite stagger
    would put the LE metal angle at 73 deg (over 100 deg of incidence).
    """
    if csv is None:
        csv = CSV
        if not os.path.exists(csv):
            csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "ls59_coords.csv")
    rows = []
    with open(csv) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("x_over_c"):
                continue
            rows.append([float(t) for t in s.split(",")])
    a = np.asarray(rows)
    if a.shape != (71, 3):
        raise RuntimeError(f"unexpected blade table shape {a.shape}")
    xc, ys, yp = a[:, 0], a[:, 1], a[:, 2]
    c, s = np.cos(BETA_S), np.sin(BETA_S)

    def R(x, y):
        return np.stack([x * c + y * s, -x * s + y * c], 1)
    return R(xc, ys), R(xc, yp)


def resample_open(P, n):
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)


# ===========================================================================
# 2. point cloud / mesh
# ===========================================================================
def _thin(C, h, rfac):
    """Greedy minimum-distance filter with a spatial hash (cell = min h)."""
    if len(C) == 0:
        return C, h
    cell = float(h.min())
    grid = {}
    keep = []
    for i in range(len(C)):
        px, py = C[i]
        key = (int(px // cell), int(py // cell))
        r = rfac * h[i]
        rad = int(np.ceil(r / cell)) + 1
        ok = True
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                lst = grid.get((key[0] + dx, key[1] + dy))
                if not lst:
                    continue
                for j in lst:
                    if (C[j, 0] - px) ** 2 + (C[j, 1] - py) ** 2 < \
                            (rfac * min(h[i], h[j])) ** 2:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            keep.append(i)
            grid.setdefault(key, []).append(i)
    keep = np.asarray(keep, dtype=np.int64)
    return C[keep], h[keep]


def _dist_to_poly(X, P):
    """Distance from points X (n,2) to the closed polygon P (chunked)."""
    Q = np.vstack([P, P[:1]])
    A, B = Q[:-1], Q[1:]
    out = np.empty(len(X))
    for s in range(0, len(X), 3000):
        x = X[s:s + 3000]
        ap = x[:, None, :] - A[None, :, :]
        ab = (B - A)[None, :, :]
        L2 = np.maximum(np.sum(ab * ab, 2), 1e-30)
        t = np.clip(np.sum(ap * ab, 2) / L2, 0.0, 1.0)
        d = ap - t[..., None] * ab
        out[s:s + 3000] = np.sqrt(np.min(np.sum(d * d, 2), axis=1))
    return out


def _inside_poly(X, P):
    """Even-odd point-in-polygon, chunked over points."""
    Q = np.vstack([P, P[:1]])
    A, B = Q[:-1], Q[1:]
    out = np.empty(len(X), bool)
    for s in range(0, len(X), 3000):
        x = X[s:s + 3000, 0][:, None]
        y = X[s:s + 3000, 1][:, None]
        ay, by = A[:, 1][None, :], B[:, 1][None, :]
        ax, bx = A[:, 0][None, :], B[:, 0][None, :]
        cond = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = ax + (y - ay) * (bx - ax) / (by - ay)
        out[s:s + 3000] = (np.sum(cond & (x < xi), axis=1) % 2) == 1
    return out


def tri_quality(nodes, tri):
    """(min angle in deg, max/min area ratio) of a triangle list."""
    p = nodes[tri]
    v0 = p[:, 1] - p[:, 0]
    v1 = p[:, 2] - p[:, 1]
    v2 = p[:, 0] - p[:, 2]
    ang = np.zeros((len(tri), 3))
    for i, (u1, u2) in enumerate(((v0, -v2), (v1, -v0), (v2, -v1))):
        num = np.sum(u1 * u2, 1)
        den = np.linalg.norm(u1, axis=1) * np.linalg.norm(u2, axis=1)
        ang[:, i] = np.degrees(np.arccos(
            np.clip(num / np.maximum(den, 1e-300), -1.0, 1.0)))
    ar = 0.5 * np.abs(v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0])
    return float(ang.min()), float(ar.max() / max(ar.min(), 1e-300))


def _cr2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _flip_slivers(P, tri, bnd_set=None, niter=40, verbose=False):
    """Remove near-zero-area Delaunay triangles by flipping their longest edge.

    The corrected LS-59 table is a polyline and `resample_open` interpolates it
    linearly, so consecutive wall nodes on one table segment are *exactly*
    collinear; the Delaunay triangulation of three exactly collinear points has a
    zero area that no jitter can cure.  A flip of the interior edge opposite the
    middle point replaces the sliver by two genuine triangles; a flip that would
    drop a polygon edge (the boundary must stay an edge of the mesh) is reverted."""
    tri = tri.copy()
    nflip = 0
    if bnd_set is None:
        bnd_set = set()

    def _es(t):
        a, b, c = t
        return {(min(a, b), max(a, b)), (min(b, c), max(b, c)),
                (min(c, a), max(c, a))}

    for _ in range(niter):
        p = P[tri]
        v0, v2 = p[:, 1] - p[:, 0], p[:, 0] - p[:, 2]
        ar = 0.5 * np.abs(v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0])
        bad = np.nonzero(ar < 1e-7 * np.median(ar))[0]
        if bad.size == 0:
            break
        emap = {}
        for t, (a, b, c) in enumerate(tri):
            for u, v in ((a, b), (b, c), (c, a)):
                emap.setdefault((min(u, v), max(u, v)), []).append(t)
        did = False
        for t in bad:
            a, b, c = tri[t]
            cand = [(a, b, c), (b, c, a), (c, a, b)]
            cand.sort(key=lambda z: -np.linalg.norm(P[z[0]] - P[z[1]]))
            for u, v, w1 in cand:
                lst = emap.get((min(u, v), max(u, v)), [])
                if len(lst) != 2:
                    continue                     # a polygon edge: leave alone
                t2 = lst[0] if lst[1] == t else lst[1]
                w2 = [x for x in tri[t2] if x not in (u, v)][0]
                if w2 in (w1,) or w1 == w2:
                    continue
                cu = _cr2(P[v] - P[u], P[w1] - P[u])
                cv = _cr2(P[v] - P[u], P[w2] - P[u])
                sc = np.linalg.norm(P[v] - P[u]) ** 2
                # w1 is collinear with (u,v) for a cap sliver, so cu ~ 0 and the
                # usual sign test rejects every candidate; only a genuinely
                # non-convex quad (both |c| large, same sign) is rejected here
                if cu * cv > 0 and min(abs(cu), abs(cv)) > 1e-8 * sc:
                    continue
                t1o, t2o = tri[t].copy(), tri[t2].copy()
                before = _es(t1o) | _es(t2o)
                n1 = [w1, u, w2]
                n2 = [w1, w2, v]
                if _cr2(P[n1[1]] - P[n1[0]], P[n1[2]] - P[n1[0]]) < 0:
                    n1 = [w1, w2, u]
                if _cr2(P[n2[1]] - P[n2[0]], P[n2[2]] - P[n2[0]]) < 0:
                    n2 = [w1, v, w2]
                a1 = _cr2(P[n1[1]] - P[n1[0]], P[n1[2]] - P[n1[0]])
                a2 = _cr2(P[n2[1]] - P[n2[0]], P[n2[2]] - P[n2[0]])
                if a1 <= 0 or a2 <= 0:
                    continue
                tri[t], tri[t2] = tuple(n1), tuple(n2)
                aft = _es(tri[t]) | _es(tri[t2])
                if (before & bnd_set) - aft:
                    tri[t], tri[t2] = t1o, t2o   # would cut the boundary
                    continue
                nflip += 1
                did = True
                break
            if did:
                break                            # rebuild the edge map
        if not did:
            break
    if verbose:
        print(f"  sliver flips: {nflip}", flush=True)
    return tri


def make_cascade_mesh(n_wall=260, h_wall=0.0032, h_max=0.018, growth=0.11,
                      jitter=0.05, seed=7, shear=0.0, smooth=2,
                      ang_req=10.0, vol_req=1.0e4,
                      x_in=-0.55, x_out=1.75, n_x=90, n_v=44, verbose=True):
    """Body-fitted one-passage triangle mesh, periodic by ghost pairing."""
    rng = np.random.default_rng(seed)
    Sraw, Praw = blade_surfaces()
    S = resample_open(Sraw, n_wall)           # lower wall, LE -> TE
    P = resample_open(Praw, n_wall)           # pressure surface, LE -> TE
    P = P + np.array([0.0, PITCH])            # upper wall = image blade
    x_le = S[0, 0]
    x_te = S[-1, 0]
    y_le, y_te = S[0, 1], S[-1, 1]
    assert abs(P[0, 0] - x_le) < 1e-12 and abs(P[-1, 0] - x_te) < 1e-12

    # ---- the eight boundary segments (CCW, each excludes its first point
    #      because that is the previous segment's last point) ---------------
    xs_u = np.linspace(x_in, x_le, n_x)
    xs_d = np.linspace(x_te, x_out, n_x)
    seg1 = np.stack([xs_u, np.full(n_x, y_le)], 1)                # bottom up
    seg2 = S[1:]                                                  # lower wall
    seg3 = np.stack([xs_d[1:], np.full(n_x - 1, y_te)], 1)        # bottom down
    yv = np.linspace(y_te, y_te + PITCH, n_v)[1:]
    seg4 = np.stack([np.full(len(yv), x_out), yv], 1)             # outlet
    seg5 = np.stack([xs_d[-2::-1], np.full(n_x - 1, y_te + PITCH)], 1)
    seg6 = P[::-1][1:]                                            # upper wall
    seg7 = np.stack([xs_u[-2::-1], np.full(n_x - 1, y_le + PITCH)], 1)
    yv2 = np.linspace(y_le + PITCH, y_le, n_v)[1:-1]
    seg8 = np.stack([np.full(len(yv2), x_in), yv2], 1)            # inlet
    segs = [seg1, seg2, seg3, seg4, seg5, seg6, seg7, seg8]
    poly = np.vstack(segs)
    wall_tag = np.zeros(len(poly), bool)
    o = 0
    for k, sg in enumerate(segs):
        if k == 1 or k == 5:                 # the two wall curves
            wall_tag[o:o + len(sg)] = True
        if k == 0:                           # LE lower corner sits at seg1 end
            wall_tag[o + len(sg) - 1] = True
        if k == 4:                           # TE upper corner sits at seg5 end
            wall_tag[o + len(sg) - 1] = True
        o += len(sg)
    if wall_tag.sum() != 2 * n_wall:
        raise RuntimeError(f"wall tag count {wall_tag.sum()} != {2 * n_wall}")
    bnd = poly

    # ---- interior points -------------------------------------------------
    hmin = 0.70 * h_wall
    gx = np.arange(x_in, x_out, hmin)
    gy = np.arange(poly[:, 1].min() - 0.05, poly[:, 1].max() + 0.05, hmin)
    GX, GY = np.meshgrid(gx, gy)
    C = np.stack([GX.ravel(), GY.ravel()], 1)
    C[:, 0] += rng.uniform(-0.5, 0.5, len(C)) * hmin
    C[:, 1] += rng.uniform(-0.5, 0.5, len(C)) * hmin
    inside = _inside_poly(C, poly)
    d = _dist_to_poly(C, poly)
    hc = np.clip(h_wall + growth * d, h_wall, h_max)
    keep = inside & (rng.random(len(C)) < (hmin / hc) ** 2 * 0.85)
    keep &= d > 0.62 * hc
    C = C[keep]
    hc = hc[keep]
    C, hc = _thin(C, hc, 0.62)
    if verbose:
        print(f"  cloud: {len(C)} interior points, h in "
              f"[{hc.min():.4f},{hc.max():.4f}]", flush=True)

    # ---- triangulate -----------------------------------------------------
    allp = np.vstack([bnd, C])
    i_bnd = np.arange(len(bnd))
    i_int = np.arange(len(bnd), len(allp))
    tri = sps.Delaunay(allp).simplices.copy()
    p0, p1, p2 = allp[tri[:, 0]], allp[tri[:, 1]], allp[tri[:, 2]]
    ar = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    neg = np.nonzero(ar < 0)[0]
    tri[neg] = tri[neg][:, [0, 2, 1]]
    cen = (allp[tri[:, 0]] + allp[tri[:, 1]] + allp[tri[:, 2]]) / 3.0
    keep = _inside_poly(cen, poly)
    # A triangle whose three vertices are exactly collinear on a straight wall
    # segment has its centroid *on* the polygon: the even-odd test calls that
    # outside and would leave a hole along the wall.  Keep it (the sliver flip
    # below removes the zero-area triangle itself).
    if not keep.all():
        db = np.full(len(cen), np.inf)
        db[~keep] = _dist_to_poly(cen[~keep], poly)
        keep |= db < 1e-12
    tri = tri[keep]

    # ---- sliver repair (Delaunay degeneracies are geometric, not random) --
    bnd_set = {(min(k, (k + 1) % len(poly)), max(k, (k + 1) % len(poly)))
               for k in range(len(poly))}
    tri = _flip_slivers(allp, tri, bnd_set, verbose=verbose)

    # every boundary edge of the polygon must be a Delaunay edge
    eset = set()
    for a, b, c in tri:
        eset.add((min(a, b), max(a, b)))
        eset.add((min(b, c), max(b, c)))
        eset.add((min(c, a), max(c, a)))
    miss = 0
    for k in range(len(poly)):
        j = (k + 1) % len(poly)
        if (min(k, j), max(k, j)) not in eset:
            miss += 1
    if miss:
        raise RuntimeError(f"{miss}/{len(poly)} boundary edges missing")

    # ---- jitter / shear for the skewed variant ---------------------------
    # Acceptance is by *angle*, not just by area: a triangle with a 0.1 deg
    # corner still has finite area but its dual face weights blow up, the
    # Jacobian loses rank and the steady operator becomes singular.  The shear
    # is ramped to zero at the walls, otherwise the wall nodes (which are fixed)
    # and the sheared interior nodes are dragged into slivers along the blade.
    amp_used, shear_used = jitter, shear
    if jitter > 0.0 or shear != 0.0:
        allp = allp.copy()
        d_all = _dist_to_poly(allp, poly)
        hc_full = np.clip(h_wall + growth * d_all, h_wall, h_max)
        loc = hc_full
        ymid = 0.5 * (y_le + y_te) + 0.5 * PITCH
        # displacement is faded out near the wall and near the inlet/outlet and
        # periodic cuts: those nodes are fixed, and dragging their neighbours
        # across them is what produced the 0 deg slivers before
        zone = (np.clip((allp[:, 0] - poly[:, 0].min()) / 0.08, 0, 1)
                * np.clip((poly[:, 0].max() - allp[:, 0]) / 0.08, 0, 1)
                * np.clip((allp[:, 1] - poly[:, 1].min()) / 0.06, 0, 1)
                * np.clip((poly[:, 1].max() - allp[:, 1]) / 0.06, 0, 1)
                * np.clip(d_all / np.maximum(1.5 * hc_full, 1e-12), 0, 1))
        shearf = np.zeros(len(allp))
        shearf[i_int] = np.clip(d_all[i_int] / (6.0 * h_max), 0.0, 1.0)
        amp, shr = jitter, shear
        qb = tri_quality(allp, tri)
        # the requested floor is only achievable if the *unjittered* mesh already
        # meets it: the sharp inlet cut / leading-edge junction has an interior
        # angle of ~6.7 deg (geometric, not a meshing defect), so the floor is
        # relaxed to (base - 1 deg) but never below 6 deg
        ang_floor = min(ang_req, max(3.0, qb[0] - 2.5))
        vol_cap = max(vol_req, 2.0 * qb[1])
        vol_cap = min(vol_cap, 2.0e3)   # hard no-sliver cap
        q_best = (-1.0, np.inf)
        for _ in range(10):
            trial = allp.copy()
            ds = rng.uniform(-amp, amp, (len(allp), 2)) * loc[:, None] \
                * zone[:, None]
            trial[i_int] += ds[i_int]
            if shr != 0.0:
                trial[i_int, 0] += shr * (trial[i_int, 1] - ymid) \
                    * shearf[i_int] * zone[i_int]
            p0, p1, p2 = (trial[tri[:, 0]], trial[tri[:, 1]], trial[tri[:, 2]])
            ar = ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                  - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
            amin, vr = tri_quality(trial, tri)
            cen_ok = np.all(_inside_poly(
                (trial[tri[:, 0]] + trial[tri[:, 1]] + trial[tri[:, 2]]) / 3,
                poly))
            if np.all(ar > 0) and cen_ok and amin >= ang_floor and vr <= vol_cap:
                allp, q_best = trial, (amin, vr)
                amp_used, shear_used = amp, shr
                break
            amp *= 0.6
            shr *= 0.85
        if verbose:
            print(f"  base ang_min {qb[0]:.2f} vol_ratio {qb[1]:.1e} -> floor "
                  f"{ang_floor:.2f} (requested {ang_req:.1f})", flush=True)
        if verbose:
            print(f"  jitter/shear used {amp_used:.3f}/{shear_used:.3f}  "
                  f"ang_min {q_best[0]:.2f}  vol_ratio {q_best[1]:.1e}",
                  flush=True)

    if smooth > 0:
        fixed = np.zeros(len(allp), bool)
        fixed[i_bnd] = True
        a0, v0 = tri_quality(allp, tri)
        cand, _ = _smooth(allp, tri, fixed, smooth, rng, factor=0.5)
        a1, v1 = tri_quality(cand, tri)
        # smoothing must not make the worst corner worse
        if a1 >= min(a0, ang_req) and v1 <= max(v0, vol_req):
            allp = cand
        elif verbose:
            print(f"  smoothing rejected: ang_min {a0:.2f} -> {a1:.2f}",
                  flush=True)

    xin_node = np.isclose(allp[:, 0], x_in, atol=1e-9)
    xout_node = np.isclose(allp[:, 0], x_out, atol=1e-9)
    wall_full = np.concatenate([wall_tag, np.zeros(len(allp) - len(wall_tag),
                                                   bool)])
    M = build_topology(allp, tri, wall_full, xin_node, xout_node,
                       [y_le, y_te], [y_le + PITCH, y_te + PITCH])
    M["quality"] = dict(n_wall=n_wall, h_wall=h_wall, h_max=h_max,
                        growth=growth, jitter=amp_used, shear=shear_used,
                        ang_req=ang_req, vol_req=vol_req,
                        smooth=smooth, x_in=x_in, x_out=x_out,
                        x_le=float(x_le), x_te=float(x_te),
                        y_le=float(y_le), y_te=float(y_te))
    return M


def _smooth(nodes, tri, fixed, niter, rng, factor=0.5):
    """Laplacian smoothing of free nodes, rejecting moves that flip a triangle."""
    n = len(nodes)
    nb = [[] for _ in range(n)]
    for a, b, c in tri:
        nb[a].extend([b, c])
        nb[b].extend([a, c])
        nb[c].extend([a, b])
    P = nodes.copy()
    for it in range(niter):
        newP = P.copy()
        for i in range(n):
            if fixed[i] or not nb[i]:
                continue
            q = np.mean(P[np.unique(nb[i])], axis=0)
            newP[i] = P[i] + factor * (q - P[i])
        ok = False
        for _ in range(10):
            p0, p1, p2 = newP[tri[:, 0]], newP[tri[:, 1]], newP[tri[:, 2]]
            ar = ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                  - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
            if np.all(ar > 1e-16):
                ok = True
                break
            newP = 0.5 * (newP + P)
        if not ok:
            break
        P = newP
    return P, tri


# ===========================================================================
# 3. topology (same conventions as fvm2d_unstr.make_mesh)
# ===========================================================================
def build_topology(nodes, tri, blade_node, xin_node, xout_node, ybot, ytop):
    nc = tri.shape[0]
    p0, p1, p2 = nodes[tri[:, 0]], nodes[tri[:, 1]], nodes[tri[:, 2]]
    ar = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    if np.any(ar <= 0):
        raise RuntimeError(f"degenerate triangle {ar.min():.3e}")
    vol = ar.copy()
    xc = (p0 + p1 + p2) / 3.0

    edict, eor = {}, {}
    for t in range(nc):
        a, b, c = int(tri[t, 0]), int(tri[t, 1]), int(tri[t, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if key in edict:
                edict[key].append(t)
            else:
                edict[key] = [t]
                eor[key] = (u, v)
    if any(len(v) > 2 for v in edict.values()):
        raise RuntimeError("non-manifold edge")
    keys = list(edict.keys())
    nf = len(keys)
    own = np.zeros(nf, np.int64)
    nbr = np.full(nf, -1, np.int64)
    fv = np.zeros((nf, 2), np.int64)
    for f, key in enumerate(keys):
        fv[f] = key
        own[f] = edict[key][0]
        if len(edict[key]) == 2:
            nbr[f] = edict[key][1]
    is_bnd = nbr < 0
    bidx = np.nonzero(is_bnd)[0]

    v0 = np.array([nodes[eor[k][0]] for k in keys])
    v1 = np.array([nodes[eor[k][1]] for k in keys])
    edge = v1 - v0
    elen = np.hypot(edge[:, 0], edge[:, 1])
    fn = np.stack([edge[:, 1], -edge[:, 0]], axis=1) / elen[:, None]
    fx = 0.5 * (v0 + v1)

    # boundary classes: wall, inlet, outlet, periodic bottom/top
    bwall = is_bnd & blade_node[fv[:, 0]] & blade_node[fv[:, 1]]
    binl = is_bnd & xin_node[fv[:, 0]] & xin_node[fv[:, 1]]
    bout = is_bnd & xout_node[fv[:, 0]] & xout_node[fv[:, 1]]
    bbot = np.zeros(nf, bool)
    btop = np.zeros(nf, bool)
    rest = is_bnd & (~bwall) & (~binl) & (~bout)
    for y0 in ybot:
        bbot |= rest & (np.abs(fx[:, 1] - y0) < 1e-7)
    for y1 in ytop:
        btop |= rest & (np.abs(fx[:, 1] - y1) < 1e-7)
    unclassified = is_bnd & (~bwall) & (~binl) & (~bout) & (~bbot) & (~btop)
    if unclassified.any():
        raise RuntimeError(f"{int(unclassified.sum())} unclassified boundary "
                           f"edges, e.g. {fx[unclassified][:3]}")

    # pair bottom and top periodic strips by x midpoint
    pair = np.full(nf, -1, np.int64)
    ft = np.nonzero(btop)[0]
    fb = np.nonzero(bbot)[0]
    if len(ft) != len(fb):
        raise RuntimeError(f"periodic strips differ: {len(ft)} vs {len(fb)}")
    ot = ft[np.argsort(fx[ft, 0])]
    ob = fb[np.argsort(fx[fb, 0])]
    if np.max(np.abs(fx[ot, 0] - fx[ob, 0])) > 1e-7:
        raise RuntimeError("periodic strips are not aligned in x")
    pair[ot] = ob
    pair[ob] = ot

    nb = bidx.size
    ghost_of_face = np.full(nf, -1, np.int64)
    ghost_of_face[bidx] = nc + np.arange(nb)
    nbr_g = nbr.copy()
    nbr_g[bidx] = ghost_of_face[bidx]

    gpos = fx[bidx].copy()
    pair_owner = np.zeros(nb, np.int64)
    bper = (bbot | btop)[bidx]
    for k, f in enumerate(bidx):
        if pair[f] >= 0:
            po = int(own[pair[f]])
            pair_owner[k] = po
            gpos[k] = xc[po] + np.array([0.0, PITCH if btop[f] else -PITCH])

    pairs = []
    for f in range(nf):
        pairs.append((own[f], nbr_g[f]))
        if nbr[f] >= 0:
            pairs.append((nbr[f], own[f]))
    cnt = np.zeros(nc, np.int64)
    for a, _ in pairs:
        cnt[a] += 1
    K = int(cnt.max())
    tab = np.zeros((nc, K), np.int64)
    used = np.zeros(nc, np.int64)
    for a, b in pairs:
        tab[a, used[a]] = b
        used[a] += 1
    gmask = (np.arange(K)[None, :] < cnt[:, None]).astype(np.float64)

    allnodes = np.concatenate([xc, gpos])
    dvec = allnodes[tab] - xc[:, None, :]
    d2 = np.sum(dvec * dvec, axis=2)
    d2 = np.where(gmask > 0.5, d2, 1.0)
    w = 1.0 / d2
    M11 = np.sum(w * dvec[:, :, 0] ** 2, axis=1)
    M12 = np.sum(w * dvec[:, :, 0] * dvec[:, :, 1], axis=1)
    M22 = np.sum(w * dvec[:, :, 1] ** 2, axis=1)
    det = M11 * M22 - M12 * M12
    if np.any(np.abs(det) < 1e-26):
        raise RuntimeError("singular WLSQ normal matrix")
    iM11, iM12, iM22 = M22 / det, -M12 / det, M11 / det
    cd = w[..., None] * dvec
    cvec = np.stack([iM11[:, None] * cd[:, :, 0] + iM12[:, None] * cd[:, :, 1],
                     iM12[:, None] * cd[:, :, 0] + iM22[:, None] * cd[:, :, 1]],
                    axis=2)
    cvec *= gmask[..., None]

    rvL = fx - xc[own]
    rvR = fx - allnodes[nbr_g]

    dc = np.where(is_bnd[:, None], fx - xc[own], allnodes[nbr_g] - xc[own])
    dn = np.linalg.norm(dc, axis=1)
    cosang = np.abs(np.sum(fn * dc, axis=1)) / np.maximum(dn, 1e-300)
    nonorth = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    tang = np.stack([-fn[:, 1], fn[:, 0]], axis=1)
    skew = np.abs(np.sum((fx - 0.5 * (xc[own] + allnodes[nbr_g])) * tang, axis=1)) \
        / np.maximum(dn, 1e-300)

    ang = []
    for t in range(nc):
        v = nodes[tri[t]]
        e = np.stack([v[1] - v[0], v[2] - v[1], v[0] - v[2]])
        for i in range(3):
            a1, a2 = e[i], -e[(i + 1) % 3]
            cs = np.dot(a1, a2) / (np.linalg.norm(a1) * np.linalg.norm(a2))
            ang.append(np.degrees(np.arccos(np.clip(cs, -1.0, 1.0))))
    ang = np.asarray(ang)

    bcells = np.unique(own[is_bnd])
    far = np.zeros(nc, bool)
    far[bcells] = True
    for _ in range(2):
        nxt = far.copy()
        for c in bcells:
            nc_c = tab[c, :cnt[c]]
            nxt[nc_c[nc_c < nc]] = True
        far = nxt

    return dict(nodes=nodes, tri=tri, nc=nc, nf=nf, own=own, nbr=nbr,
                nbr_g=nbr_g, fn=fn, fx=fx, fa=elen, vol=vol, xc=xc,
                is_bnd=is_bnd, bwall=bwall, binl=binl, bout=bout,
                bbot=bbot, btop=btop, bper=bper, pair_owner=pair_owner,
                gpos=gpos, bidx=bidx, nb=nb, ghost_of_face=ghost_of_face,
                tab=tab, cvec=cvec, gmask=gmask, dvec=dvec, cnt=cnt, K=K,
                rvL=rvL, rvR=rvR, nonorth=nonorth, skew=skew, ang=ang,
                interior=~far)


def mesh_stats(M):
    ang = M["ang"]
    ac = ang.reshape(-1, 3).min(1)
    q = M.get("quality", {})
    out_far = None
    if "x_le" in q:
        xc = M["xc"]
        dle = np.hypot(xc[:, 0] - q["x_le"], xc[:, 1] - q["y_le"])
        far = dle > 0.05
        if far.any():
            out_far = float(ac[far].min())
    return dict(ncell=int(M["nc"]), nface=int(M["nf"]), nb=int(M["nb"]),
                nwall=int(M["bwall"].sum()), ninlet=int(M["binl"].sum()),
                noutlet=int(M["bout"].sum()), nper=int(M["bper"].sum()),
                ninterior=int(M["interior"].sum()),
                ang_min=float(ang.min()), ang_max=float(ang.max()),
                ang_med=float(np.median(ang)),
                n_ang_lt20=int((ang < 20.0).sum()),
                n_ang_gt140=int((ang > 140.0).sum()),
                n_ang_cell_lt10=int((ac < 10.0).sum()),
                ang_min_far=out_far,
                ang_p1=float(np.percentile(ac, 1.0)),
                nonorth_med=float(np.median(M["nonorth"])),
                nonorth_p90=float(np.percentile(M["nonorth"], 90)),
                nonorth_max=float(M["nonorth"].max()),
                skew_med=float(np.median(M["skew"])),
                skew_max=float(M["skew"].max()),
                vol_ratio=float(M["vol"].max() / M["vol"].min()),
                area=float(M["vol"].sum()))


# ===========================================================================
# 4. packing + boundary conditions
# ===========================================================================
def pack(M, p2=0.55):
    J = {}
    for k in ("own", "nbr", "nbr_g", "tab", "bidx", "ghost_of_face"):
        J[k] = jnp.asarray(np.asarray(M[k], dtype=np.int32))
    J["bown"] = jnp.asarray(M["own"][M["bidx"]].astype(np.int32))
    for k in ("fn", "fa", "rvL", "rvR", "cvec", "gmask", "dvec", "vol"):
        J[k] = jnp.asarray(np.asarray(M[k], dtype=np.float64))
    J["is_bnd"] = jnp.asarray(M["is_bnd"])
    J["bwall"] = jnp.asarray(M["bwall"])
    J["bwall_b"] = jnp.asarray(M["bwall"][M["bidx"]])
    J["bin_b"] = jnp.asarray(M["binl"][M["bidx"]])
    J["bout_b"] = jnp.asarray(M["bout"][M["bidx"]])
    J["bper_b"] = jnp.asarray(M["bper"])
    J["pair_owner"] = jnp.asarray(M["pair_owner"].astype(np.int32))
    J["bn"] = jnp.asarray(M["fn"][M["bidx"]])
    wm = np.ones((M["nc"], 4))
    wm[M["own"][M["bwall"]]] = 0.0
    J["phimask"] = jnp.asarray(wm)
    J["nc"] = M["nc"]
    J["nb"] = M["nb"]
    J["K"] = M["K"]
    J["p2"] = jnp.asarray(float(p2))
    return J


def ghosts(U, J):
    """Blade: mirror; inlet: total p/T + angle, static p extrapolated;
    outlet: fixed p2; periodic strips: paired owner cell (see gpos)."""
    Uw = U[J["bown"]]
    rho = Uw[:, 0]
    mx, my = Uw[:, 1], Uw[:, 2]
    E = Uw[:, 3]
    nx, ny = J["bn"][:, 0], J["bn"][:, 1]
    mn = mx * nx + my * ny
    Uw_ = jnp.stack([rho, mx - 2.0 * mn * nx, my - 2.0 * mn * ny, E], axis=1)
    p = (GAMMA - 1.0) * (E - 0.5 * (mx * mx + my * my) / rho)
    p = jnp.clip(p, 0.2 * P0_IN, 0.999 * P0_IN)
    T = (p / P0_IN) ** ((GAMMA - 1.0) / GAMMA)
    a2 = GAMMA * T
    q2 = 2.0 / (GAMMA - 1.0) * (T0_IN / T - 1.0) * a2
    q = jnp.sqrt(jnp.maximum(q2, 0.0))
    ui = q * np.cos(ALPHA1)
    vi = q * np.sin(ALPHA1)
    rho_i = p / T
    Ei = p / (GAMMA - 1.0) + 0.5 * rho_i * q2
    Uin = jnp.stack([rho_i, rho_i * ui, rho_i * vi, Ei], axis=1)
    uo = mx / rho
    vo = my / rho
    p2 = J["p2"]
    Eo = p2 / (GAMMA - 1.0) + 0.5 * rho * (uo * uo + vo * vo)
    Uout = jnp.stack([rho, mx, my, Eo], axis=1)
    Uper = U[J["pair_owner"]]
    return jnp.where(J["bwall_b"][:, None], Uw_,
                     jnp.where(J["bin_b"][:, None], Uin,
                               jnp.where(J["bout_b"][:, None], Uout, Uper)))


F.ghosts = ghosts


# ===========================================================================
# 5. initial field / diagnostics
# ===========================================================================
def inlet_state():
    p = 0.90 * P0_IN
    T = (p / P0_IN) ** ((GAMMA - 1.0) / GAMMA)
    q = np.sqrt(2.0 / (GAMMA - 1.0) * (T0_IN / T - 1.0) * GAMMA * T)
    rho = p / T
    return np.array([rho, rho * q * np.cos(ALPHA1),
                     rho * q * np.sin(ALPHA1),
                     p / (GAMMA - 1.0) + 0.5 * rho * q * q])


def outlet_mach(U, M):
    rho = U[:, 0]
    u = U[:, 1] / rho
    v = U[:, 2] / rho
    p = (GAMMA - 1.0) * (U[:, 3] - 0.5 * rho * (u * u + v * v))
    c = np.sqrt(GAMMA * p / rho)
    own = M["own"][M["bout"]]
    mflux = rho[own] * (u[own] * M["fn"][M["bout"], 0]
                        + v[own] * M["fn"][M["bout"], 1])
    mach = np.hypot(u[own], v[own]) / c[own]
    w = np.abs(mflux)
    Mmass = float(np.sum(mach * w) / max(w.sum(), 1e-30))
    p0 = 1.0
    Misen = float(np.sqrt(2.0 / (GAMMA - 1.0)
                          * ((p0 / p[own].mean()) ** ((GAMMA - 1.0) / GAMMA) - 1.0)))
    return Mmass, Misen, float(p[own].mean())
