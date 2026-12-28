"""E2: unstructured triangular FVM for 2D Euler (cell-centred, JAX).

Differences from fvm2d.py (E1, structured Cartesian):
  * cell-centred on an unstructured triangle mesh: body-fitted O-grid around a
    circular cylinder inside an annular far field;
  * cell gradients by weighted least squares (WLSQ) over the face neighbours
    (3 points for a triangle), which is where negative interpolation weights
    come from on skewed meshes;
  * MUSCL reconstruction  U_f^- = U_P + phi_P * g_P.(x_f-x_P);
  * two limiters
        'bj'   Barth-Jespersen, componentwise: phi_{P,c}=clip(min_k r_{Pkc},0,1),
               r_{Pkc} = (U_Nc-U_Pc)/(g_Pc . d_PN)
        'grad' gradient-ratio, one scalar per cell (component coupled):
               phi_P = clip(min_k |dU_k| / |g_P . d_k|, 0, 1)
  * the face value is linear in *all* cells of the gradient stencil,
        U_f^- = sum_Q omega_{fQ} U_Q ,
    and omega is not sign-definite on a skewed mesh.

The residual is  R(U, dphi, ov):
  * dphi adds to the limiter field phi, so dR/dphi is one JVP away and gives the
    rank-sum factor Phi_e exactly;
  * ov replaces phi on an event set by the *tangent line of one branch*,
        phi <- alpha*(d0.dU) + beta*(G0.G) + cc ,
    which is linear in U, so AD of R returns exactly the one-sided derivative at
    the kink (E1's KINK_COEF idea, vectorised).
"""
import functools

import numpy as np
import scipy.sparse as sp

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

GAMMA = 1.4


# ===========================================================================
# 1. mesh
# ===========================================================================
def make_mesh(nr, nth, r0=0.15, r1=0.62, cx=0.5, cy=0.5, jitter=0.0, seed=0,
              shear=0.0, diag_alt=False):
    """Annular O-grid around a cylinder, each quad split into two triangles.

    jitter  : uniform random node displacement in units of the local spacing;
              only interior rings move, the cylinder and the far-field circles
              stay exact so that the BCs remain conformal.
    shear   : smooth global shear, breaks the O-grid mirror symmetry.
    diag_alt: flip the diagonal in every other quad (more isotropic triangles).
    """
    rng = np.random.default_rng(seed)
    th = 2.0 * np.pi * np.arange(nth) / nth
    rr = np.linspace(r0, r1, nr + 1)
    X = np.zeros((nr + 1, nth, 2))
    for i, ri in enumerate(rr):
        X[i, :, 0] = cx + ri * np.cos(th)
        X[i, :, 1] = cy + ri * np.sin(th)
    if jitter > 0.0:
        for i in range(1, nr):
            dr = rr[i + 1] - rr[i]
            dt = rr[i] * 2.0 * np.pi / nth
            amp = jitter * min(dr, dt)
            X[i, :, 0] += rng.uniform(-amp, amp, nth)
            X[i, :, 1] += rng.uniform(-amp, amp, nth)
    if shear != 0.0:
        rad = np.hypot(X[..., 0] - cx, X[..., 1] - cy)
        t = (rad - r0) / (r1 - r0)
        X[..., 0] += shear * (X[..., 1] - cy) * t
    nodes = X.reshape(-1, 2)

    tri = []
    for i in range(nr):
        for j in range(nth):
            jn = (j + 1) % nth
            a, b = i * nth + j, i * nth + jn
            c, d = (i + 1) * nth + jn, (i + 1) * nth + j
            if diag_alt and (i + j) % 2 == 0:
                tri.append((a, b, d))
                tri.append((b, c, d))
            else:
                tri.append((a, b, c))
                tri.append((a, c, d))
    tri = np.asarray(tri, dtype=np.int64)

    p0, p1, p2 = nodes[tri[:, 0]], nodes[tri[:, 1]], nodes[tri[:, 2]]
    ar = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    if np.any(ar < 0.0):                      # make every triangle CCW
        neg = np.nonzero(ar < 0.0)[0]
        tri[neg] = tri[neg][:, [0, 2, 1]]
        p0, p1, p2 = nodes[tri[:, 0]], nodes[tri[:, 1]], nodes[tri[:, 2]]
        ar = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                    - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    if np.any(ar <= 0.0):
        raise RuntimeError(f"degenerate triangle, min area {ar.min():.3e}")

    nc = tri.shape[0]
    vol = ar.copy()
    xc = (p0 + p1 + p2) / 3.0

    # ---- faces from the CCW-oriented edges -----------------------------
    # The owner's edge is kept in its CCW order, so the outward normal is exactly
    # (e_y, -e_x)/|e| and sum_f n_f A_f = 0 holds identically for every cell.
    edict = {}
    eor = {}
    for t in range(nc):
        a, b, c = int(tri[t, 0]), int(tri[t, 1]), int(tri[t, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if key in edict:
                edict[key].append(t)
            else:
                edict[key] = [t]
                eor[key] = (u, v)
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
    if int((nbr < 0).sum()) != 2 * nth:
        raise RuntimeError("unexpected number of boundary edges")

    v0 = np.array([nodes[eor[k][0]] for k in keys])
    v1 = np.array([nodes[eor[k][1]] for k in keys])
    edge = v1 - v0
    elen = np.hypot(edge[:, 0], edge[:, 1])
    fn = np.stack([edge[:, 1], -edge[:, 0]], axis=1) / elen[:, None]
    fx = 0.5 * (v0 + v1)

    is_bnd = nbr < 0
    rad = np.hypot(nodes[:, 0] - cx, nodes[:, 1] - cy)
    bwall = is_bnd & (np.abs(rad[fv[:, 0]] - r0) < 1e-9) \
        & (np.abs(rad[fv[:, 1]] - r0) < 1e-9)
    bfar = is_bnd & (~bwall)
    if int(bwall.sum() + bfar.sum()) != int(is_bnd.sum()):
        raise RuntimeError("boundary classification failed")

    bidx = np.nonzero(is_bnd)[0]
    ghost_of_face = np.full(nf, -1, np.int64)
    ghost_of_face[bidx] = nc + np.arange(bidx.size)
    nb = bidx.size
    nbr_g = nbr.copy()
    nbr_g[bidx] = ghost_of_face[bidx]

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

    allnodes = np.concatenate([xc, fx[bidx]])      # cell centroids + ghosts
    dvec = allnodes[tab] - xc[:, None, :]
    d2 = np.sum(dvec * dvec, axis=2)
    d2 = np.where(gmask > 0.5, d2, 1.0)
    w = 1.0 / d2
    M11 = np.sum(w * dvec[:, :, 0] ** 2, axis=1)
    M12 = np.sum(w * dvec[:, :, 0] * dvec[:, :, 1], axis=1)
    M22 = np.sum(w * dvec[:, :, 1] ** 2, axis=1)
    det = M11 * M22 - M12 * M12
    if np.any(np.abs(det) < 1e-24):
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
    mid = 0.5 * (xc[own] + allnodes[nbr_g])
    tang = np.stack([-fn[:, 1], fn[:, 0]], axis=1)
    skew = np.abs(np.sum((fx - mid) * tang, axis=1)) / np.maximum(dn, 1e-300)

    ang = []
    for t in range(nc):
        v = nodes[tri[t]]
        e = np.stack([v[1] - v[0], v[2] - v[1], v[0] - v[2]])
        for i in range(3):
            a1 = e[i]
            a2 = -e[(i + 1) % 3]
            cs = np.dot(a1, a2) / (np.linalg.norm(a1) * np.linalg.norm(a2))
            ang.append(np.degrees(np.arccos(np.clip(cs, -1.0, 1.0))))
    ang = np.asarray(ang)

    bcells = np.unique(own[is_bnd])
    far = np.zeros(nc, bool)
    far[bcells] = True
    for _ in range(2):                    # 2 rings away from any boundary
        nxt = far.copy()
        for c in bcells:
            nb_c = tab[c, :cnt[c]]
            nxt[nb_c[nb_c < nc]] = True
        far = nxt

    return dict(nodes=nodes, tri=tri, nc=nc, nf=nf, own=own, nbr=nbr,
                nbr_g=nbr_g, fn=fn, fx=fx, fa=elen, vol=vol, xc=xc,
                is_bnd=is_bnd, bwall=bwall, bfar=bfar, bidx=bidx, nb=nb,
                ghost_of_face=ghost_of_face, tab=tab, cvec=cvec, gmask=gmask,
                dvec=dvec, cnt=cnt, K=K, rvL=rvL, rvR=rvR, nonorth=nonorth,
                skew=skew, ang=ang, interior=~far)


def mesh_stats(M):
    ang = M["ang"]
    return dict(ncell=int(M["nc"]), nface=int(M["nf"]), nb=int(M["nb"]),
                ninterior=int(M["interior"].sum()),
                ang_min=float(ang.min()), ang_max=float(ang.max()),
                ang_med=float(np.median(ang)),
                n_ang_lt20=int((ang < 20.0).sum()),
                n_ang_gt140=int((ang > 140.0).sum()),
                nonorth_med=float(np.median(M["nonorth"])),
                nonorth_p90=float(np.percentile(M["nonorth"], 90)),
                nonorth_max=float(M["nonorth"].max()),
                skew_med=float(np.median(M["skew"])),
                skew_max=float(M["skew"].max()),
                vol_ratio=float(M["vol"].max() / M["vol"].min()))


def pack(M):
    J = {}
    for k in ("own", "nbr", "nbr_g", "tab", "bidx", "ghost_of_face"):
        J[k] = jnp.asarray(np.asarray(M[k], dtype=np.int32))
    J["bown"] = jnp.asarray(M["own"][M["bidx"]].astype(np.int32))
    for k in ("fn", "fa", "rvL", "rvR", "cvec", "gmask", "dvec", "vol"):
        J[k] = jnp.asarray(np.asarray(M[k], dtype=np.float64))
    J["is_bnd"] = jnp.asarray(M["is_bnd"])
    J["bwall"] = jnp.asarray(M["bwall"])
    J["bwall_b"] = jnp.asarray(M["bwall"][M["bidx"]])
    J["bfar"] = jnp.asarray(M["bfar"])
    J["bn"] = jnp.asarray(M["fn"][M["bidx"]])
    wm = np.ones((M["nc"], 4))
    wm[M["own"][M["bwall"]]] = 0.0
    J["phimask"] = jnp.asarray(wm)
    J["nc"] = M["nc"]
    J["nb"] = M["nb"]
    J["K"] = M["K"]
    return J


def set_farfield(J, U, M):
    """Split the far-field ghosts into inflow (fixed state) and outflow (zero
    normal gradient) once, from the initial field.  The far field is supersonic,
    so u.n never changes sign along the pseudo-time path: the mask is a constant
    and adds no kink to R."""
    Un = np.asarray(U)
    u = Un[..., 1] / Un[..., 0]
    v = Un[..., 2] / Un[..., 0]
    bo = M["own"][M["bidx"]]
    un = u[bo] * M["fn"][M["bidx"], 0] + v[bo] * M["fn"][M["bidx"], 1]
    J["bin"] = jnp.asarray((~M["bwall"][M["bidx"]]) & (un < 0.0))
    J["Uinf"] = jnp.asarray(Un[bo])
    return J


# ===========================================================================
# 2. residual
# ===========================================================================
def prim(U):
    rho = U[..., 0]
    u = U[..., 1] / rho
    v = U[..., 2] / rho
    p = (GAMMA - 1.0) * (U[..., 3] - 0.5 * rho * (u * u + v * v))
    return rho, u, v, p


def fluxdotn(U, n):
    rho, u, v, p = prim(U)
    E = U[..., 3]
    un = u * n[..., 0] + v * n[..., 1]
    return jnp.stack([rho * un,
                      rho * u * un + p * n[..., 0],
                      rho * v * un + p * n[..., 1],
                      un * (E + p)], axis=-1)


def ghosts(U, J):
    Uw = U[J["bown"]]
    mx, my = Uw[:, 1], Uw[:, 2]
    nx, ny = J["bn"][:, 0], J["bn"][:, 1]
    mn = mx * nx + my * ny
    Ug = jnp.stack([Uw[:, 0], mx - 2.0 * mn * nx, my - 2.0 * mn * ny, Uw[:, 3]],
                   axis=1)
    return jnp.where(J["bwall_b"][:, None], Ug,
                     jnp.where(J["bin"][:, None], J["Uinf"], Uw))


def gradient(Uext, J):
    Un = Uext[J["tab"]]
    Up = Uext[:J["nc"]][:, None, :]
    return jnp.einsum("nkx,nkc->nxc", J["cvec"], Un - Up)


def kink_fields(Uext, J, g):
    dlt = Uext[J["tab"]] - Uext[:J["nc"]][:, None, :]
    G = jnp.einsum("nkx,nxc->nkc", J["dvec"], g)
    gm = J["gmask"][:, :, None]
    Gs = jnp.where(jnp.abs(G) > 1e-30, G, -1e-30)
    r = jnp.where(gm > 0.5, jnp.clip(dlt / Gs, -1e12, 1e12), 1e30)
    phi_bj = jnp.clip(jnp.min(r, axis=1), 0.0, 1.0)
    d0 = jnp.where(gm > 0.5, dlt, 0.0)
    G0 = jnp.where(gm > 0.5, G, 0.0)
    num = jnp.sqrt(jnp.sum(d0 * d0, axis=2) + 1e-299)
    den = jnp.sqrt(jnp.sum(G0 * G0, axis=2) + 1e-299)
    rq = jnp.where(gm[:, :, 0] > 0.5, num / jnp.maximum(den, 1e-14), 1e30)
    phi_g = jnp.clip(jnp.min(rq, axis=1), 0.0, 1.0)
    # smooth (epsilon) minimum of the same componentwise ratios: used only by
    # the epsilon-homotopy, lim='sm'; at eps -> 0 it reproduces phi_bj
    eps = J.get("smeps", 1e-2)
    rm = jnp.min(r, axis=1, keepdims=True)
    ex = jnp.where(gm > 0.5, jnp.exp(-(r - rm) / eps), 0.0)
    smin = rm[:, 0, :] - eps * jnp.log(jnp.sum(ex, axis=1) + 1e-300)
    phi_sm = jnp.clip(smin, 0.0, 1.0)
    return phi_bj, phi_g, dlt, G, phi_sm


def _gather_slot(arr, ksel):
    """arr[n, ksel[n,c], c] for a (nc,K,4) array and a (nc,4) index array."""
    n = jnp.arange(arr.shape[0])[:, None]
    c = jnp.arange(4)[None, :]
    return arr[n, ksel, c]


def _apply_ov(phi, dlt, G, ov):
    if ov is None:
        return phi
    mask, alpha, beta, cc, d0, G0, ksel, mode = ov
    q = _gather_slot(dlt, ksel)
    s = _gather_slot(G, ksel)
    if mode == 0:
        # Barth-Jespersen is componentwise: phi_c depends on (dU_c, G_c) only.
        # Summing over c here would mix the components of *two* events that sit
        # in the same cell, which silently breaks the one-sided derivative.
        qd = d0 * q
        sg = G0 * s
    else:
        qd = jnp.sum(d0 * q, axis=1)[:, None]
        sg = jnp.sum(G0 * s, axis=1)[:, None]
    return jnp.where(mask, alpha * qd + beta * sg + cc, phi)


def phi_field(U, J, lam, lim, ov=None):
    """The limiter field phi (nc,4) that the residual actually uses, including
    the branch override.  Used for the FD check of dphi/dU."""
    Uext = jnp.concatenate([U, ghosts(U, J)], axis=0)
    g = gradient(Uext, J)
    phi_bj, phi_g, dlt, G, phi_sm = kink_fields(Uext, J, g)
    phi = phi_bj if lim == "bj" else (jnp.repeat(phi_g[:, None], 4, axis=1)
                                      if lim == "grad" else phi_sm)
    phi = phi * J["phimask"]
    return _apply_ov(phi, dlt, G, ov)


def residual(U, J, lam, lim, dphi=None, ov=None):
    Uext = jnp.concatenate([U, ghosts(U, J)], axis=0)
    g = gradient(Uext, J)
    phi_bj, phi_g, dlt, G, phi_sm = kink_fields(Uext, J, g)
    phi = phi_bj if lim == "bj" else (jnp.repeat(phi_g[:, None], 4, axis=1)
                                      if lim == "grad" else phi_sm)
    phi = phi * J["phimask"]
    phi = _apply_ov(phi, dlt, G, ov)
    if dphi is not None:
        phi = phi + dphi

    ge = jnp.concatenate([g, jnp.zeros((J["nb"], 2, 4))], axis=0)
    pe = jnp.concatenate([phi, jnp.zeros((J["nb"], 4))], axis=0)

    own, nbrg = J["own"], J["nbr_g"]
    UL = Uext[own] + pe[own] * jnp.einsum("fxc,fx->fc", ge[own], J["rvL"])
    UR = Uext[nbrg] + pe[nbrg] * jnp.einsum("fxc,fx->fc", ge[nbrg], J["rvR"])

    nrm = J["fn"]
    Fc = 0.5 * (fluxdotn(UL, nrm) + fluxdotn(UR, nrm)) - 0.5 * lam * (UR - UL)
    pb = 0.5 * (prim(UL)[3] + prim(UR)[3])
    z = jnp.zeros_like(pb)
    Fw = jnp.stack([z, pb * nrm[:, 0], pb * nrm[:, 1], z], axis=1)
    Fc = jnp.where(J["bwall"][:, None], Fw, Fc) * J["fa"][:, None]

    R = jnp.zeros((J["nc"], 4)).at[own].add(Fc)
    real = J["nbr"] >= 0
    R = R.at[jnp.where(real, J["nbr"], 0)].add(
        jnp.where(real[:, None], -Fc, 0.0))
    # R = -div(F)/V  (so that U_t = R, the same sign convention as fvm2d.py)
    return -R / J["vol"][:, None]


# ===========================================================================
# 3. Jacobian / rank-sum factors
# ===========================================================================
def jacobian(U, J, lam, lim, ov=None, chunk=128, drop=1e-13):
    nc = J["nc"]
    f = jax.jit(functools.partial(residual, J=J, lam=lam, lim=lim, ov=ov))
    U = jnp.asarray(U)
    rows, cols, vals = [], [], []
    for s in range(0, nc, chunk):
        idx = np.arange(s, min(s + chunk, nc))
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
    if not vals:
        return sp.csr_matrix((4 * nc, 4 * nc))
    return sp.csr_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(4 * nc, 4 * nc))


def phi_columns(U, J, lam, lim, evs, chunk=32):
    """Phi (4nc, m) = dR/dphi at the selected limiter slots.  The primal point
    must be dphi = 0 (R is cubic in phi, so the derivative at dphi = 1 is a
    different number)."""
    nc = J["nc"]
    U = jnp.asarray(U)
    Z = jnp.zeros((nc, 4))
    f = jax.jit(lambda dd: residual(U, J, lam, lim, dphi=dd))
    out = np.zeros((4 * nc, len(evs)))
    for s in range(0, len(evs), chunk):
        sub = evs[s:s + chunk]
        D = np.zeros((len(sub), nc, 4))
        for k, ev in enumerate(sub):
            if ev["comp"] < 0:
                D[k, ev["cell"], :] = 1.0
            else:
                D[k, ev["cell"], ev["comp"]] = 1.0
        res = jax.vmap(lambda d: jax.jvp(f, (Z,), (d,))[1])(jnp.asarray(D))
        out[:, s:s + len(sub)] = np.asarray(res).reshape(len(sub), 4 * nc).T
    return out


# ===========================================================================
# 4. numpy side: fields, events, interpolation weights, branch data
# ===========================================================================
def grad_np(U, J, M):
    Uext = np.concatenate([U, np.asarray(ghosts(jnp.asarray(U), J))], axis=0)
    d = Uext[np.asarray(J["tab"])] - Uext[:M["nc"]][:, None, :]
    g = np.einsum("nkx,nkc->nxc", np.asarray(J["cvec"]), d)
    return g, Uext


def fields(U, J, M):
    g, Uext = grad_np(U, J, M)
    dlt = Uext[np.asarray(J["tab"])] - Uext[:M["nc"]][:, None, :]
    G = np.einsum("nkx,nxc->nkc", np.asarray(J["dvec"]), g)
    gm = np.asarray(J["gmask"]) > 0.5
    safeG = np.where(np.abs(G) > 1e-30, G, -1e-30)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        r = np.where(gm[..., None], np.clip(dlt / safeG, -1e12, 1e12), np.nan)
    return dict(g=g, Uext=Uext, dlt=dlt, G=G, r=r, gm=gm)


def phis(L, lim):
    gm = L["gm"]
    phi_bj = np.clip(np.nanmin(np.where(gm[..., None], L["r"], np.inf),
                               axis=1), 0.0, 1.0)
    if lim == "bj":
        return phi_bj
    d0 = np.where(gm[..., None], L["dlt"], 0.0)
    G0 = np.where(gm[..., None], L["G"], 0.0)
    num = np.sqrt(np.sum(d0 * d0, axis=2))
    den = np.sqrt(np.sum(G0 * G0, axis=2))
    with np.errstate(divide="ignore", invalid="ignore"):
        rq = np.where(gm, num / np.maximum(den, 1e-300), np.inf)
    return np.repeat(np.clip(np.min(rq, axis=1), 0.0, 1.0)[:, None], 4, axis=1)


def face_weights(U, J, M, lim):
    """omega_{fQ} with U_f^- = sum_Q omega_{fQ} U_Q, both sides, all components."""
    L = fields(U, J, M)
    phi = phis(L, lim)
    phi = phi * np.asarray(J["phimask"])
    cvec = np.asarray(J["cvec"])
    own, nbrg = M["own"], M["nbr_g"]
    nc = M["nc"]
    res = {"phi": phi}
    for cell, rv, name in ((own, M["rvL"], "L"), (nbrg, M["rvR"], "R")):
        ok = (cell < nc)[:, None]
        cl = np.clip(cell, 0, nc - 1)
        wq = np.einsum("fkx,fx->fk", cvec[cl], rv) * ok
        om = phi[cl][:, :, None] * wq[:, None, :]
        allw = np.concatenate([(1.0 - om.sum(axis=2))[:, :, None], om], axis=2)
        res[name] = dict(
            wmin=allw.min(axis=2), wmax=allw.max(axis=2),
            wneg=(allw < -1e-13).any(axis=2),
            mneg=np.abs(np.where(allw < 0.0, allw, 0.0)).sum(axis=2),
            mpos=np.where(allw > 0.0, allw, 0.0).sum(axis=2),
            nneg=(allw < -1e-13).sum(axis=2),
            wsum=allw.sum(axis=2))
    return res


def ratio_field(L, lim):
    """The quantity the limiter actually minimises over the stencil."""
    if lim == "bj":
        return np.where(L["gm"][..., None], L["r"], np.inf)
    d0 = np.where(L["gm"][..., None], L["dlt"], 0.0)
    G0 = np.where(L["gm"][..., None], L["G"], 0.0)
    num = np.sqrt(np.sum(d0 * d0, axis=2))
    den = np.sqrt(np.sum(G0 * G0, axis=2))
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = np.where(L["gm"], num / np.maximum(den, 1e-300), np.inf)
    return np.repeat(rr[:, :, None], 4, axis=2)


def binding(L, lim):
    r = ratio_field(L, lim)
    k = np.argmin(r, axis=1)
    rmin = np.take_along_axis(r, k[..., None], axis=1)[..., 0]
    r2 = r.copy()
    np.put_along_axis(r2, k[..., None], np.inf, axis=1)
    rsec = np.min(r2, axis=1, initial=np.inf)
    return k, rmin, rsec


def event_table(L, M, lim, tau, mask_cells=None):
    """Kink candidates at the binding neighbour.  Types
         'r1' : binding r crosses 1 -> limiter leaves the phi=1 plateau
         'r0' : binding r crosses 0 -> limiter hits the phi=0 floor
    For lim='grad' the event is per cell (comp = -1)."""
    k, rmin, rsec = binding(L, lim)
    gap = np.abs(rsec - rmin)
    out = []
    comps = range(4) if lim == "bj" else [0]
    for typ, dist in (("r1", np.abs(rmin - 1.0)), ("r0", np.abs(rmin))):
        msk = (dist <= tau) & np.isfinite(rmin)
        if mask_cells is not None:
            msk = msk & mask_cells[:, None]
        ii, cc = np.nonzero(msk)
        for a in np.unique(ii):
            for c in comps:
                if not msk[a, c]:
                    continue
                out.append(dict(cell=int(a), comp=(int(c) if lim == "bj" else -1),
                                k=int(k[a, c]), type=typ,
                                r=float(rmin[a, c]), dist=float(dist[a, c]),
                                gap=float(gap[a, c])))
    return out


def select_events(ev, mmax, L):
    """Closest-first, one event per (cell,comp) slot, no near-pole ratio."""
    scale = float(np.median(np.abs(L["G"])))
    ev = sorted(ev, key=lambda e: (e["dist"], -e["gap"]))
    seen, out = set(), []
    for e in ev:
        key = (e["cell"], e["comp"])
        if key in seen:
            continue
        if abs(L["G"][e["cell"], e["k"], max(e["comp"], 0)]) < 1e-4 * scale:
            continue
        seen.add(key)
        out.append(e)
        if len(out) >= mmax:
            break
    return out


def stencil_coef(M, cell, k):
    """m_Q with G = sum_Q m_Q U_Q  (Q over the stencil, plus the cell itself)."""
    ks = int(M["cnt"][cell])
    tabs = M["tab"][cell, :ks]
    cvs = M["cvec"][cell, :ks]
    dk = M["dvec"][cell, k]
    m = {}
    for Q, c in zip(tabs, cvs):
        m[int(Q)] = float(c @ dk)
    m[cell] = -sum(m.values())
    return m


def _branch(ev, side):
    """Which branch of the kink `side` ('+' or '-') picks."""
    return "ratio" if ((ev["type"] == "r1" and side == "-")
                       or (ev["type"] == "r0" and side == "+")) else "zero"


def phi_deriv(L, M, ev, side, lim):
    """d phi_e / dU on one side of the kink, as dict (cell,comp) -> coefficient."""
    if _branch(ev, side) == "zero":
        return {}
    P, k = ev["cell"], ev["k"]
    N = int(M["tab"][P, k])
    m = stencil_coef(M, P, k)
    out = {}
    if lim == "bj":
        c = ev["comp"]
        G = float(L["G"][P, k, c])
        r = float(L["r"][P, k, c])
        out[(N, c)] = 1.0 / G
        out[(P, c)] = out.get((P, c), 0.0) - 1.0 / G
        for Q, mq in m.items():
            out[(Q, c)] = out.get((Q, c), 0.0) - r * mq / G
    else:
        dl = L["dlt"][P, k, :]
        Gv = L["G"][P, k, :]
        nd = float(np.linalg.norm(dl))
        ng = float(np.linalg.norm(Gv))
        for c in range(4):
            out[(N, c)] = dl[c] / (nd * ng)
            out[(P, c)] = out.get((P, c), 0.0) - dl[c] / (nd * ng)
            for Q, mq in m.items():
                out[(Q, c)] = out.get((Q, c), 0.0) - nd * Gv[c] * mq / ng ** 3
    return out


def branch_ov(evs, side, L, M, lim):
    """Override for AD: phi <- alpha*(d0.dU) + beta*(G0.G) + cc on the event set."""
    nc = M["nc"]
    mask = np.zeros((nc, 4), bool)
    alpha = np.zeros((nc, 4))
    beta = np.zeros((nc, 4))
    cc = np.zeros((nc, 4))
    d0 = np.zeros((nc, 4))
    G0 = np.zeros((nc, 4))
    ksel = np.zeros((nc, 4), np.int32)
    for ev in evs:
        P, k = ev["cell"], ev["k"]
        br = _branch(ev, side)
        ksel[P, (ev["comp"] if lim == "bj" else slice(None))] = k
        if lim == "bj":
            c = ev["comp"]
            mask[P, c] = True
        else:
            mask[P, :] = True
        if br == "zero":
            cc[P, :] = 1.0 if ev["type"] == "r1" else 0.0
            continue
        if lim == "bj":
            c = ev["comp"]
            G = float(L["G"][P, k, c])
            r = float(L["r"][P, k, c])
            alpha[P, c] = 1.0 / G
            beta[P, c] = -r / G
            cc[P, c] = r
            d0[P, c] = 1.0
            G0[P, c] = 1.0
        else:
            dl = L["dlt"][P, k, :]
            Gv = L["G"][P, k, :]
            nd = float(np.linalg.norm(dl))
            ng = float(np.linalg.norm(Gv))
            alpha[P, :] = 1.0 / ng
            beta[P, :] = -nd / ng ** 2
            d0[P, :] = dl / nd
            G0[P, :] = Gv / ng
            cc[P, :] = nd / ng
    return (jnp.asarray(mask), jnp.asarray(alpha), jnp.asarray(beta),
            jnp.asarray(cc), jnp.asarray(d0), jnp.asarray(G0),
            jnp.asarray(ksel), 0 if lim == "bj" else 1)


def active_filter(evs, L, lim, tol=1e-10):
    """Keep only events whose k is still the arg-min of the limiter ratio and
    whose ratio is still on the kink.  An event that stops being binding is not a
    kink of phi any more: forcing its branch would change the *value* of phi, and
    the one-sided derivative would no longer be a derivative."""
    k, rmin, _ = binding(L, lim)
    out = []
    for e in evs:
        P, c, kk = e["cell"], max(e["comp"], 0), e["k"]
        if int(k[P, c]) != kk:
            continue
        if lim == "bj":
            kap = 1.0 if e["type"] == "r1" else 0.0
            if abs(float(L["r"][P, kk, c]) - kap) > tol:
                continue
            if not (L["gm"][P, kk]):
                continue
        else:
            dl = L["dlt"][P, kk, :]
            Gv = L["G"][P, kk, :]
            if abs(np.linalg.norm(dl) - np.linalg.norm(Gv)) > tol * max(
                    1.0, np.linalg.norm(Gv)):
                continue
        out.append(e)
    return out


def snap(U, J, M, wins, lim, niter=40):
    """Gauss-Seidel minimum-norm projection onto the kink constraints, with the
    local dU and G re-evaluated from the current U at every step."""
    U = np.array(U, dtype=float)
    pre = {}
    for ev in wins:
        P, k = ev["cell"], ev["k"]
        m = stencil_coef(M, P, k)
        pre[(P, k)] = (int(M["tab"][P, k]), m)
    for _ in range(niter):
        mx = 0.0
        for ev in wins:
            P, k = ev["cell"], ev["k"]
            N, m = pre[(P, k)]
            if lim == "bj":
                c = ev["comp"]
                dl = U[N, c] - U[P, c]
                G = sum(mq * U[Q, c] for Q, mq in m.items())
                tgt = 1.0 if ev["type"] == "r1" else 0.0
                f = dl - tgt * G
                g = {(N, c): 1.0, (P, c): -1.0}
                for Q, mq in m.items():
                    g[(Q, c)] = g.get((Q, c), 0.0) - tgt * mq
            else:
                if ev["type"] != "r1":
                    continue
                dl = U[N, :] - U[P, :]
                Gv = np.array([sum(mq * U[Q, c] for Q, mq in m.items())
                               for c in range(4)])
                nd = float(np.linalg.norm(dl))
                ng = float(np.linalg.norm(Gv))
                f = nd - ng
                g = {}
                for c in range(4):
                    u = dl[c] / max(nd, 1e-300)
                    g[(N, c)] = g.get((N, c), 0.0) + u
                    g[(P, c)] = g.get((P, c), 0.0) - u
                    for Q, mq in m.items():
                        g[(Q, c)] = g.get((Q, c), 0.0) - (Gv[c] / max(ng, 1e-300)) * mq
            gg = sum(v * v for v in g.values())
            if gg <= 0.0 or not np.isfinite(gg):
                continue
            st = -f / gg
            if not np.isfinite(st):
                continue
            mx = max(mx, abs(f))
            for (Q, c), v in g.items():
                U[Q, c] += st * v
        if mx < 1e-14:
            break
    return U, fields(U, J, M)


# ===========================================================================
# 5. RANS: viscous flux + k-omega SST (Menter 2003), 6 conserved fields
# ===========================================================================
#   U = (rho, rho u, rho v, E, rho k, rho omega),  R = 1,  c_v = 1/(gamma-1)
#   p = rho T (perfect gas, R = 1)
# The laminar viscosity is constant in the milestone-1 test.
NC_RANS = 6
PR_LAM = 0.72
PR_TURB = 0.9
SST = dict(b1=0.075, b2=0.0828, bs=0.09, sk1=0.85, sk2=1.0,
           sw1=0.5, sw2=0.856, a1=0.31, kap=0.41)
SST["g1"] = SST["b1"] / SST["bs"] - SST["sw1"] * SST["kap"] ** 2 / np.sqrt(SST["bs"])
SST["g2"] = SST["b2"] / SST["bs"] - SST["sw2"] * SST["kap"] ** 2 / np.sqrt(SST["bs"])


def prim6(U):
    rho = U[..., 0]
    u = U[..., 1] / rho
    v = U[..., 2] / rho
    p = (GAMMA - 1.0) * (U[..., 3] - 0.5 * rho * (u * u + v * v))
    T = p / rho
    k = U[..., 4] / rho
    w = U[..., 5] / rho
    return rho, u, v, p, T, k, w


def sst_blend(rho, mu, k, w, d, S2, gk, gw):
    """F1, F2, mu_t and the blended SST coefficients (Menter 2003, eqs. 2-8)."""
    kk = jnp.maximum(k, 1e-14)
    ww = jnp.maximum(w, 1e-14)
    dd = jnp.maximum(d, 1e-12)
    nu = mu / rho
    sqk = jnp.sqrt(kk)
    cd = jnp.maximum(2.0 * rho * SST["sw2"] / ww * jnp.sum(gk * gw, axis=-1),
                     1e-10)
    arg1 = jnp.minimum(jnp.maximum(sqk / (SST["bs"] * ww * dd),
                                   500.0 * nu / (dd * dd * ww)),
                       4.0 * rho * SST["sw2"] * kk / (cd * dd * dd))
    F1 = jnp.tanh(arg1 ** 4)
    arg2 = jnp.maximum(2.0 * sqk / (SST["bs"] * ww * dd),
                       500.0 * nu / (dd * dd * ww))
    F2 = jnp.tanh(arg2 ** 2)
    S = jnp.sqrt(jnp.maximum(S2, 0.0))
    mut = rho * SST["a1"] * kk / jnp.maximum(SST["a1"] * ww, F2 * S)
    b = F1 * SST["b1"] + (1.0 - F1) * SST["b2"]
    g = F1 * SST["g1"] + (1.0 - F1) * SST["g2"]
    sk = F1 * SST["sk1"] + (1.0 - F1) * SST["sk2"]
    sw = F1 * SST["sw1"] + (1.0 - F1) * SST["sw2"]
    return F1, F2, mut, b, g, sk, sw, cd


def strain_rate_sq(gu, gv):
    """2 S_ij S_ij from the velocity gradients, shape (...,2)."""
    Sxx, Syy = gu[..., 0], gv[..., 1]
    Sxy = 0.5 * (gu[..., 1] + gv[..., 0])
    return 2.0 * (Sxx * Sxx + Syy * Syy + 2.0 * Sxy * Sxy)


def visc_flux(u, v, T, k, w, gu, gv, gT, gk, gw, n, mu_e, kth, sk_mut, sw_mut):
    """Viscous flux dotted with n for the 6 conserved fields.

    All gradient arguments have shape (...,2), so the normal derivative is
    g.n with the last axis."""
    dudx, dudy = gu[..., 0], gu[..., 1]
    dvdx, dvdy = gv[..., 0], gv[..., 1]
    tr = dudx + dvdy
    txx = 2.0 * mu_e * dudx - (2.0 / 3.0) * mu_e * tr
    tyy = 2.0 * mu_e * dvdy - (2.0 / 3.0) * mu_e * tr
    txy = mu_e * (dudy + dvdx)
    tn_x = txx * n[..., 0] + txy * n[..., 1]
    tn_y = txy * n[..., 0] + tyy * n[..., 1]
    dTdn = gT[..., 0] * n[..., 0] + gT[..., 1] * n[..., 1]
    dkdn = gk[..., 0] * n[..., 0] + gk[..., 1] * n[..., 1]
    dwdn = gw[..., 0] * n[..., 0] + gw[..., 1] * n[..., 1]
    return jnp.stack([jnp.zeros_like(u), tn_x, tn_y,
                      u * tn_x + v * tn_y + kth * dTdn,
                      sk_mut * dkdn, sw_mut * dwdn], axis=-1)


def sst_source(rho, mut, k, w, Pk, gk, gw, b, g, F1):
    """k and omega source terms per volume (Menter 2003, eqs. 9-10)."""
    ww = jnp.maximum(w, 1e-14)
    Sk = Pk - b * rho * k * ww
    cross = 2.0 * (1.0 - F1) * rho * SST["sw2"] / ww * jnp.sum(gk * gw, axis=-1)
    Sw = g * rho / jnp.maximum(mut, 1e-30) * Pk - b * rho * ww * ww + cross
    return Sk, Sw
