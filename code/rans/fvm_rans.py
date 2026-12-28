"""Milestone 1: 2D compressible RANS + k-omega SST (Menter 2003) on the
unstructured-triangle FVM of `fvm2d_unstr.py`.

Case: flat plate, chord 1, Re_L = rho U L / mu = 1e5 (near-unit-Re scaling),
M = 0.5, adiabatic no-slip wall, slip top, uniform inlet, zero-gradient outlet.

  U = (rho, rho u, rho v, E, rho k, rho omega)     6 fields
  convective : central + scalar dissipation, same as the Euler kernels
  viscous    : face-normal gradients from the cell WLSQ gradients with the
               deferred correction (exact for a linear field), no-slip wall
               handled with the one-sided (wall-value) form
  turbulence : production (limited at 10 beta* rho k omega), destruction,
               cross diffusion, F1/F2 blending, low-Re omega wall condition
               omega_w = 6 nu/(beta1 d1^2), k_w = 0
  limiter    : Barth-Jespersen applied *componentwise* to all 6 fields
               (F.kink_fields is already component generic)

Wall treatment choice: low-Re (integration to the wall) rather than a wall
function.  It is the only one that is stable with the present explicit LTS and
it needs no log-law switch (a y+-insensitive wall treatment is the next step;
measured y+ is reported so the validity range is visible).

  python3 fvm_rans.py --n 32 16 --cfl 0.4 --steps 4000
"""
import argparse
import json
import resource
import time

import numpy as np

import jax
import jax.numpy as jnp

import fvm2d_unstr as F

GAMMA = F.GAMMA
R_GAS = 1.0
NC = 6


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ===========================================================================
# 1. mesh: structured triangles, stretched in y, contract of fvm2d_unstr.M
# ===========================================================================
def plate_mesh(nx=32, ny=16, L=1.0, H=0.25, stretch=4.0):
    """CCW triangles, WLSQ gradient weights and ghost slots, same keys as
    fvm2d_unstr.make_mesh."""
    j = np.arange(ny + 1) / ny
    y = H * np.sinh(stretch * j) / np.sinh(stretch)
    x = np.linspace(0.0, L, nx + 1)
    X, Y = np.meshgrid(x, y)
    nodes = np.stack([X.ravel(), Y.ravel()], 1)
    idx = lambda i, jj: jj * (nx + 1) + i
    tri = []
    for jj in range(ny):
        for i in range(nx):
            a, b = idx(i, jj), idx(i + 1, jj)
            c, d = idx(i + 1, jj + 1), idx(i, jj + 1)
            tri.append([a, b, c])
            tri.append([a, c, d])
    tri = np.asarray(tri, np.int64)
    p0, p1, p2 = nodes[tri[:, 0]], nodes[tri[:, 1]], nodes[tri[:, 2]]
    ar = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    neg = np.nonzero(ar < 0)[0]
    tri[neg] = tri[neg][:, [0, 2, 1]]
    nc = len(tri)
    vol = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                       - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    xc = (p0 + p1 + p2) / 3.0

    edict, eor = {}, {}
    for t in range(nc):
        a, b, c = (int(tri[t, 0]), int(tri[t, 1]), int(tri[t, 2]))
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
    v0 = np.array([nodes[eor[k][0]] for k in keys])
    v1 = np.array([nodes[eor[k][1]] for k in keys])
    edge = v1 - v0
    elen = np.hypot(edge[:, 0], edge[:, 1])
    fn = np.stack([edge[:, 1], -edge[:, 0]], axis=1) / elen[:, None]
    fx = 0.5 * (v0 + v1)

    is_bnd = nbr < 0
    tol = 1e-12
    bwall = is_bnd & (np.abs(v0[:, 1]) < tol) & (np.abs(v1[:, 1]) < tol)
    btop = is_bnd & (np.abs(v0[:, 1] - H) < tol) & (np.abs(v1[:, 1] - H) < tol)
    binl = is_bnd & (np.abs(v0[:, 0]) < tol) & (np.abs(v1[:, 0]) < tol)
    bout = is_bnd & (np.abs(v0[:, 0] - L) < tol) & (np.abs(v1[:, 0] - L) < tol)
    if int(bwall.sum() + btop.sum() + binl.sum() + bout.sum()) != int(is_bnd.sum()):
        raise RuntimeError("boundary classification failed")

    bidx = np.nonzero(is_bnd)[0]
    ghost_of_face = np.full(nf, -1, np.int64)
    ghost_of_face[bidx] = nc + np.arange(bidx.size)
    nbr_g = nbr.copy()
    nbr_g[bidx] = ghost_of_face[bidx]
    nb = bidx.size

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

    allnodes = np.concatenate([xc, fx[bidx]])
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
    dw = xc[:, 1].copy()                       # exact: wall = the whole y=0 line
    ang = []
    for t in range(nc):
        v = nodes[tri[t]]
        e = np.stack([v[1] - v[0], v[2] - v[1], v[0] - v[2]])
        for i in range(3):
            a1, a2 = e[i], -e[(i + 1) % 3]
            cs = np.dot(a1, a2) / (np.linalg.norm(a1) * np.linalg.norm(a2))
            ang.append(np.degrees(np.arccos(np.clip(cs, -1.0, 1.0))))
    return dict(nodes=nodes, tri=tri, nc=nc, nf=nf, own=own, nbr=nbr,
                nbr_g=nbr_g, fn=fn, fx=fx, fa=elen, vol=vol, xc=xc,
                is_bnd=is_bnd, bwall=bwall, btop=btop, binl=binl, bout=bout,
                bidx=bidx, nb=nb, tab=tab, gmask=gmask, dvec=dvec, cvec=cvec,
                rvL=rvL, rvR=rvR, dw=dw, ang=np.asarray(ang),
                nonorth=nonorth, K=K, L=L, H=H)


def stretch_for_y1(ny, H, y1):
    """Sinh stretching parameter a with H*sinh(a/ny)/sinh(a) = y1 (bisection)."""
    f = lambda a: H * np.sinh(a / ny) / np.sinh(a) - y1
    lo, hi = 1e-6, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def y1_from_yplus(yplus, mu, u_ref, L=1.0, rho=1.0):
    """First cell height for a target y+ on a flat plate, from the Blasius
    correlation c_f = 0.0576 Re_L^{-1/5} (an estimate: the measured u_tau is
    reported in the diagnostics, so the achieved y+ is honest, not assumed)."""
    cf = 0.0576 * max(rho * u_ref * L / mu, 1.0) ** -0.2
    u_tau = u_ref * np.sqrt(0.5 * cf)
    return yplus * mu / (rho * u_tau)


def pack6(M, mu=5e-6, u_in=0.5, T_in=1.0, k_in=1e-4, w_in=10.0, w_floor=None):
    J = {}
    for k in ("own", "nbr", "nbr_g", "tab", "bidx"):
        J[k] = jnp.asarray(np.asarray(M[k], dtype=np.int32))
    for k in ("fn", "fa", "rvL", "rvR", "cvec", "gmask", "dvec", "vol", "dw"):
        J[k] = jnp.asarray(np.asarray(M[k], dtype=np.float64))
    for k in ("is_bnd", "bwall", "btop", "binl", "bout"):
        J[k] = jnp.asarray(M[k])
    J["bwall_b"] = jnp.asarray(M["bwall"][M["bidx"]])
    J["btop_b"] = jnp.asarray(M["btop"][M["bidx"]])
    J["binl_b"] = jnp.asarray(M["binl"][M["bidx"]])
    J["bout_b"] = jnp.asarray(M["bout"][M["bidx"]])
    J["bn"] = jnp.asarray(M["fn"][M["bidx"]])
    J["bown"] = jnp.asarray(M["own"][M["bidx"]].astype(np.int32))
    wm = np.ones((M["nc"], NC))
    wm[M["own"][M["bwall"]], :] = 0.0         # no reconstruction at the wall
    J["phimask"] = jnp.asarray(wm)
    J["nc"] = M["nc"]
    J["nb"] = M["nb"]
    J["K"] = M["K"]
    J["mu"] = float(mu)
    rho_in = 1.0
    p_in = rho_in * T_in
    J["Uin"] = jnp.asarray([rho_in, rho_in * u_in, 0.0,
                            p_in / (GAMMA - 1.0) + 0.5 * rho_in * u_in ** 2,
                            rho_in * k_in, rho_in * w_in])
    J["u_in"] = float(u_in)
    J["T_in"] = float(T_in)
    J["w_floor"] = float(1e-6 * w_in if w_floor is None else w_floor)
    return J


def omega_wall(mu, rho, k, d1, model="lowre"):
    """Specific omega at the wall face.

    lowre : 6 nu/(beta1 d1^2)                     -- y+ ~ 1 only
    auto  : sqrt(w_vis^2 + w_log^2),  w_log = sqrt(k)/(beta*^(1/4) kappa d1)
            Menter's automatic near-wall treatment with u_tau = sqrt(k sqrt(beta*)),
            i.e. a y+-insensitive blend: it reduces to `lowre` as k -> 0 and to the
            log-law value where the first cell sits in the log layer.  `model` is a
            Python string, so the branch is resolved at trace time."""
    d1 = jnp.maximum(d1, 1e-12)
    wvis = 6.0 * mu / (rho * F.SST["b1"] * d1 * d1)
    if model != "auto":
        return wvis
    wlog = jnp.sqrt(jnp.maximum(k, 0.0)) / (F.SST["bs"] ** 0.25 * F.SST["kap"] * d1)
    return jnp.sqrt(wvis * wvis + wlog * wlog)


def w_wall(J, rho, k):
    """Wall omega for the wall faces of this mesh (used by ghosts6)."""
    d1 = jnp.abs(J["rvL"][J["bidx"], 0] * J["bn"][:, 0]
                 + J["rvL"][J["bidx"], 1] * J["bn"][:, 1])
    return omega_wall(J["mu"], rho, k, d1, J.get("wall_model", "lowre"))


def ghosts6(U, J):
    """wall: no-slip + adiabatic + k=0 + omega Dirichlet (low-Re)
       top : slip (reflected normal velocity), zero normal gradient on k, omega
       inlet: fixed state;  outlet: zero gradient"""
    Uw = U[J["bown"]]
    rho = Uw[:, 0]
    mx, my = Uw[:, 1], Uw[:, 2]
    nx, ny = J["bn"][:, 0], J["bn"][:, 1]
    mn = mx * nx + my * ny
    uw = mx - 2.0 * mn * nx
    vw = my - 2.0 * mn * ny
    E = Uw[:, 3]
    k = Uw[:, 4]
    w = Uw[:, 5]
    d1 = jnp.abs(J["rvL"][J["bidx"], 0] * nx + J["rvL"][J["bidx"], 1] * ny)
    d1 = jnp.maximum(d1, 1e-12)
    ww = omega_wall(J["mu"], rho, k / rho, d1, J.get("wall_model", "lowre"))
    Uwall = jnp.stack([rho, uw, vw, E, -k, 2.0 * ww - w], axis=1)
    Utop = jnp.stack([rho, uw, vw, E, k, w], axis=1)
    Ug = jnp.where(J["bwall_b"][:, None], Uwall,
                   jnp.where(J["btop_b"][:, None], Utop,
                             jnp.where(J["binl_b"][:, None], J["Uin"], Uw)))
    return Ug


def flux6(U, n):
    rho, u, v, p, T, k, w = F.prim6(U)
    E = U[..., 3]
    un = u * n[..., 0] + v * n[..., 1]
    return jnp.stack([rho * un,
                      rho * u * un + p * n[..., 0],
                      rho * v * un + p * n[..., 1],
                      un * (E + p),
                      rho * k * un,
                      rho * w * un], axis=-1)


def limiter6(Uext, J, lim, ov=None, dphi=None):
    g = F.gradient(Uext, J)
    phi_bj, phi_g, dlt, G, phi_sm, phi_vl = F.kink_fields(Uext, J, g)
    phi = F._pick_phi(lim, phi_bj, phi_g, phi_sm, phi_vl, NC)
    phi = phi * J["phimask"]
    phi = F._apply_ov(phi, dlt, G, ov)
    if dphi is not None:
        phi = phi + dphi
    return g, phi


def gradient_faces(gl, gr, pl, pr, dx):
    """Face gradient: average + deferred correction, exact for a linear field.
    Setting gr = gl and dx = rvL gives the one-sided (wall value) form."""
    gb = 0.5 * (gl + gr)
    comp = (pr - pl) - jnp.sum(gb * dx, axis=1)
    return gb + comp[:, None] * dx / jnp.maximum(
        jnp.sum(dx * dx, axis=1), 1e-30)[:, None]


def face_flux(U, J, lim="bj", ov=None, dphi=None):
    """Total (convective + viscous) numerical flux for every face."""
    Uext = jnp.concatenate([U, ghosts6(U, J)], axis=0)
    g, phi = limiter6(Uext, J, lim, ov, dphi)
    ge = jnp.concatenate([g, jnp.zeros((J["nb"], 2, NC))], axis=0)
    pe = jnp.concatenate([phi, jnp.zeros((J["nb"], NC))], axis=0)
    own, nbrg = J["own"], J["nbr_g"]
    UL = Uext[own] + pe[own] * jnp.einsum("fxc,fx->fc", ge[own], J["rvL"])
    UR = Uext[nbrg] + pe[nbrg] * jnp.einsum("fxc,fx->fc", ge[nbrg], J["rvR"])
    nrm = J["fn"]
    lam = jnp.maximum(jnp.abs(UL[:, 1] / UL[:, 0] * nrm[:, 0]
                              + UL[:, 2] / UL[:, 0] * nrm[:, 1])
                      + jnp.sqrt(GAMMA * F.prim6(UL)[3] / UL[:, 0]), 1e-6)
    Fc = 0.5 * (flux6(UL, nrm) + flux6(UR, nrm)) - 0.5 * lam[:, None] * (UR - UL)
    pb = 0.5 * (F.prim6(UL)[3] + F.prim6(UR)[3])
    z = jnp.zeros_like(pb)
    Fw = jnp.stack([z, pb * nrm[:, 0], pb * nrm[:, 1], z, z, z], axis=1)
    Fc = jnp.where(J["bwall"][:, None], Fw, Fc)

    rho, u, v, p, T, k, w = F.prim6(U)
    grho = g[:, :, 0]
    gu = (g[:, :, 1] - u[:, None] * grho) / rho[:, None]
    gv = (g[:, :, 2] - v[:, None] * grho) / rho[:, None]
    gT = (g[:, :, 3] - T[:, None] * grho) / rho[:, None]   # p = rho T
    gk = (g[:, :, 4] - k[:, None] * grho) / rho[:, None]
    gw = (g[:, :, 5] - w[:, None] * grho) / rho[:, None]
    S2 = F.strain_rate_sq(gu, gv)
    F1, F2, mut, b, gg, sk, sw, cdk = F.sst_blend(
        rho, J["mu"], k, w, J["dw"], S2, gk, gw)
    wall = J["bwall"]
    zw = jnp.zeros_like(u[own])
    dw1 = jnp.abs(J["rvL"][:, 0] * nrm[:, 0] + J["rvL"][:, 1] * nrm[:, 1])
    w_wall_f = omega_wall(J["mu"], rho[own], k[own], dw1,
                          J.get("wall_model", "lowre"))
    uf = jnp.where(wall, 0.5 * u[own], 0.5 * (u[own] + u[nbrg]))
    vf = jnp.where(wall, 0.5 * v[own], 0.5 * (v[own] + v[nbrg]))
    Tf = 0.5 * (T[own] + T[nbrg])
    kf = 0.5 * (k[own] + k[nbrg])
    wf = jnp.where(wall, 0.5 * (w[own] + (2.0 * w_wall_f - w[own])),
                   0.5 * (w[own] + w[nbrg]))
    dxw = J["rvL"]
    guf = gradient_faces(gu[own], jnp.where(wall[:, None], gu[own], gu[nbrg]),
                         u[own], jnp.where(wall, zw, u[nbrg]), dxw)
    gvf = gradient_faces(gv[own], jnp.where(wall[:, None], gv[own], gv[nbrg]),
                         v[own], jnp.where(wall, zw, v[nbrg]), dxw)
    gTf = gradient_faces(gT[own], jnp.where(wall[:, None], gT[own], gT[nbrg]),
                         T[own], jnp.where(wall, T[own], T[nbrg]), dxw)
    gkf = gradient_faces(gk[own], jnp.where(wall[:, None], gk[own], gk[nbrg]),
                         k[own], jnp.where(wall, zw, k[nbrg]), dxw)
    gwf = gradient_faces(gw[own], jnp.where(wall[:, None], gw[own], gw[nbrg]),
                         w[own], jnp.where(wall, 2.0 * w_wall_f - w[own],
                                           w[nbrg]), dxw)
    mutf = jnp.where(wall, 0.5 * mut[own], 0.5 * (mut[own] + mut[nbrg]))
    mu_e = J["mu"] + mutf
    kth = GAMMA / (GAMMA - 1.0) * (J["mu"] / F.PR_LAM + mutf / F.PR_TURB)
    skf = jnp.where(wall, J["mu"] + sk[own] * mut[own],
                    J["mu"] + 0.5 * (sk[own] * mut[own] + sk[nbrg] * mut[nbrg]))
    swf = jnp.where(wall, J["mu"] + sw[own] * mut[own],
                    J["mu"] + 0.5 * (sw[own] * mut[own] + sw[nbrg] * mut[nbrg]))
    Fv = F.visc_flux(uf, vf, Tf, kf, wf, guf, gvf, gTf, gkf, gwf, nrm,
                     mu_e, kth, skf, swf)
    visc = (~J["is_bnd"]) | wall
    return Fc + jnp.where(visc[:, None], Fv, 0.0)


def residual_rans(U, J, lim="bj", ov=None, dphi=None):
    Ftot = face_flux(U, J, lim, ov, dphi)
    R = jnp.zeros((J["nc"], NC)).at[J["own"]].add(Ftot * J["fa"][:, None])
    real = J["nbr"] >= 0
    R = R.at[jnp.where(real, J["nbr"], 0)].add(
        jnp.where(real[:, None], -Ftot * J["fa"][:, None], 0.0))
    R = -R / J["vol"][:, None]
    Uext = jnp.concatenate([U, ghosts6(U, J)], axis=0)
    g, _ = limiter6(Uext, J, lim, ov, dphi)
    rho, u, v, p, T, k, w = F.prim6(U)
    grho = g[:, :, 0]
    gu = (g[:, :, 1] - u[:, None] * grho) / rho[:, None]
    gv = (g[:, :, 2] - v[:, None] * grho) / rho[:, None]
    gk = (g[:, :, 4] - k[:, None] * grho) / rho[:, None]
    gw = (g[:, :, 5] - w[:, None] * grho) / rho[:, None]
    S2 = F.strain_rate_sq(gu, gv)
    F1, F2, mut, b, gg, sk, sw, cdk = F.sst_blend(
        rho, J["mu"], k, w, J["dw"], S2, gk, gw)
    Pk = jnp.minimum(mut * S2, 10.0 * F.SST["bs"] * rho * jnp.maximum(k, 1e-14)
                     * jnp.maximum(w, 1e-14))
    Sk, Sw = F.sst_source(rho, mut, k, w, Pk, gk, gw, b, gg, F1)
    return R.at[:, 4].add(Sk).at[:, 5].add(Sw)


def dt_lts(U, J):
    """Local time step: acoustic/convective + viscous limit."""
    rho, u, v, p, T, k, w = F.prim6(U)
    c = jnp.sqrt(GAMMA * p / rho)
    own, real, nbr = J["own"], J["nbr"] >= 0, J["nbr"]
    un = jnp.abs(u[own] * J["fn"][:, 0] + v[own] * J["fn"][:, 1])
    sp = un + c[own]
    acc = jnp.zeros(J["nc"]).at[own].add(sp * J["fa"])
    acc = acc.at[jnp.where(real, nbr, 0)].add(
        jnp.where(real, sp * J["fa"], 0.0))
    nut = jnp.minimum(50.0 * J["mu"] / rho, 1e3 * J["mu"])
    nuf = (J["mu"] + nut) / rho
    dn = jnp.maximum(jnp.abs(J["rvL"][:, 0] * J["fn"][:, 0]
                             + J["rvL"][:, 1] * J["fn"][:, 1]), 1e-12)
    av = jnp.zeros(J["nc"]).at[own].add(nuf[own] * J["fa"] / dn)
    nb_safe = jnp.where(real, nbr, 0)
    av = av.at[nb_safe].add(jnp.where(real, nuf[nb_safe] * J["fa"] / dn, 0.0))
    return J["vol"] / (acc + 2.0 * av + 1e-30)


# ===========================================================================
# 2. driver
# ===========================================================================
def enforce(U, J):
    """Positivity projection used after every RK stage (only the guard: it does
    not change a physical state)."""
    rho = jnp.maximum(U[:, 0], 1e-8)
    mx, my = U[:, 1], U[:, 2]
    p = (GAMMA - 1.0) * (U[:, 3] - 0.5 * (mx * mx + my * my) / rho)
    p = jnp.maximum(p, 1e-8)
    E = p / (GAMMA - 1.0) + 0.5 * (mx * mx + my * my) / rho
    k = jnp.maximum(U[:, 4], 0.0)
    w = jnp.maximum(U[:, 5], rho * J["w_floor"])
    return jnp.stack([rho, mx, my, E, k, w], axis=-1)


B_MAX = max(F.SST["b1"], F.SST["b2"])


def sink_coef(U):
    """Point-implicit linearisation of the k / omega destruction terms.

    With the conservative unknowns Y_k = rho k and Y_w = rho omega the SST
    sinks are  S_k = -b rho k w = -b w Y_k  and  S_w = -b rho w^2 = -2 b w Y_w,
    so the local (diagonal) coefficients are a_k = b w and a_w = 2 b w.  Using
    the *larger* of the two blended coefficients keeps a monotone and cheap
    bound; the steady state is unchanged (a_w Y_w is added back explicitly)."""
    rho, u, v, p, T, k, w = F.prim6(U)
    w = jnp.maximum(w, 0.0)
    return B_MAX * w, 2.0 * B_MAX * w


def stage(U, R, dt, J):
    """U + dt*R with the k/omega sink treated point-implicitly:
       Y <- Y + dt R / (1 + dt a)   (identical steady state, no floor chatter)."""
    ak, aw = sink_coef(U)
    dt = jnp.asarray(dt).reshape(-1, 1)
    ak = ak[:, None]
    aw = aw[:, None]
    cols = [U[:, i:i + 1] + dt * R[:, i:i + 1] for i in range(4)]
    cols.append(U[:, 4:5] + dt * R[:, 4:5] / (1.0 + dt * ak))
    cols.append(U[:, 5:6] + dt * R[:, 5:6] / (1.0 + dt * aw))
    return enforce(jnp.concatenate(cols, axis=1), J)


def init_state(J, M, w_far=None, k_far=None):
    U = np.tile(np.asarray(J["Uin"]), (M["nc"], 1))
    mu, b1 = J["mu"], F.SST["b1"]
    wwall = 6.0 * mu / (F.SST["b1"] * M["dw"] ** 2)
    if w_far is None:
        w_far = float(U[0, 5] / U[0, 0])
    U[:, 5] = U[:, 0] * np.maximum(w_far, wwall)
    return jnp.asarray(U)


def prim_ok(U):
    rho, u, v, p, T, k, w = F.prim6(np.asarray(U))
    return bool(np.all(np.isfinite(rho)) and np.all(rho > 0) and np.all(p > 0)
                and np.all(k >= -1e-14) and np.all(w > 0))


def diagnostics(U, J, M):
    rho, u, v, p, T, k, w = F.prim6(U)
    mu = J["mu"]
    Uext = jnp.concatenate([U, ghosts6(U, J)], axis=0)
    g = F.gradient(Uext, J)
    gu = (g[:, :, 1] - u[:, None] * g[:, :, 0]) / rho[:, None]
    tau_w = mu * np.asarray(gu[:, 1])
    # wall faces only
    fw = np.asarray(M["bwall"])
    own = np.asarray(M["own"])
    fa = np.asarray(M["fa"])
    nrm = np.asarray(M["fn"])
    pb = np.asarray(p)[own[fw]]
    tau = tau_w[own[fw]]
    nx, ny = nrm[fw, 0], nrm[fw, 1]
    fx_ = pb * nx + tau * ny
    drag = float(np.sum(fx_ * fa[fw]))
    u_tau = float(np.sqrt(np.abs(np.mean(tau)) / np.mean(np.asarray(rho)[own[fw]])))
    y1 = float(np.min(np.asarray(M["dw"])[own[fw]]))
    return dict(mach_max=float(np.max(np.hypot(u, v) / np.sqrt(GAMMA * p / rho))),
                mut_max=float(np.max(np.asarray(_mut(U, J)))),
                k=[float(np.min(k)), float(np.max(k))],
                w=[float(np.min(w)), float(np.max(w))],
                T=[float(np.min(T)), float(np.max(T))],
                drag=drag, u_tau=u_tau, yplus=y1 * u_tau * float(np.mean(rho)) / mu,
                y1=y1)


def _mut(U, J):
    rho, u, v, p, T, k, w = F.prim6(U)
    Uext = jnp.concatenate([U, ghosts6(U, J)], axis=0)
    g = F.gradient(Uext, J)
    grho = g[:, :, 0]
    gu = (g[:, :, 1] - u[:, None] * grho) / rho[:, None]
    gv = (g[:, :, 2] - v[:, None] * grho) / rho[:, None]
    gk = (g[:, :, 4] - k[:, None] * grho) / rho[:, None]
    gw = (g[:, :, 5] - w[:, None] * grho) / rho[:, None]
    S2 = F.strain_rate_sq(gu, gv)
    out = F.sst_blend(rho, J["mu"], k, w, J["dw"], S2, gk, gw)
    return out[2]


def conservation(U, J, M):
    """Exact discrete identity: sum_cells R*vol = -(sum of boundary fluxes),
    because every interior face contributes +F and -F to the same pair.  The
    report quotes |sum R*vol + boundary|/scale, which must be machine zero."""
    Ftot = face_flux(U, J, "bj")
    b = J["bidx"]
    net = np.sum(np.asarray(Ftot[b]) * np.asarray(M["fa"])[b][:, None], axis=0)
    R = np.asarray(residual_rans(U, J, "bj"))
    tot = np.sum(R * np.asarray(M["vol"])[:, None], axis=0)
    scale = max(float(np.sum(np.abs(np.asarray(Ftot[b]))
                             * np.asarray(M["fa"])[b][:, None])), 1e-30)
    # the 4 flow equations have no volumetric source: their global balance must
    # close to machine zero.  k and omega have SST sources, so their identity is
    # sum(R*vol) + boundary = sum(S*vol), reported separately.
    return dict(bnd_flux=[float(v) for v in net], res_sum=[float(v) for v in tot],
                ident_rel_flow=float(np.max(np.abs(tot[:4] + net[:4])) / scale),
                src_k=float(tot[4] + net[4]), src_w=float(tot[5] + net[5]),
                mass_net=float(net[0]), momx_net=float(net[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs=2, default=[32, 16])
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--cfl_v", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--mu", type=float, default=5e-6)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--stretch", type=float, default=4.0)
    ap.add_argument("--yplus", type=float, default=0.0,
                    help="target first-cell y+; overrides --stretch")
    ap.add_argument("--u", type=float, default=0.5)
    ap.add_argument("--H", type=float, default=0.25)
    ap.add_argument("--out", default="ransout")
    args = ap.parse_args()
    import os
    os.makedirs(args.out, exist_ok=True)
    H = args.H
    stretch = args.stretch
    if args.yplus > 0.0:
        y1t = y1_from_yplus(args.yplus, args.mu, args.u)
        stretch = stretch_for_y1(args.n[1], H, y1t)
        print(f"y+ target {args.yplus:g}: y1={y1t:.3e} -> stretch={stretch:.3f}",
              flush=True)
    M = plate_mesh(nx=args.n[0], ny=args.n[1], H=H, stretch=stretch)
    J = pack6(M, mu=args.mu, u_in=args.u)
    fs = dict(ncell=int(M["nc"]), nface=int(M["nf"]), nb=int(M["nb"]),
              nwall=int(M["bwall"].sum()), ang_min=float(M["ang"].min()),
              nonorth_max=float(M["nonorth"].max()),
              vol_ratio=float(M["vol"].max() / M["vol"].min()),
              dw_min=float(M["dw"].min()), stretch=float(stretch),
              w_floor=float(J["w_floor"]))
    print(f"mesh {fs}", flush=True)
    U = init_state(J, M)
    f = jax.jit(lambda q: residual_rans(q, J, "bj"))
    t0 = time.perf_counter()
    R = np.asarray(f(U))
    R0 = float(np.linalg.norm(R))
    print(f"R0 {R0:.4e}  prim_ok {prim_ok(U)}", flush=True)
    hist = []
    dt = jnp.asarray(np.asarray(dt_lts(U, J)) * args.cfl_v)[:, None]
    n_done = 0
    for n in range(args.steps):
        if n % 50 == 0:
            cc = min(args.cfl, 0.15 + (args.cfl - 0.15) * n / 400.0)
            dtv = jnp.asarray(np.asarray(dt_lts(U, J)))
            dt = jnp.minimum(cc * dtv, args.cfl_v * 0.25 * dtv)[:, None]
            rn = float(jnp.linalg.norm(f(U))) / R0
            hist.append((n, rn))
            print(f"  {n:5d}  |R|/|R0|={rn:.4e}  dt_max={float(jnp.max(dt)):.3e}",
                  flush=True)
            if n % 500 == 0:
                dd = diagnostics(U, J, M)
                print(f"      drag={dd['drag']:.4e} y+={dd['yplus']:.2f} "
                      f"mut_max={dd['mut_max']:.3e}", flush=True)
            if rn <= args.tol:
                break
        u1 = stage(U, f(U), dt, J)
        u2 = 0.75 * U + 0.25 * stage(u1, f(u1), dt, J)
        U = enforce((1.0 / 3.0) * U + (2.0 / 3.0) * stage(u2, f(u2), dt, J), J)
        n_done = n + 1
        if n % 100 == 0 and not prim_ok(U):
            print("  !! non-positive state, stopping", flush=True)
            break
    t_solve = time.perf_counter() - t0
    rn = float(jnp.linalg.norm(f(U))) / R0
    print(f"solve {n_done} steps  |R|/|R0|={rn:.4e}  {t_solve:.1f}s  "
          f"{peak_mb():.0f} MB  ok={prim_ok(U)}", flush=True)
    # ---- timing of one residual and one AD row block --------------------
    t0 = time.perf_counter()
    for _ in range(5):
        Rv = f(U).block_until_ready()
    t_res = (time.perf_counter() - t0) / 5.0
    # one AD row = 6 JVPs (one per component of one cell); time a block and
    # extrapolate, the dense Jacobian does not fit at 5k cells
    m = min(64, M["nc"])
    cells = np.arange(m)
    S = np.zeros((m * NC, M["nc"], NC))
    for c in range(NC):
        S[np.arange(m) * NC + c, cells, c] = 1.0
    rows = jax.jit(lambda V: jax.vmap(
        lambda v: jax.jvp(lambda x: residual_rans(x, J, "bj"), (U,), (v,))[1])(
            jnp.asarray(V)))
    t0 = time.perf_counter()
    out = np.asarray(rows(S))
    t_ad = time.perf_counter() - t0
    nrow = NC * M["nc"]
    out = out.reshape(m * NC, nrow)
    diag = diagnostics(U, J, M)
    cons = conservation(U, J, M)
    res = dict(mesh=fs, R0=R0, r_rel=rn, steps=n_done, hist=hist,
               t_solve=t_solve, t_res=t_res, t_jac_full=t_ad,
               t_jvp_us=1e6 * t_ad / (m * NC), nrow=nrow, peak_mb=peak_mb(),
               nnz_per_row=float((np.abs(out) > 1e-13 * np.abs(out).max()).sum()
                                 / (m * NC)),
               t_jac_est_5k=1e6 * t_ad / (m * NC) * 6 * 5000 / 1e6,
               diag=diag, cons=cons, cfl=args.cfl, mu=args.mu)
    with open(os.path.join(args.out, f"rans1k_{M['nc']}.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "hist"},
                     indent=1, default=float), flush=True)
    np.savez_compressed(os.path.join(args.out, f"rans1k_{M['nc']}_U.npz"),
                        U=np.asarray(U))


if __name__ == "__main__":
    main()
