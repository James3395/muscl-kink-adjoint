"""D1' v3: algebraic verification of the two-dimensional kink structure (numpy, small grid, double precision)

C1  GR-type (r-type) isolated r=0 kink (irregular quadrilateral grid): A+-A- has rank 1, exact (B.1) form
C2  BJ-type (min/max) clip kink: rank 1, but delta_eff is not universal
C3  value-type (pole) kink: correct triple (Xi, grad(Delta), 0.5*[[psi]]);
    the v2.3 form (Phi=dR/dpsi, grad r, [[psi']]) fails at poles (Phi=0)
C4  two faces kinking at once -> rank 2 (needs 2 parameters, codimension 2)
C5  negative-weight interpolation: rank is still 1; |Phi|/|d| is amplified and face values leave [U_P,U_N]
C6  isolation census: Cartesian vs irregular (skew) grid vs 1D
C7  eta = ||V^T A^{-1} U|| grows with the number of events
"""
import json
import numpy as np

# ---------------------------------------------------------------- limiters
def psi(name, r):
    r = np.asarray(r, dtype=float)
    if name == "minmod":
        return np.where(r <= 0.0, 0.0, np.where(r < 1.0, r, 1.0))
    if name == "vanLeer":
        return np.where(r <= 0.0, 0.0, 2.0 * r / (1.0 + r))
    raise ValueError(name)


def dpsi(name, r, side=0, tol=1e-9):
    s = 1 if side == 0 else side
    if r != r:
        return 0.0
    if abs(r) < tol:
        r = 0.0
    if abs(r - 1.0) < tol:
        r = 1.0
    if name == "minmod":
        if r == 0.0:
            return 0.0 if s < 0 else 1.0
        if r == 1.0:
            return 1.0 if s < 0 else 0.0
        if r < 0.0 or r > 1.0:
            return 0.0
        return 1.0
    if name == "vanLeer":
        if r < 0.0:
            return 0.0
        if r == 0.0:
            return 0.0 if s < 0 else 2.0
        return 2.0 / (1.0 + r) ** 2
    raise ValueError(name)


# ---------------------------------------------------------------- meshes
class BaseMesh:
    def __init__(self, ax=1.0, ay=0.35, c=0.4):
        self.ax, self.ay, self.c = ax, ay, c

    def finish(self):
        self.ifaces = [i for i, f in enumerate(self.faces) if f["kind"] == "int"]
        N = self.N
        self.K = np.zeros((2, N, N))
        self.dGdth = np.zeros((2, N))
        for f in self.faces:
            P, Nn, S = f["P"], f["Nn"], f["S"]
            if Nn >= 0:
                for k in (0, 1):
                    a = 0.5 * S[k] / self.Vol[P]
                    b = 0.5 * S[k] / self.Vol[Nn]
                    self.K[k, P, P] += a
                    self.K[k, P, Nn] += a
                    self.K[k, Nn, Nn] -= b
                    self.K[k, Nn, P] -= b
            elif f["kind"] == "bc_w":
                self.dGdth[0, P] += S[0] / self.Vol[P]
                self.dGdth[1, P] += S[1] / self.Vol[P]
            else:
                for k in (0, 1):
                    self.K[k, P, P] += S[k] / self.Vol[P]

    def grad(self, U):
        return np.stack([self.K[0] @ U, self.K[1] @ U], axis=1)

    def kap(self, S):
        return self.ax * S[0] + self.ay * S[1]


class Mesh2D(BaseMesh):
    """Cartesian rectangular grid"""
    def __init__(self, Nx, Ny, Lx=1.0, Ly=1.0, **kw):
        super().__init__(**kw)
        self.Nx, self.Ny, self.N = Nx, Ny, Nx * Ny
        self.hx, self.hy = Lx / Nx, Ly / Ny
        self.Vol = np.full(self.N, self.hx * self.hy)
        self.xc = np.zeros((self.N, 2))
        for iy in range(Ny):
            for ix in range(Nx):
                self.xc[iy * Nx + ix] = ((ix + 0.5) * self.hx, (iy + 0.5) * self.hy)
        self.faces = []
        for iy in range(Ny):
            for k in range(Nx + 1):
                p = iy * Nx
                c_ = np.array([k * self.hx, (iy + 0.5) * self.hy])
                if k == 0:
                    self.faces.append(dict(P=p, Nn=-1, S=np.array([-self.hy, 0.0]),
                                           c=c_, kind="bc_w"))
                elif k == Nx:
                    self.faces.append(dict(P=p + Nx - 1, Nn=-1,
                                           S=np.array([self.hy, 0.0]), c=c_, kind="bc_e"))
                else:
                    self.faces.append(dict(P=p + k - 1, Nn=p + k,
                                           S=np.array([self.hy, 0.0]), c=c_, kind="int"))
        for ix in range(Nx):
            for m in range(Ny + 1):
                c_ = np.array([(ix + 0.5) * self.hx, m * self.hy])
                if m == 0:
                    self.faces.append(dict(P=ix, Nn=-1, S=np.array([0.0, -self.hx]),
                                           c=c_, kind="bc_s"))
                elif m == Ny:
                    self.faces.append(dict(P=(Ny - 1) * Nx + ix, Nn=-1,
                                           S=np.array([0.0, self.hx]), c=c_, kind="bc_n"))
                else:
                    self.faces.append(dict(P=(m - 1) * Nx + ix, Nn=m * Nx + ix,
                                           S=np.array([0.0, self.hx]), c=c_, kind="int"))
        self.finish()


class SkewMesh(BaseMesh):
    """Regular quadrilateral grid deformed by a smooth map (for a>0, d is no longer axis-aligned)"""
    def __init__(self, Nx, Ny, amp=0.13, **kw):
        super().__init__(**kw)
        self.Nx, self.Ny, self.N = Nx, Ny, Nx * Ny
        nd = {}
        for j in range(Ny + 1):
            for i in range(Nx + 1):
                x0, y0 = i / Nx, j / Ny
                dx = amp * np.sin(2 * np.pi * y0) * (0.0 if i in (0, Nx) else 1.0)
                dy = amp * np.sin(2 * np.pi * x0) * (0.0 if j in (0, Ny) else 1.0)
                nd[(i, j)] = np.array([x0 + dx, y0 + dy])
        self.Vol = np.zeros(self.N)
        self.xc = np.zeros((self.N, 2))
        for j in range(Ny):
            for i in range(Nx):
                c = (j * Nx + i)
                quad = [nd[(i, j)], nd[(i + 1, j)], nd[(i + 1, j + 1)], nd[(i, j + 1)]]
                self.xc[c] = np.mean(quad, axis=0)
                ar = 0.0
                for k in range(4):
                    x1, y1 = quad[k]
                    x2, y2 = quad[(k + 1) % 4]
                    ar += x1 * y2 - x2 * y1
                self.Vol[c] = 0.5 * ar
        self.faces = []

        def mkface(P, Nn, n1, n2, kind):
            edge = n2 - n1
            S = np.array([edge[1], -edge[0]])
            ctr = 0.5 * (n1 + n2)
            if Nn >= 0:
                if S @ (self.xc[Nn] - self.xc[P]) < 0:
                    S = -S
            else:
                if S @ (ctr - self.xc[P]) < 0:
                    S = -S
            self.faces.append(dict(P=P, Nn=Nn, S=S, c=ctr, kind=kind))

        for j in range(Ny):
            for i in range(Nx + 1):
                n1, n2 = nd[(i, j)], nd[(i, j + 1)]
                if i == 0:
                    mkface(j * Nx, -1, n1, n2, "bc_w")
                elif i == Nx:
                    mkface(j * Nx + Nx - 1, -1, n1, n2, "bc_e")
                else:
                    mkface(j * Nx + i - 1, j * Nx + i, n1, n2, "int")
        for i in range(Nx):
            for j in range(Ny + 1):
                n1, n2 = nd[(i, j)], nd[(i + 1, j)]
                if j == 0:
                    mkface(i, -1, n1, n2, "bc_s")
                elif j == Ny:
                    mkface((Ny - 1) * Nx + i, -1, n1, n2, "bc_n")
                else:
                    mkface((j - 1) * Nx + i, j * Nx + i, n1, n2, "int")
        self.finish()


# ---------------------------------------------------------------- face data
def gr_faces(mesh, U, eps=1e-12):
    out = []
    G = mesh.grad(U)
    N = mesh.N
    for i in mesh.ifaces:
        f = mesh.faces[i]
        P, Nn, S = f["P"], f["Nn"], f["S"]
        d = mesh.xc[Nn] - mesh.xc[P]
        De = U[Nn] - U[P]
        Gd = G[P] @ d
        kap = mesh.kap(S)
        Xi = np.zeros(N)
        Xi[P] -= kap / mesh.Vol[P]
        Xi[Nn] += kap / mesh.Vol[Nn]
        eP = np.zeros(N)
        eP[P] = 1.0
        eN = np.zeros(N)
        eN[Nn] = 1.0
        dKG = d @ np.stack([mesh.K[0][P], mesh.K[1][P]])
        if abs(De) < eps:
            out.append(dict(fi=i, P=P, Nn=Nn, De=De, Gd=Gd, r=np.sign(Gd) * np.inf,
                            g=np.zeros(N), beta=0.0, Phi=np.zeros(N),
                            Xi=Xi, d=d, pole=True, eP=eP, eN=eN))
        else:
            r = 2.0 * Gd / De - 1.0
            g = (2.0 * dKG * De - 2.0 * Gd * (eN - eP)) / De ** 2
            beta = 2.0 * (d @ mesh.dGdth[:, P]) / De
            out.append(dict(fi=i, P=P, Nn=Nn, De=De, Gd=Gd, r=r, g=g, beta=beta,
                            Phi=0.5 * De * Xi, Xi=Xi, d=d, pole=False,
                            eP=eP, eN=eN))
    return out, G


def assemble_gr(mesh, U, theta, lim, sides=None, alpha=1.0):
    sides = sides or {}
    q, G = gr_faces(mesh, U)
    N = mesh.N
    A = np.diag(np.full(N, mesh.c))
    R = mesh.c * U.copy()
    b = np.zeros(N)
    for f in mesh.faces:
        if f["Nn"] >= 0:
            continue
        P = f["P"]
        kap = mesh.kap(f["S"])
        Xi = np.zeros(N)
        Xi[P] -= kap / mesh.Vol[P]
        if f["kind"] == "bc_w":
            R += Xi * theta
            b += -Xi
        else:
            R += Xi * U[P]
            row = np.zeros(N)
            row[P] = 1.0
            A += np.outer(Xi, row)
    for it in q:
        P, Nn = it["P"], it["Nn"]
        side = sides.get(it["fi"], 0)
        if it["pole"]:
            sgn = 1.0 if it["Gd"] >= 0 else -1.0
            rv = sgn * (1.0 if side >= 0 else -1.0) * np.inf
            pv = float(psi(lim, rv))
            dp = 0.0
        else:
            pv = float(psi(lim, it["r"]))
            dp = dpsi(lim, float(it["r"]), side)
        row = (alpha * it["eP"] + (1.0 - alpha) * it["eN"]
               + 0.5 * alpha * pv * (it["eN"] - it["eP"])
               + 0.5 * alpha * it["De"] * dp * it["g"])
        A += np.outer(it["Xi"], row)
        R += it["Xi"] * (alpha * U[P] + (1.0 - alpha) * U[Nn]
                         + 0.5 * alpha * pv * it["De"])
        b += it["Xi"] * (0.5 * alpha * it["De"] * dp * it["beta"])
    return R, A, b, q


def dJ(A, b, cvec):
    return -cvec @ np.linalg.solve(A, b)


def rank_of(M, tol=1e-9):
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > tol * max(1.0, s[0]))), s


def lin_functional(mesh, fi):
    """L_f(U) = 2 d.G_P(U) - (U_N - U_P);  r_f = 0 <=> L_f(U)=0"""
    f = mesh.faces[fi]
    P, Nn = f["P"], f["Nn"]
    L = 2.0 * (mesh.xc[Nn] - mesh.xc[P]) @ np.stack([mesh.K[0][P], mesh.K[1][P]])
    eP = np.zeros(mesh.N)
    eP[P] = 1.0
    eN = np.zeros(mesh.N)
    eN[Nn] = 1.0
    return L - (eN - eP)


def kink_state(mesh, U0, fi, cell, target=0.0):
    """Solve L_f = 0 along U0 + t e_cell (target is used for non-zero kinks of r)."""
    L = lin_functional(mesh, fi)
    E = np.zeros(mesh.N)
    E[cell] = 1.0
    if abs(L @ E) < 1e-10:
        return None
    return U0 - (L @ U0) / (L @ E) * E


def separation(mesh, U, fi):
    q, _ = gr_faces(mesh, U)
    sp = []
    for it in q:
        if it["fi"] == fi:
            continue
        if it["pole"]:
            sp.append(0.0)
        else:
            sp.append(min(abs(it["r"]), abs(it["r"] - 1.0)))
    return min(sp), q


def census(mesh, seeds=120, target_iso=1e-3):
    iso, tot, seps = 0, 0, []
    for s in range(seeds):
        U0 = 1.0 + np.random.default_rng(s).standard_normal(mesh.N)
        for fi in mesh.ifaces:
            for cell in (0, 2, 5, 7, mesh.N - 1):
                if cell in (mesh.faces[fi]["P"], mesh.faces[fi]["Nn"]):
                    continue
                U = kink_state(mesh, U0, fi, cell)
                if U is None:
                    continue
                if abs(U[mesh.faces[fi]["Nn"]] - U[mesh.faces[fi]["P"]]) < 1e-8:
                    continue
                sp, _ = separation(mesh, U, fi)
                tot += 1
                seps.append(sp)
                if sp > target_iso:
                    iso += 1
    return dict(isolated=iso, total=tot, frac_iso=iso / max(1, tot),
                median_minsep=float(np.median(seps)) if seps else None)


def census_1d(N=9, seeds=120):
    iso, tot = 0, 0
    for s in range(seeds):
        U = 1.0 + np.random.default_rng(2000 + s).standard_normal(N)
        i0 = int(np.random.default_rng(s).integers(2, N - 1))
        U[i0] = U[i0 - 1]
        Um, Up = np.roll(U, 1), np.roll(U, -1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (U - Um) / (Up - U)
        tot += 1
        bad = any((not np.isfinite(r[j])) or abs(r[j]) < 1e-9 or abs(r[j] - 1.0) < 1e-9
                  for j in range(N) if j != i0)
        iso += 0 if bad else 1
    return dict(isolated=iso, total=tot, frac_iso=iso / max(1, tot))


def main():
    res = {}
    lim, theta = "minmod", 0.37

    # ---------------- C6 census
    mC = Mesh2D(4, 3)
    mS = SkewMesh(4, 3)
    res["C6_cart"] = census(mC)
    res["C6_skew"] = census(mS)
    res["C6_1d"] = census_1d()

    mesh = mS   # the later verifications use the irregular mesh
    cvec = (1.0 + 0.3 * np.cos(2 * np.pi * mesh.xc[:, 0])
            + 0.2 * np.sin(np.pi * mesh.xc[:, 1]))

    # look for an isolated r=0
    best = None
    for s in range(80):
        U0 = 1.0 + np.random.default_rng(s).standard_normal(mesh.N)
        for fi in mesh.ifaces:
            for cell in (0, 2, 5, 7, mesh.N - 1):
                if cell in (mesh.faces[fi]["P"], mesh.faces[fi]["Nn"]):
                    continue
                U = kink_state(mesh, U0, fi, cell)
                if U is None:
                    continue
                if abs(U[mesh.faces[fi]["Nn"]] - U[mesh.faces[fi]["P"]]) < 1e-4:
                    continue
                sp, _ = separation(mesh, U, fi)
                if best is None or sp > best[0]:
                    best = (sp, U.copy(), fi)
    sep, U, fi = best
    # Jacobian self-check (done on a smooth state far from kinks, otherwise the central FD crosses a kink)
    Us = 1.0 + np.random.default_rng(99).standard_normal(mesh.N)
    ss, _ = separation(mesh, Us, -1)
    R, A, b, qs = assemble_gr(mesh, Us, theta, lim)
    Afd = np.zeros_like(A)
    h = 1e-7
    for j in range(mesh.N):
        Up, Um = Us.copy(), Us.copy()
        Up[j] += h
        Um[j] -= h
        Rp, _, _, _ = assemble_gr(mesh, Up, theta, lim)
        Rm, _, _, _ = assemble_gr(mesh, Um, theta, lim)
        Afd[:, j] = (Rp - Rm) / (2 * h)
    jac_err = float(np.linalg.norm(A - Afd) / np.linalg.norm(A))
    minsep_smooth = ss

    _, Am, bm, q = assemble_gr(mesh, U, theta, lim, sides={fi: -1})
    _, Ap, bp, _ = assemble_gr(mesh, U, theta, lim, sides={fi: +1})
    dA = Ap - Am
    rk, sv = rank_of(dA)
    gm, gp = dJ(Am, bm, cvec), dJ(Ap, bp, cvec)
    it = [z for z in q if z["fi"] == fi][0]
    Ai = np.linalg.inv(Am)
    a_ = (Ai.T @ cvec) @ it["Phi"]
    d_ = it["g"] @ Ai @ it["Phi"]
    rho = it["beta"] - it["g"] @ (Ai @ bm)
    pred = -1.0 * a_ * rho / (1.0 + d_)
    res["C1"] = dict(mesh="skew", minsep=float(sep), jac_fd_relerr=jac_err,
                     condA=float(np.linalg.cond(Am)), rank=rk,
                     sv=[float(x) for x in sv[:4]], r=float(it["r"]),
                     Delta=float(it["De"]), a=float(a_), d=float(d_), rho=float(rho),
                     g_jump=float(gp - gm), pred=float(pred),
                     rel_err=float(abs((gp - gm) - pred) / max(1e-30, abs(gp - gm))))

    # ---------------- C3 pole (value type) on the Cartesian grid
    m2 = mC
    cv2 = (1.0 + 0.3 * np.cos(2 * np.pi * m2.xc[:, 0])
           + 0.2 * np.sin(np.pi * m2.xc[:, 1]))
    U0 = 1.0 + np.random.default_rng(7).standard_normal(m2.N)
    fi3 = m2.ifaces[5]
    f3 = m2.faces[fi3]
    U3 = U0.copy()
    U3[f3["Nn"]] = U3[f3["P"]]
    _, Am3, bm3, q3 = assemble_gr(m2, U3, theta, lim, sides={fi3: -1})
    _, Ap3, bp3, _ = assemble_gr(m2, U3, theta, lim, sides={fi3: +1})
    dA3 = Ap3 - Am3
    rk3, sv3 = rank_of(dA3)
    it3 = [z for z in q3 if z["fi"] == fi3][0]
    gp3, gm3 = dJ(Ap3, bp3, cv2), dJ(Am3, bm3, cv2)
    A3 = np.linalg.inv(Am3)
    e3 = it3["eN"] - it3["eP"]
    delta3 = 0.5
    a3 = (A3.T @ cv2) @ it3["Xi"]
    d3 = e3 @ A3 @ it3["Xi"]
    rho3 = -(e3 @ (A3 @ bm3))
    pred3 = -delta3 * a3 * rho3 / (1.0 + delta3 * d3)
    res["C3_pole"] = dict(mesh="cart", rank=rk3, sv=[float(x) for x in sv3[:4]],
                          delta=delta3, a=float(a3), d=float(d3), rho=float(rho3),
                          g_jump=float(gp3 - gm3), pred=float(pred3),
                          rel_err=float(abs((gp3 - gm3) - pred3) / max(1e-30, abs(gp3 - gm3))),
                          naive_Phi_norm=float(np.linalg.norm(it3["Phi"])),
                          dA_norm=float(np.linalg.norm(dA3)))

    # ---------------- C4 two isolated events -> rank 2
    sol = None
    for ia in range(len(mesh.ifaces)):
        for ib in range(ia + 1, len(mesh.ifaces)):
            fiA_, fiB_ = mesh.ifaces[ia], mesh.ifaces[ib]
            LA_, LB_ = lin_functional(mesh, fiA_), lin_functional(mesh, fiB_)
            for c1 in range(mesh.N):
                for c2 in range(c1 + 1, mesh.N):
                    E1 = np.zeros(mesh.N)
                    E1[c1] = 1.0
                    E2 = np.zeros(mesh.N)
                    E2[c2] = 1.0
                    M2 = np.array([[LA_ @ E1, LA_ @ E2], [LB_ @ E1, LB_ @ E2]])
                    if abs(np.linalg.det(M2)) > 1e-3:
                        sol = (fiA_, fiB_, LA_, LB_, E1, E2, M2)
                        break
                if sol:
                    break
            if sol:
                break
    fiA, fiB, LA, LB, E1, E2, M2 = sol
    U4 = U.copy()
    sol = None
    for c1 in range(mesh.N):
        for c2 in range(c1 + 1, mesh.N):
            E1 = np.zeros(mesh.N)
            E1[c1] = 1.0
            E2 = np.zeros(mesh.N)
            E2[c2] = 1.0
            M2 = np.array([[LA @ E1, LA @ E2], [LB @ E1, LB @ E2]])
            if abs(np.linalg.det(M2)) > 1e-6:
                sol = (E1, E2, M2)
                break
        if sol:
            break
    E1, E2, M2 = sol
    t = np.linalg.solve(M2, -np.array([LA @ U4, LB @ U4]))
    U4 = U4 + t[0] * E1 + t[1] * E2
    _, Am4, bm4, q4 = assemble_gr(mesh, U4, theta, lim, sides={fiA: -1, fiB: -1})
    _, Ap4, bp4, _ = assemble_gr(mesh, U4, theta, lim, sides={fiA: +1, fiB: +1})
    rk4, sv4 = rank_of(Ap4 - Am4)
    rA = [z for z in q4 if z["fi"] == fiA][0]
    rB = [z for z in q4 if z["fi"] == fiB][0]
    # rank of each event on its own
    _, AoA, _, _ = assemble_gr(mesh, U4, theta, lim, sides={fiA: -1})
    _, AbA, _, _ = assemble_gr(mesh, U4, theta, lim, sides={fiA: +1})
    _, AoB, _, _ = assemble_gr(mesh, U4, theta, lim, sides={fiB: -1})
    _, AbB, _, _ = assemble_gr(mesh, U4, theta, lim, sides={fiB: +1})
    res["C4_two_events"] = dict(rank_all=rk4, sv=[float(x) for x in sv4[:4]],
                                rank_A=rank_of(AbA - AoA)[0],
                                rank_B=rank_of(AbB - AoB)[0],
                                rA=float(rA["r"]), rB=float(rB["r"]))

    # ---------------- C5 negative weights
    _, A1, b1, q1 = assemble_gr(mesh, U, theta, lim, sides={fi: -1}, alpha=1.0)
    _, A2m, b2m, q2 = assemble_gr(mesh, U, theta, lim, sides={fi: -1}, alpha=1.6)
    _, A2p, b2p, _ = assemble_gr(mesh, U, theta, lim, sides={fi: +1}, alpha=1.6)
    rk5, sv5 = rank_of(A2p - A2m)
    it2 = [z for z in q2 if z["fi"] == fi][0]
    A2i = np.linalg.inv(A2m)
    d_ng = it2["g"] @ A2i @ it2["Phi"]
    outs = []
    for z in q2:
        if z["pole"]:
            continue
        pv = float(psi(lim, float(z["r"])))
        Uf = 1.6 * U[z["P"]] + (-0.6) * U[z["Nn"]] + 0.5 * 1.6 * pv * z["De"]
        hi = max(U[z["P"]], U[z["Nn"]])
        lo2 = min(U[z["P"]], U[z["Nn"]])
        outs.append(max(Uf - hi, 0.0) + max(lo2 - Uf, 0.0))
    res["C5_negweight"] = dict(rank=rk5, sv=[float(x) for x in sv5[:4]],
                               d_pos=float(d_), d_neg=float(d_ng),
                               ratio=float(d_ng / d_) if abs(d_) > 1e-14 else None,
                               max_range_violation=float(max(outs)),
                               n_faces_violating=int(sum(1 for o in outs if o > 1e-9)),
                               n_int_faces=len(q2))

    # ---------------- C7 eta vs number of events
    order = sorted([z for z in q if not z["pole"]], key=lambda z: abs(z["r"]))
    Ai7 = np.linalg.inv(Am)
    etas = {}
    for m in (1, 2, 4, 6, 10, 15):
        if m > len(order):
            continue
        Vm = np.array([order[j]["g"] for j in range(m)]).T
        Um = np.array([order[j]["Phi"] for j in range(m)]).T
        etas[m] = float(np.linalg.norm(Vm.T @ Ai7 @ Um, 2))
    res["C7_eta"] = etas

    # ---------------- C2 BJ
    mB = mC
    U0 = 1.0 + np.random.default_rng(11).standard_normal(mB.N) * 0.8
    cell = 5
    U0[cell] += 1.5
    vals = []
    for sgn, seed in ((1, 11), (1, 12), (1, 13)):
        U0 = 1.0 + np.random.default_rng(seed).standard_normal(mB.N) * 0.8
        U0[cell] += 1.5
        lo, hi = -4.0, 4.0

        def mk(t):
            Uu = U0.copy()
            Uu[cell] += t
            return bj_phi(mB, Uu, cell)[0]
        try:
            f_lo, f_hi = mk(lo) - 1.0, mk(hi) - 1.0
            if f_lo * f_hi > 0:
                continue
            for _ in range(90):
                mid = 0.5 * (lo + hi)
                if mk(mid) > 1.0:
                    lo = mid
                else:
                    hi = mid
            t = 0.5 * (lo + hi)
            Uu = U0.copy()
            Uu[cell] += t
            ph, dph, act = bj_phi(mB, Uu, cell)
            vals.append(dict(seed=seed, phi=float(ph),
                             dphi_norm=float(np.linalg.norm(dph)),
                             dphi_min=float(np.min(dph)), dphi_max=float(np.max(dph)),
                             dphi=dph.tolist(), detGd=float(act[2]) if act else None))
        except Exception as e:
            vals.append(dict(seed=seed, err=str(e)))
    res["C2_bj"] = vals

    # ---------------- C2 BJ-type clip kink
    mB = mC
    bjout = []
    for seed in (11, 12, 13):
        U0 = 1.0 + np.random.default_rng(seed).standard_normal(mB.N) * 0.8
        cell = 5
        ts = np.linspace(2.0, -6.0, 400)
        phis = []
        for t in ts:
            Uu = U0.copy()
            Uu[cell] = U0[cell] + t + 1.5
            phis.append(bj_phi(mB, Uu, cell)[0])
        phis = np.array(phis)
        # plateau boundary: phi is exactly 1 on the clip side; find the crossing between the last phi<1 segment and the plateau
        idx = None
        for k in range(len(ts) - 1):
            if phis[k] >= 1.0 - 1e-14 and phis[k + 1] < 1.0 - 1e-14:
                idx = k
                break
        if idx is None:
            bjout.append(dict(seed=seed, err="no plateau boundary",
                              phi_min=float(phis.min()), phi_max=float(phis.max())))
            continue
        lo, hi = ts[idx], ts[idx + 1]
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            Uu = U0.copy()
            Uu[cell] = U0[cell] + mid + 1.5
            if bj_phi(mB, Uu, cell)[0] > 1.0 - 1e-15:
                lo = mid
            else:
                hi = mid
        t = 0.5 * (lo + hi)
        Uu = U0.copy()
        Uu[cell] = U0[cell] + t + 1.5
        ph, dph, act = bj_phi(mB, Uu, cell)
        _, Ab, _, qb = assemble_bj(mB, Uu, 0.0, sides={cell: 0})
        _, Aa, _, _ = assemble_bj(mB, Uu, 0.0, sides={cell: 1})
        rkb, svb = rank_of(Aa - Ab)
        bjout.append(dict(seed=seed, phi=float(ph), rank=rkb,
                          sv=[float(x) for x in svb[:3]],
                          dphi_norm=float(np.linalg.norm(dph)),
                          dphi_min=float(np.min(dph)), dphi_max=float(np.max(dph)),
                          dphi_support=int(np.sum(np.abs(dph) > 1e-12)),
                          dphi=[float(x) for x in dph]))
    res["C2_bj"] = bjout

    with open("/workspace/verify_2d_kinks.json", "w") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    for k, v in res.items():
        s = json.dumps(v, ensure_ascii=False)
        print(k, "=", s[:600])


def assemble_bj(mesh, U, theta, sides=None):
    """U_f = U_P + phi_P (G_P . d_f), phi_P = min(1, min_f rho_{P,f}).
    sides: {cell: 0} takes the clip branch (dphi=0), {cell: 1} takes the ratio branch."""

    sides = sides or {}
    N = mesh.N
    G = mesh.grad(U)
    A = np.diag(np.full(N, mesh.c))
    R = mesh.c * U.copy()
    b = np.zeros(N)
    for f in mesh.faces:
        if f["Nn"] >= 0:
            continue
        P = f["P"]
        kap = mesh.kap(f["S"])
        Xi = np.zeros(N)
        Xi[P] -= kap / mesh.Vol[P]
        if f["kind"] == "bc_w":
            R += Xi * theta
            b += -Xi
        else:
            R += Xi * U[P]
            row = np.zeros(N)
            row[P] = 1.0
            A += np.outer(Xi, row)
    ph = {}
    for cell in range(N):
        p0, dp0, act = bj_phi(mesh, U, cell, G)
        if cell in sides:
            ph[cell] = (p0, dp0 if sides[cell] == 1 else np.zeros(N), act)
        else:
            ph[cell] = (p0, dp0, act)
    for f in mesh.faces:
        if f["Nn"] < 0:
            continue
        P, Nn, S = f["P"], f["Nn"], f["S"]
        kap = mesh.kap(S)
        Xi = np.zeros(N)
        Xi[P] -= kap / mesh.Vol[P]
        Xi[Nn] += kap / mesh.Vol[Nn]
        d = mesh.xc[f["c"]] - mesh.xc[P] if False else f["c"] - mesh.xc[P]
        p0, dp0, _ = ph[P]
        Gd = G[P] @ d
        row = np.zeros(N)
        row[P] = 1.0
        for kk in (0, 1):
            row += d[kk] * mesh.K[kk][P] * p0
        row += Gd * dp0
        A += np.outer(Xi, row)
        R += Xi * (U[P] + p0 * Gd)
    return R, A, b, ph


def bj_phi(mesh, U, cell, G=None):
    if G is None:
        G = mesh.grad(U)
    nb = []
    for i in mesh.ifaces:
        f = mesh.faces[i]
        if f["P"] == cell:
            nb.append((f["Nn"], mesh.xc[f["Nn"]] - mesh.xc[cell], f))
        elif f["Nn"] == cell:
            nb.append((f["P"], mesh.xc[f["P"]] - mesh.xc[cell], f))
    Umax = max([U[cell]] + [U[j] for j, _, _ in nb])
    Umin = min([U[cell]] + [U[j] for j, _, _ in nb])
    N = mesh.N
    eC = np.zeros(N)
    eC[cell] = 1.0
    best, dph, act = 1.0, np.zeros(N), None
    for j, d, f in nb:
        val = G[cell] @ d
        if abs(val) < 1e-14:
            continue
        if val > 0:
            num, ismax = Umax - U[cell], True
        else:
            num, ismax = Umin - U[cell], False
        rho = num / val
        if rho < best:
            best = rho
            act = (j, d, val)
            # d(num)/dU
            dnum = -eC.copy()
            tgt = Umax if ismax else Umin
            hit = False
            for jj, _, _ in nb:
                if U[jj] == tgt and not hit:
                    dnum[jj] += 1.0
                    hit = True
            if not hit:
                dnum[cell] += 1.0
            dGd = np.zeros(N)
            for kk in (0, 1):
                dGd += d[kk] * mesh.K[kk][cell]
            dph = (dnum * val - num * dGd) / val ** 2
    ph = min(1.0, best)
    if best >= 1.0:
        dph = np.zeros(N)
    return ph, dph, act


if __name__ == "__main__":
    main()
