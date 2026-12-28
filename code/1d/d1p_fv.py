"""
D1' minimal numerical validation: the finite-volume core for a one-dimensional scalar conservation law

Model: linear advection + damping + source on the periodic domain [0,L]
    a u_x + c u = s(x;theta),   a>0, c>0
Finite volume (cell-centred, periodic, possibly non-uniform grid):
    R_i = (F_{i+1/2} - F_{i-1/2})/h_i + c U_i - s(x_i;theta)
    F_{i+1/2} = a * u^L_{i+1/2}                       (first-order upwind, a>0)
    u^L_{i+1/2} = U_i + 0.5 h_i phi(r_i) (U_{i+1}-U_i)/dx_i   (MUSCL)
    r_i = [(U_i-U_{i-1})/dx_{i-1}] / [(U_{i+1}-U_i)/dx_i]     (slope ratio)

The limiter phi has kinks at r=kappa:
    minmod  : kappa=0 -> (phi'^- , phi'^+) = (0, 1) ,  delta = +1
              kappa=1 -> (phi'^- , phi'^+) = (1, 0) ,  delta = -1
    van Leer: kappa=0 -> (0, 2)                      ,  delta = +2

Structure (consistent with theory B.1/B.2):
    R(U;theta) = Rt(U, phi(r(U)))
    Rt is affine in (U,phi) (this model)  => the Jacobian columns can be taken exactly from basis vectors
    A^+ - A^- = sum_f delta_f Phi_f w_f^T      (rank one per kink)
    Phi_f = dRt/dphi_f = (a/2)(U_{f+1}-U_f)/dx_f (e_f - e_{f+1})
    w_f   = grad_U r_f

The objective functional is the weighted sum J = sum_i wgt_i h_i U_i (wgt non-uniform; with wgt==1 periodicity gives a==0)
"""
import numpy as np


from limiters import Limiter   # noqa: E402


# ----------------------------------------------------------------------------
# problem definition (grid + source)
# ----------------------------------------------------------------------------
class Problem:
    def __init__(self, N, L=1.0, a=0.5, c=0.5, stretch=0.0, modes=None):
        self.N, self.L, self.a, self.c = N, L, a, c
        # nodes: xi is the uniform reference coordinate, smoothly stretched into the grid
        xi = np.arange(N + 1) / N
        if stretch == 0.0:
            xf = L * xi
        else:
            # monotone stretching: x = L*(xi + stretch*sin(2 pi xi)/(2 pi))
            xf = L * (xi + stretch * np.sin(2 * np.pi * xi) / (2 * np.pi))
            xf[0], xf[-1] = 0.0, L
        self.xf_nodes = xf
        self.h = np.diff(xf)                       # cell width
        self.x = 0.5 * (xf[:-1] + xf[1:])          # cell centre
        self.dx = np.roll(self.x, -1) - self.x     # centre spacing dx_i = x_{i+1}-x_i
        self.dx[-1] = self.x[0] + L - self.x[-1]
        self.k0 = 2.0 * np.pi / L
        if modes is None:
            self.modes1 = [(1.00, 1, 0.00), (0.42, 2, 1.10), (0.24, 3, 0.35)]
            self.modes2 = [(0.85, 1, 1.30), (0.33, 4, 0.20), (0.20, 5, 0.90)]
        else:
            self.modes1, self.modes2 = modes
        # objective weights (non-uniform, so that a!=0)
        self.wgt = 1.0 + 0.7 * np.cos(2.0 * np.pi * (self.x - 0.30))

    def s1(self):
        return sum(A * np.cos(k * self.k0 * self.x + p) for (A, k, p) in self.modes1)

    def s2(self):
        return sum(A * np.cos(k * self.k0 * self.x + p) for (A, k, p) in self.modes2)

    def source(self, theta):
        return self.s1() + theta * self.s2()

    def extra_source(self, which, amp):
        """Extra source shape for the multi-parameter / pole experiments (local Gaussian)."""
        xc = (0.5 + 0.37 * which) % 1.0
        return amp * np.exp(-((self.x - xc) ** 2) / (2 * 0.09 ** 2))

    # ---- residual ---------------------------------------------------------
    def r_ratio(self, U):
        Um, Up = np.roll(U, 1), np.roll(U, -1)
        sf = np.roll(self.dx, 1)               # dx_{i-1}
        num = (U - Um) / sf
        den = (Up - U) / self.dx
        with np.errstate(divide="ignore", invalid="ignore"):
            r = num / den
        r = np.where(np.isnan(r), 0.0, r)
        return r

    def residual(self, U, phi, s):
        a, h, c = self.a, self.h, self.c
        Up = np.roll(U, -1)
        uL = U + 0.5 * h * phi * (Up - U) / self.dx
        F = a * uL
        return (F - np.roll(F, 1)) / h + c * U - s

    def jac_U(self, phi):
        """Analytic tridiagonal form of dRt/dU (phi fixed).
        beta_i = 0.5 h_i phi_i / dx_i ; F_i = a[(1-beta_i)U_i + beta_i U_{i+1}]
        R_i = (F_i - F_{i-1})/h_i + c U_i - s_i
        """
        N, a, h, c, dx = self.N, self.a, self.h, self.c, self.dx
        beta = 0.5 * h * phi / dx
        idx = np.arange(N)
        im = (idx - 1) % N
        M = np.zeros((N, N))
        M[idx, idx] = a * (1 - beta) / h - a * beta[im] / h + c
        M[idx, (idx + 1) % N] = a * beta / h
        M[idx, im] = -a * (1 - beta[im]) / h
        return M

    def jac_U_slow(self, phi):
        """Basis-vector version (cross-check only)."""
        N = self.N
        s0 = np.zeros(N)
        M = np.empty((N, N))
        e = np.zeros(N)
        for j in range(N):
            e[:] = 0.0
            e[j] = 1.0
            M[:, j] = self.residual(e, phi, s0)
        return M

    def dR_dphi(self, U):
        """Phi_i = dRt/dphi_i. Note that on a non-uniform grid the two rows differ:
        Phi_i[i] = 0.5 a (U_{i+1}-U_i)/dx_i ;  Phi_i[i+1] = -(h_i/h_{i+1}) * Phi_i[i]."""
        N, a, h = self.N, self.a, self.h
        d = (np.roll(U, -1) - U) / self.dx
        P = np.zeros((N, N))
        idx = np.arange(N)
        P[idx, idx] = 0.5 * a * d
        P[(idx + 1) % N, idx] = -0.5 * a * d * h / np.roll(h, -1)
        return P

    def grad_r(self, U, f):
        N = self.N
        fm, fp = (f - 1) % N, (f + 1) % N
        A = (U[f] - U[fm]) / self.dx[fm]
        B = (U[fp] - U[f]) / self.dx[f]
        # r = A/B
        w = np.zeros(N)
        w[fm] = -1.0 / (self.dx[fm] * B)
        w[f] = 1.0 / (self.dx[fm] * B) + A / (B * B * self.dx[f])
        w[fp] = -A / (B * B * self.dx[f])
        return w

    def gradJ(self):
        return self.wgt * self.h

    # ---- assembly ---------------------------------------------------------
    def grad_r_all(self, U):
        """Return in one go the three non-zero entries (w0,w1,w2) of every w_i and c_i = a/2 * B_i."""
        N = self.N
        idx = np.arange(N)
        im, ip = (idx - 1) % N, (idx + 1) % N
        A = (U[idx] - U[im]) / self.dx[im]
        B = (U[ip] - U[idx]) / self.dx[idx]
        tiny = np.abs(B) < 1e-14 * np.max(np.abs(B))
        Bs = np.where(tiny, 1.0, B)
        w0 = -1.0 / (self.dx[im] * Bs)
        w1 = 1.0 / (self.dx[im] * Bs) + A / (Bs * Bs * self.dx[idx])
        w2 = -A / (Bs * Bs * self.dx[idx])
        w0[tiny] = 0.0; w1[tiny] = 0.0; w2[tiny] = 0.0
        c = 0.5 * self.a * np.where(tiny, 0.0, B)
        return w0, w1, w2, c

    def full_jac_ref(self, U, phi, side):
        """Reference implementation (outer product per face), cross-check only."""
        N = self.N
        r = self.r_ratio(U)
        A = self.jac_U(phi).copy()
        dphi = self._limiter.dphi_side(r, side)
        P = self.dR_dphi(U)
        for i in range(N):
            if dphi[i] != 0.0:
                A += np.outer(P[:, i], dphi[i] * self.grad_r(U, i))
        return A

    def full_jac(self, U, phi, side):
        """A^side = M(phi) + sum_i dphi_i^side * (Phi_i w_i^T)"""
        r = self.r_ratio(U)
        return self.jac_with_dphi(U, phi, self._limiter.dphi_side(r, side))

    def jac_with_dphi(self, U, phi, dphi):
        """A = M(phi) + sum_i dphi_i (Phi_i w_i^T), accumulated vectorised over 4 diagonals."""
        N = self.N
        A = self.jac_U(phi)
        w0, w1, w2, c = self.grad_r_all(U)
        g = c * dphi
        g2 = g * self.h / np.roll(self.h, -1)   # magnitude ratio for the next row
        idx = np.arange(N)
        im, im2 = (idx - 1) % N, (idx - 2) % N
        gm = g2[im]
        A[idx, im2] += -gm * w0[im]
        A[idx, im] += g * w0 - gm * w1[im]
        A[idx, idx] += g * w1 - gm * w2[im]
        A[idx, (idx + 1) % N] += g * w2
        return A

    def assemble(self, U, theta, lim, tol=1e-8):
        self._limiter = lim
        N = self.N
        r = self.r_ratio(U)
        phi = lim.phi(r)
        s = self.source(theta)
        b = -self.s2()
        gJ = self.gradJ()
        J = float(np.sum(gJ * U))

        out = {"r": r, "phi": phi, "U": U, "theta": theta, "J": J,
               "gradJ": gJ, "b": b}

        S, kap_of = [], {}
        for i in range(N):
            for (kap, dl, dr) in lim.kinks:
                if abs(r[i] - kap) < tol:
                    S.append(i)
                    kap_of[i] = (kap, dl, dr)
                    break
        out["S"], out["kap_of"] = S, kap_of

        A_m = self.full_jac(U, phi, "-")
        A_p = self.full_jac(U, phi, "+")
        out["A_minus"], out["A_plus"] = A_m, A_p

        z = np.linalg.solve(A_m, b)
        out["z"] = z
        out["g_minus"] = -gJ @ z
        out["g_plus"] = -gJ @ np.linalg.solve(A_p, b)

        P = self.dR_dphi(U)
        a_f, d_f, rho_f, Phi, W = {}, {}, {}, {}, {}
        for f in S:
            Phif = P[:, f]
            Zf = np.linalg.solve(A_m, Phif)
            wf = self.grad_r(U, f)
            a_f[f] = gJ @ Zf
            d_f[f] = wf @ Zf
            rho_f[f] = -wf @ z
            Phi[f], W[f] = Phif, wf
        out.update(a=a_f, d=d_f, rho=rho_f, Phi=Phi, w=W)
        return out


# ----------------------------------------------------------------------------
# solvers
# ----------------------------------------------------------------------------
def first_order_state(prb, theta, s_extra=None):
    s = prb.source(theta)
    if s_extra is not None:
        s = s + s_extra
    M = prb.jac_U(np.zeros(prb.N))
    return np.linalg.solve(M, s)


def _newton(prb, phi_of_U, s, U, tol=1e-14, maxit=80):
    """Generic Newton: phi_of_U(U) -> (phi, dphi, A) is supplied by the caller."""
    ref = max(1.0, np.linalg.norm(s))
    for it in range(maxit):
        phi, dphi, A, R = phi_of_U(U)
        nr = np.linalg.norm(R)
        if nr <= tol * ref:
            return U, True, it, nr
        try:
            dU = np.linalg.solve(A, -R)
        except np.linalg.LinAlgError:
            return U, False, it, nr
        lam = 1.0
        for _ in range(25):
            Un = U + lam * dU
            Rn = phi_of_U(Un)[3]
            if np.linalg.norm(Rn) < nr or lam < 1e-8:
                break
            lam *= 0.5
        U = U + lam * dU
    return U, False, maxit, np.linalg.norm(phi_of_U(U)[3])


def solve_steady(prb, lim, theta, U0=None, s_extra=None, tol=1e-14, maxit=80):
    N = prb.N
    s = prb.source(theta)
    if s_extra is not None:
        s = s + s_extra
    U = first_order_state(prb, theta, s_extra) if U0 is None else U0.copy()
    prb._limiter = lim

    def f(U):
        r = prb.r_ratio(U)
        phi = lim.phi(r)
        R = prb.residual(U, phi, s)
        A = prb.full_jac(U, phi, "+")
        return phi, lim.dphi(r), A, R

    return _newton(prb, f, s, U, tol, maxit)


def solve_frozen(prb, lim, theta, j, kappa, dside, U0=None, s_extra=None,
                 tol=1e-14, maxit=80):
    """Freeze the branch of cell j: phi_j = phi(kappa) + dside*(r_j-kappa)."""
    N = prb.N
    s = prb.source(theta)
    if s_extra is not None:
        s = s + s_extra
    U = first_order_state(prb, theta, s_extra) if U0 is None else U0.copy()
    phik = float(lim.phi(np.array([kappa]))[0])

    def f(U):
        r = prb.r_ratio(U)
        phi = lim.phi(r).copy()
        phi[j] = phik + dside * (r[j] - kappa)
        R = prb.residual(U, phi, s)
        dphi = lim.dphi(r)
        dphi[j] = dside
        A = prb.jac_with_dphi(U, phi, dphi)
        return phi, dphi, A, R

    return _newton(prb, f, s, U, tol, maxit)


def solve_artificial(prb, lim, theta, j, e, U0=None, s_extra=None,
                     tol=1e-14, maxit=80):
    """Treat the phi of cell j as an artificial parameter e independent of U."""

    N = prb.N
    s = prb.source(theta)
    if s_extra is not None:
        s = s + s_extra
    U = first_order_state(prb, theta, s_extra) if U0 is None else U0.copy()

    def f(U):
        r = prb.r_ratio(U)
        phi = lim.phi(r).copy()
        phi[j] = e
        R = prb.residual(U, phi, s)
        dphi = lim.dphi(r)
        dphi[j] = 0.0
        A = prb.jac_with_dphi(U, phi, dphi)
        return phi, dphi, A, R

    return _newton(prb, f, s, U, tol, maxit)
