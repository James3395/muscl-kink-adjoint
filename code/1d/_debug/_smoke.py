import numpy as np
import sys
sys.path.insert(0, "/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady

# ---- L0: analytic/numerical check of the limiter kink delta --------------
def kink_check():
    print("== L0 limiter kinks ==")
    for name in ["minmod", "vanleer"]:
        lim = Limiter(name)
        for (kap, dl, dr) in lim.kinks:
            print(f"  {name:8s} kappa={kap}: delta = dphi+ - dphi- = {dr - dl:+.3f}")
        # numerical check of the one-sided derivatives
        eps = 1e-6
        for (kap, dl, dr) in lim.kinks:
            fl = (lim.phi(np.array([kap]))[0] - lim.phi(np.array([kap - eps]))[0]) / eps
            fr = (lim.phi(np.array([kap + eps]))[0] - lim.phi(np.array([kap]))[0]) / eps
            print(f"      FD one-sided derivatives @kappa={kap}: {fl:+.6f} / {fr:+.6f}")


kink_check()

# ---- one solve ------------------------------------------------------------
for N in [32]:
    prb = Problem(N)
    lim = Limiter("minmod")
    U, ok, it, nr = solve_steady(prb, lim, 0.0)
    print(f"N={N} minmod theta=0 conv={ok} it={it} |R|={nr:.3e}")
    r = prb.r_ratio(U)
    print("  r range:", r.min(), r.max(), " min |D|:", np.min(np.abs(np.roll(U, -1) - U)))
    print("  U range:", U.min(), U.max())

    # complex-step check of jac_U and dR_dphi
    rng = np.random.default_rng(0)
    V = rng.normal(size=N)
    phi = lim.phi(r)
    s = prb.source(0.0)
    eps = 1e-20
    J1 = prb.jac_U(phi)
    err = 0.0
    for j in range(N):
        e = np.zeros(N, complex); e[j] = 1j * eps
        Rc = prb.residual(U + e, phi, s)
        err = max(err, np.max(np.abs(Rc.imag / eps - J1[:, j])))
    print(f"  jac_U complex-step relative error: {err / np.max(np.abs(J1)):.3e}")

    P = prb.dR_dphi(U)
    err2 = 0.0
    for j in range(N):
        ph = phi.astype(complex).copy(); ph[j] += 1j * eps
        Rc = prb.residual(U, ph, s)
        err2 = max(err2, np.max(np.abs(Rc.imag / eps - P[:, j])))
    print(f"  dR_dphi complex-step relative error: {err2 / max(np.max(np.abs(P)), 1e-30):.3e}")

    # rank-one check: A^+ - A^- = delta Phi_f w_f^T
    for (kap, dl, dr) in lim.kinks:
        idx = np.argmin(np.abs(r - kap))
        print(f"  cell nearest to {kap} is {idx}, r={r[idx]:.3e}, min|r-kappa|={np.min(np.abs(r-kap)):.3e}")

