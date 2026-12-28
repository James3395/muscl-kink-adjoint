"""nu scan: is there a genuinely pinned state whose branch set is unique?

Same Burgers + linear-drag steady shock as kink_pinned.py, N=256, only nu
changes.  For each nu we report

  census        cells with |r-1| < 1e-8 and < 1e-3, interior cells, plateau
  fixed point   sweeps of the branch-set fixed point and whether it converged
  drop event    |g_noevt . d - FD| / |FD|
  wrong side    |g_set(+s) . d - FD(-s)| / |FD|   (the 10.2 definition)
                and the two-sided FD asymmetry |FD(+s)-FD(-s)|/|FD|
  tangent error |g_set(+s) . d - FD(+s)| / |FD|   (own-side)
  tangent error-|g_set(-s) . d - FD(-s)| / |FD|

d is the event-free descent direction for that state, s = 1e-6 (and 1e-7 for
the asymmetry check).  Seeds: target bump centre xc = 0.45 (seed 20261215).

  python3 nu_scan.py
"""
import json
import os
import time

import numpy as np
import scipy.sparse as sp

import kink_pinned as K

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
NUS = (2.5e-3, 5e-3, 1e-2, 2e-2, 5e-2)
XC = 0.45


def one(nu):
    P = K.build(N=256, nu=nu)
    S = K.Solver(P)
    gam, wobj = 1e-4, np.ones(P["N"])
    t0 = time.perf_counter()
    ref = S.solve(np.zeros(4))
    U, phi, r = ref["U"], ref["phi"], ref["r"]
    ks = K.kink_sets(r, U, P)
    rr = np.where(np.isfinite(r), r, 1e30)
    Uobs = U + 0.05 * np.exp(-((P["x"] - XC) / 0.40) ** 2)
    A0, AP = S.resid_jac(U, phi, np.zeros(4))
    Dd = K.drdU(U, P)
    Gd = S.dR_dth(U, phi, np.zeros(4))
    base = ks["interior"].astype(float)
    _, g_no = K.tangent_w(S, np.zeros(4), U, phi, base, P, Uobs, gam, wobj,
                          A0, AP, Dd, Gd)
    _, g_fr = K.tangent_w(S, np.zeros(4), U, phi, np.zeros(P["N"]), P, Uobs,
                          gam, wobj, A0, AP, Dd, Gd)
    d = -g_no / max(np.linalg.norm(g_no), 1e-300)
    J0 = K.objective(U, np.zeros(4), P, Uobs, gam, wobj)
    fd, gs = {}, {}
    for s in (1e-6, 1e-7):
        for sg in (1, -1):
            Us = S.solve(sg * s * d, U)["U"]
            fd[sg * s] = sg * (K.objective(Us, sg * s * d, P, Uobs, gam, wobj)
                               - J0) / s
            w, _, _, _ = K.step_branch_set(S, np.zeros(4), U, phi, r, P,
                                           sg * d, s)
            _, g = K.tangent_w(S, np.zeros(4), U, phi, w, P, Uobs, gam, wobj,
                               A0, AP, Dd, Gd)
            gs[sg * s] = float(g @ d)
    fp = K.branch_fixed_point(S, np.zeros(4), U, phi, r, P, Uobs, gam, wobj,
                              maxsweep=60)
    s = 1e-6
    fdp, fdm = fd[+s], fd[-s]
    out = dict(
        nu=nu, res=ref["res"], nit=ref["nit"],
        n_kink_1em8=int((np.abs(rr - 1) < 1e-8).sum()),
        n_kink_1em3=int((np.abs(rr - 1) < 1e-3).sum()),
        n_interior=int(ks["interior"].sum()),
        n_plateau=int((rr > 1.0 + 1e-8).sum()),
        med_abs_r1=float(np.median(np.abs(rr[ks["k1"]] - 1)))
        if ks["k1"].any() else None,
        max_abs_r1=float(np.abs(rr - 1).max()),
        max_r=float(rr[np.isfinite(rr)].max()),
        min_r=float(rr[np.isfinite(rr)].min()),
        shock_cells=int((~ks["k1"] & ~ks["interior"]).sum()),
        fp_converged=bool(fp["converged"]), fp_sweeps=int(fp["sweeps"]),
        fp_n_ratio=int(fp["n_ratio"]), fp_moves=fp["moves"][-6:],
        fd_plus=float(fdp), fd_minus=float(fdm),
        fd_asym=float(abs(fdp - fdm) / abs(fdp)),
        g_noevt=float(g_no @ d), g_frozen=float(g_fr @ d),
        g_set_plus=gs[+s], g_set_minus=gs[-s],
        drop_event=float(abs(g_no @ d - fdp) / abs(fdp)),
        wrong_side=float(abs(gs[+s] - fdm) / abs(fdp)),
        tan_err_plus=float(abs(gs[+s] - fdp) / abs(fdp)),
        tan_err_minus=float(abs(gs[-s] - fdm) / abs(fdm)),
        fd_asym_1e7=float(abs(fd[+1e-7] - fd[-1e-7]) / abs(fd[+1e-7])),
        t=time.perf_counter() - t0)
    print(f"nu={nu:.1e} |R|={ref['res']:.1e} kink1e8={out['n_kink_1em8']:3d} "
          f"kink1e3={out['n_kink_1em3']:3d} interior={out['n_interior']:3d} "
          f"fp={'ok' if fp['converged'] else 'NO'}({fp['sweeps']}) "
          f"drop={out['drop_event']:.2e} wrong={out['wrong_side']:.2e} "
          f"tan+={out['tan_err_plus']:.2e} tan-={out['tan_err_minus']:.2e} "
          f"asym={out['fd_asym']:.1e}", flush=True)
    return out


def main():
    os.makedirs(RES, exist_ok=True)
    rows = []
    for nu in NUS:
        rows.append(one(nu))
        with open(os.path.join(RES, "nu_scan.json"), "w") as f:
            json.dump(dict(nus=list(NUS), xc=XC, n=256, seed=20261215,
                           rows=rows), f, indent=1)
    print("wrote", os.path.join(RES, "nu_scan.json"))


if __name__ == "__main__":
    main()
