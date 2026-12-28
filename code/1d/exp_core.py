"""D1' numerical validation: experiment driver

Outputs (written to ../data/):
  events.csv          per event: N, limiter, kappa, theta, cell, delta, d, a, rho, g+/-, identity residual
  fd.csv              frozen-branch theta-FD: R_meas vs R_pred, including the step-size ladder
  dist.json           distribution statistics of d (by limiter, by grid, by kink)
  multi.json          (B.2) multi-face Woodbury verification
  classify.json       B1/B2/B3a/B3b classification sweep
  pole.json           approach to the 1+delta*d -> 0 pole
"""
import os
import sys
import json
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d1p_fv import Problem, Limiter, solve_steady, first_order_state

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- sweep + location
def sweep_states(prb, lim, ts):
    sols, ok_all = [], True
    U = first_order_state(prb, ts[0])
    for t in ts:
        U, ok, _, _ = solve_steady(prb, lim, t, U0=U)
        ok_all &= ok
        sols.append(U.copy())
    return np.array(sols), ok_all


def find_crossings(prb, lim, ts, states, kappa, cache):
    """Return [(theta*, cell)]; cache holds (theta, U) for warm starts."""
    R = np.array([prb.r_ratio(u) for u in states])
    N = prb.N
    events = []
    for i in range(N):
        f = R[:, i] - kappa
        sgn = np.sign(f)
        for k in range(len(ts) - 1):
            if sgn[k] == 0 or sgn[k + 1] == 0:
                continue
            if sgn[k] * sgn[k + 1] < 0:
                a, b = ts[k], ts[k + 1]

                def g(t, i=i):
                    U0 = _nearest(cache, t)
                    U, ok, _, _ = solve_steady(prb, lim, t, U0=U0)
                    return prb.r_ratio(U)[i] - kappa

                try:
                    root = brentq(g, a, b, xtol=1e-15, rtol=1e-15, maxiter=200)
                except Exception:
                    continue
                U0 = _nearest(cache, root)
                U, ok, _, nr = solve_steady(prb, lim, root, U0=U0)
                rr = prb.r_ratio(U)
                D = np.roll(U, -1) - U
                # only the denominator of the switching cell itself must be non-degenerate; r=+/-inf in its
                # neighbours is a structural companion effect of ratio-type limiters (phi on the plateau, zero derivative)
                if not np.isfinite(rr[i]) or abs(rr[i] - kappa) > 1e-10:
                    continue   # this is a pole of r, not a zero, so drop it
                if abs(D[i]) < 1e-13:
                    continue
                if not ok:
                    continue
                events.append((float(root), int(i), U.copy()))
    # deduplicate (keep one entry per theta/cell)
    seen, out = set(), []
    for (t, i, U) in sorted(events, key=lambda z: z[0]):
        key = (i, round(t, 12))
        if key in seen:
            continue
        seen.add(key)
        out.append((t, i, U))
    return out


def _nearest(cache, t):
    ts = cache[0]
    idx = int(np.argmin(np.abs(ts - t)))
    return cache[1][idx]


def make_cache(prb, lim, ts):
    states, _ = sweep_states(prb, lim, ts)
    return (ts, states)


# ---------------------------------------------------------------- assembly helpers
def kink_info(lim, kappa):
    for (k, dl, dr) in lim.kinks:
        if abs(k - kappa) < 1e-14:
            return dl, dr, dr - dl
    raise KeyError(kappa)


def check_event(prb, lim, theta, cell, U, kappa):
    """Assemble at the event and check (B.1)."""
    dl, dr, delta = kink_info(lim, kappa)
    A = prb.assemble(U, theta, lim, tol=1e-9)
    if len(A["S"]) != 1 or A["S"][0] != cell:
        return None
    a, d, rho = A["a"][cell], A["d"][cell], A["rho"][cell]
    g_m, g_p = A["g_minus"], A["g_plus"]
    lhs = g_p - g_m
    rhs = -delta * a * rho / (1.0 + delta * d)
    scale = abs(delta * a * rho) + 1e-300
    err_abs = abs(lhs - rhs)
    err_rel = err_abs / max(abs(lhs), abs(rhs), 1e-300)
    err_scaled = err_abs / scale
    # check the rank-one relation: A+ - A- == delta * Phi_f w_f^T
    Phif, wf = A["Phi"][cell], A["w"][cell]
    rank1 = np.max(np.abs((A["A_plus"] - A["A_minus"]) - delta * np.outer(Phif, wf)))
    rank1 /= max(np.max(np.abs(A["A_plus"] - A["A_minus"])), 1e-300)
    # Corollary B.4.1: |Delta J| = |g+-g-|/2 > 0
    dJ = 0.5 * abs(lhs)
    pred_dJ = 0.5 * abs(delta * a * rho) / abs(1.0 + delta * d)
    return dict(N=prb.N, limiter=lim.name, kappa=kappa, theta=theta, cell=cell,
                delta=delta, d=d, a=a, rho=rho, g_minus=g_m, g_plus=g_p,
                lhs=lhs, rhs=rhs, err_rel=err_rel, err_scaled=err_scaled,
                rank1_rel=rank1, dJ=dJ, dJ_pred=pred_dJ,
                cond_plus=float(np.linalg.cond(A["A_plus"])),
                cond_minus=float(np.linalg.cond(A["A_minus"])),
                nS=len(A["S"]))


# ---------------------------------------------------------------- FD measurements
def fd_theta_derivative(prb, lim, theta, cell, kappa, dside, s):
    """Central difference of J in theta after freezing the branch (phi of the cell extended linearly with slope dside)."""
    dl, dr, _ = kink_info(lim, kappa)
    Up, okp, _, _ = solve_frozen_wrap(prb, lim, theta + s, cell, kappa, dside)
    Um, okm, _, _ = solve_frozen_wrap(prb, lim, theta - s, cell, kappa, dside)
    if not (okp and okm):
        return None
    Jp, Jm = prb.h * Up.sum(), prb.h * Um.sum()
    return (Jp - Jm) / (2 * s)


def solve_frozen_wrap(prb, lim, theta, j, kappa, dside):
    from d1p_fv import solve_frozen
    U0 = None
    U, ok, it, nr = solve_frozen(prb, lim, theta, j, kappa, dside, U0=U0)
    return U, ok, it, nr


def measure_factors_fd(prb, lim, theta, cell, kappa, U0, s=1e-6):
    """Measure a, d and rho independently by FD on the frozen branch (no A, Phi or adjoint used)."""
    from d1p_fv import solve_artificial
    # d = -dr_f/dphi_f, a = -dJ/dphi_f
    Up, ok1, _, _ = solve_artificial(prb, lim, theta, cell, +s, U0=U0)
    Um, ok2, _, _ = solve_artificial(prb, lim, theta, cell, -s, U0=U0)
    if not (ok1 and ok2):
        return None
    rf_p, rf_m = prb.r_ratio(Up)[cell], prb.r_ratio(Um)[cell]
    Jp, Jm = prb.h * Up.sum(), prb.h * Um.sum()
    dr_dphi = (rf_p - rf_m) / (2 * s)
    dJ_dphi = (Jp - Jm) / (2 * s)
    d = -dr_dphi
    a = -dJ_dphi
    # rho = d r_f/d theta along the frozen branch (minus branch, dside=0)

    dl, dr, _ = kink_info(lim, kappa)
    Tp, okp, _, _ = solve_frozen_wrap(prb, lim, theta + s, cell, kappa, 0.0)
    Tm, okm, _, _ = solve_frozen_wrap(prb, lim, theta - s, cell, kappa, 0.0)
    if not (okp and okm):
        return None
    rho = (prb.r_ratio(Tp)[cell] - prb.r_ratio(Tm)[cell]) / (2 * s)
    return dict(d=d, a=a, rho=rho)
