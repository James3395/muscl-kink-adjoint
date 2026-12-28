"""Termination test on the 64^2 channel: Newton first, SER-PTC if it stalls.

Rule (fixed before the run, see results/jcp_ptc64.json["rule"]):
  * every theta0: Newton, at most 40 iterations, pass iff |R|_inf < 1e-12;
  * if not: continue from the stalled state with SER-PTC,
        (I/dtau_k + A(U_k)) dU = -R(U_k),   dtau_{k+1} = dtau_k |R_k|/|R_{k+1}|,
    same criterion |R|_inf < 1e-12.  No tolerance change, no new start.
  * record the amplitude of the last 50 residuals (floor vs jitter ring), the
    dtau trace, and the wall clock.
  * floor evidence: perturb the final state by s * eps * |U|_inf * v for
    s = 1, 2, 8, 32 with deterministic v; if |R| jumps by a factor at s = 1 the
    stalled value is the evaluation floor, not a jitter ring.

  python3 jcp_ptc64.py
"""
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import jax
import jax.numpy as jnp

import jcp_exp6_64 as M

def assemble(U, th, lam):
    blk = M.F.jac_blocks_np(jnp.asarray(U), M.DX, M.DX, lam, M.LIM, M.bc_of(th))
    A = M.F.blocks_to_csr_np(blk, M.NX, M.NX).tocsc()
    return A, None


TOL = 1e-12
MAXIT_N = 40
MAXIT_P = 500
EPS = np.finfo(float).eps


def ptc(U, th, lam, maxit=MAXIT_P, wall_cap=300.0, verbose=True):
    """SER-PTC: dtau from consecutive residual norms, no line search."""
    U = np.array(U, float)
    dx = M.DX
    dtau = 0.1 * dx / 3.0
    r = float(np.abs(M.R_of(U, th, lam)).max())
    hist = [r]
    dt_trace = [dtau]
    t0 = time.perf_counter()
    it = 0
    for it in range(maxit):
        A, _ = assemble(U, th, lam)
        I = sp.identity(A.shape[0], format="csc")
        Mx = sp.csc_matrix(A + (1.0 / dtau) * I)
        dU = spla.spsolve(Mx, -np.asarray(M.R_of(U, th, lam)).ravel())
        U = U + dU.reshape(U.shape)
        r_new = float(np.abs(M.R_of(U, th, lam)).max())
        if r > 0 and r_new > 0:
            dtau *= min(max(r / r_new, 1e-2), 50.0)
        r = r_new
        hist.append(r)
        dt_trace.append(dtau)
        if verbose and (it < 5 or it % 50 == 0):
            print(f"    ptc it {it:4d} |R|={r:.3e} dtau={dtau:.3e}", flush=True)
        if r < TOL:
            break
        if time.perf_counter() - t0 > wall_cap:
            print("    [ptc] wall cap hit", flush=True)
            break
    tail = hist[-50:]
    return dict(U=U, res=r, steps=it + 1, hist=hist, dtau=dt_trace,
                amp=float(max(tail) - min(tail)),
                tail_max=float(max(tail)), tail_min=float(min(tail)),
                wall=time.perf_counter() - t0)


def floor_test(U, th, lam, scales=(1, 2, 8, 32), reps=3):
    """|R| under roundoff-sized perturbations of the converged state."""
    Un = np.asarray(U, float)
    nrm = float(np.abs(Un).max())
    out = {}
    for s in scales:
        vals = []
        for k in range(reps):
            rng = np.random.default_rng(20261219 + 100 * s + k)
            v = rng.standard_normal(Un.shape)
            v /= np.abs(v).max()
            vals.append(float(np.abs(M.R_of(Un + s * EPS * nrm * v, th,
                                            lam)).max()))
        out[str(s)] = dict(min=min(vals), med=float(np.median(vals)),
                           max=max(vals))
    r0 = float(np.abs(M.R_of(Un, th, lam)).max())
    # one exact Newton step from the stalled state: does |R| go down at all?
    A, _ = assemble(Un, th, lam)
    dU = spla.spsolve(sp.csc_matrix(A), -np.asarray(M.R_of(Un, th, lam)).ravel())
    out["base"] = r0
    out["newton_step_after"] = float(np.abs(M.R_of(Un + dU.reshape(Un.shape), th, lam)).max())
    return out


def main():
    os.makedirs(M.RES, exist_ok=True)
    t00 = time.perf_counter()
    lam = M.lam_of(M.THSTAR)
    fst = os.path.join(M.D2, "e1out/e1_64_minmod_state.npz")
    U = jnp.asarray(np.load(fst)["U"])
    U, rstar, nstar = M.newton(U, M.THSTAR, lam, tol=1e-12, maxit=40)
    print(f"theta*: |R|={rstar:.3e} nit={nstar} lam={lam:.4f}", flush=True)

    out = dict(rule=dict(tol=TOL, newton_maxit=MAXIT_N, ptc_maxit=MAXIT_P,
                         theta_star=M.THSTAR.tolist(), lam=lam,
                         seeds="default_rng(20261215+round(100*frac))",
                         floor_test="|R| under s*eps*|U|*v, s=1,2,8,32"),
               ref=dict(res=rstar, nit=nstar), points=[])
    for frac in (0.12, 0.18, 0.24):
        sd = int(20261215 + round(frac * 100))
        rng = np.random.default_rng(sd)
        d = rng.standard_normal(4)
        d[0] = 0.0
        d /= np.linalg.norm(d)
        th = M.THSTAR + frac * np.linalg.norm(M.THSTAR) * d
        rec = dict(frac=frac, seed=sd, theta0=th.tolist())
        t0 = time.perf_counter()
        Un, rn, nitn = M.newton(np.asarray(U), th, lam, tol=TOL,
                                maxit=MAXIT_N, verbose=False)
        rec["newton"] = dict(res=rn, nit=nitn,
                             wall=time.perf_counter() - t0, passed=bool(rn < TOL))
        print(f"frac {frac:.2f}: newton |R|={rn:.3e} nit={nitn} "
              f"({rec['newton']['wall']:.1f}s) pass={rec['newton']['passed']}",
              flush=True)
        if not rec["newton"]["passed"]:
            p = ptc(Un, th, lam)
            rec["ptc"] = dict(res=p["res"], steps=p["steps"], amp=p["amp"],
                              tail_min=p["tail_min"], tail_max=p["tail_max"],
                              hist=p["hist"], dtau=p["dtau"], wall=p["wall"],
                              passed=bool(p["res"] < TOL))
            Un = p["U"]
            print(f"        ptc |R|={p['res']:.3e} steps={p['steps']} "
                  f"amp50={p['amp']:.2e} ({p['wall']:.1f}s) "
                  f"pass={rec['ptc']['passed']}", flush=True)
        rec["final_res"] = float(np.abs(M.R_of(Un, th, lam)).max())
        rec["passed"] = bool(rec["final_res"] < TOL)
        rec["floor"] = floor_test(Un, th, lam)
        f = rec["floor"]
        print(f"        final {rec['final_res']:.3e} | floor: base={f['base']:.2e} "
              f"s=1 {f['1']['med']:.2e} s=2 {f['2']['med']:.2e} "
              f"s=8 {f['8']['med']:.2e} s=32 {f['32']['med']:.2e} "
              f"newton_step->{f['newton_step_after']:.2e}", flush=True)
        out["points"].append(rec)
        with open(os.path.join(M.RES, "jcp_ptc64.json"), "w") as fh:
            json.dump(out, fh, indent=1)
    out["all_pass"] = bool(all(p["passed"] for p in out["points"]))
    out["t"] = time.perf_counter() - t00
    with open(os.path.join(M.RES, "jcp_ptc64.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"all_pass={out['all_pass']}  {out['t']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
