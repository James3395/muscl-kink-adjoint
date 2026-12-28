"""Effective dimension of the event-gradient matrix, structured case (e1).

Rebuilds the quantities that e1.analyse uses for the two identities and for
eta, but *without* touching the archived analysis JSON:

    U_s   snapped state (same select_events / snap_events as e1.py)
    Phi   event-flux columns,  dR/ds_e
    Wd    delta_e * grad r_e rows          (the rows behind eta)
    Wg    general jump rows                (the rows behind d)
    A     frozen Jacobian at U_s
    X     A^{-1} Phi
    Gm    Wd X   (eta = ||Gm||_2),  Gg = Wg X
    sv    singular values of Gm and Gg

Archived check values (e1out/e1_64_minmod_analysis.json):
    eta 1.7884481241961332, m 94, d med 0.216743209463307

Output: results/deff_e1.npz, results/deff_e1.json

  python3 deff_e1.py
"""
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
D2 = "/workspace/d1p_2d"
sys.path.insert(0, D2)

import jax                                                  # noqa: E402
import jax.numpy as jnp                                     # noqa: E402
import fvm2d as F                                           # noqa: E402
import e1                                                   # noqa: E402

NX = 64
LIM = "minmod"
MMAX = 96


def select_archived(pool, mmax=96):
    """Event selection as it was when e1_64_minmod_analysis.json was written.

    The current e1.select_events truncates to the first mmax-4 candidates
    *before* the spacing filter, which on this state keeps only 50 events (the
    92 closest r1 events all lie on the same shock segment and are spaced <3).
    The archived JSON contains 96 events with a minimum gap of exactly 3, i.e.
    the spacing filter ran over the whole pool first.  This reproduces that set
    bit for bit (checked against an["events"] below)."""
    bs = np.median([abs(e["b"]) for e in pool]) if pool else 1.0
    thr = 1e-2 * bs
    ninf = [e for e in pool if e["type"] == "rinf"]
    ninf.sort(key=lambda z: z["dist"] if np.isfinite(z["dist"]) else 0.0)
    rest = sorted([e for e in pool if e["type"] != "rinf"], key=lambda z: z["dist"])
    seen, out, n_inf = {}, [], 0
    for e in rest + ninf:
        if e["type"] == "rinf":
            if abs(e["a"]) < thr or n_inf >= 4:
                continue
        elif abs(e["b"]) < thr:
            continue
        key = (e["dir"], e["comp"])
        pos = e["i"] if e["dir"] == "x" else e["j"]
        acc = seen.setdefault(key, [])
        if any(abs(pos - q) < 3 for q in acc):
            continue
        acc.append(pos)
        n_inf += int(e["type"] == "rinf")
        out.append(e)
        if len(out) >= mmax:
            break
    return out


def main():
    outdir = os.path.join(HERE, "results")
    os.makedirs(outdir, exist_ok=True)
    an = json.load(open(os.path.join(D2, "e1out/e1_64_minmod_analysis.json")))
    sol = json.load(open(os.path.join(D2, "e1out/e1_64_minmod_solve.json")))
    U = np.load(os.path.join(D2, "e1out/e1_64_minmod_state.npz"))["U"]
    nx = ny = NX
    lam = float(an["lam"])
    dx = dy = 1.0 / nx
    Uin = e1.inlet_state(ny, d0=0.45)
    bc = dict(left=jnp.asarray(Uin), right=None)
    bcrf = dict(left=jnp.asarray(Uin), right=None)
    Uj = jnp.asarray(U)

    e1.BCREF["left"] = Uin
    rf = F.r_fields_np(U, bcrf)
    pool = e1.event_list(rf, LIM, 1e-2, True, nx, ny)
    ev_sel = select_archived(pool, MMAX)
    kk = lambda e: (e["dir"], e["comp"], e["i"], e["j"], e["type"])
    arch = {kk(e) for e in an["events"]}
    sel = {kk(e) for e in ev_sel}
    print(f"selection: {len(ev_sel)} events, archived {len(arch)}, "
          f"identical={arch == sel} (current e1.select_events would give "
          f"{len(e1.select_events(pool, MMAX))})", flush=True)
    assert arch == sel, "archived event set not reproduced"
    Us, pert, dmax = e1.snap_events(U, ev_sel, nx, ny, niter=20)
    rf2 = F.r_fields_np(Us, bcrf)

    def dist(e):
        if e["type"] == "rinf":
            return abs(rf2[e["dir"]]["b"][e["i"], e["j"], e["comp"]])
        return abs(rf2[e["dir"]]["r"][e["i"], e["j"], e["comp"]]
                   - {"r0": 0.0, "r1": 1.0}[e["type"]])

    good = [e for e in ev_sel if dist(e) <= 1e-10]
    if len(good) < len(ev_sel):
        ev_sel = good
        Us, pert, dmax = e1.snap_events(Us, ev_sel, nx, ny, niter=20)
        rf2 = F.r_fields_np(Us, bcrf)
    for e in ev_sel:
        d, i, j, cc_ = e["dir"], e["i"], e["j"], e["comp"]
        e["a"] = float(rf2[d]["a"][i, j, cc_])
        e["b"] = float(rf2[d]["b"][i, j, cc_])
        e["r"] = float(rf2[d]["r"][i, j, cc_])
        e["dist"] = dist(e)
    print(f"snap: m={len(ev_sel)} pert={pert:.2e} max_dist={dmax:.2e}",
          flush=True)

    U = jnp.asarray(Us)
    m = len(ev_sel)
    _, sxp, syp = F.slopes_np(U, LIM, bc)
    Phi = np.zeros((4 * nx * ny, m))
    for k, e in enumerate(ev_sel):
        one = jnp.zeros_like(sxp).at[e["i"] + 1, e["j"] + 1,
                                    e["comp"]].set(1.0)
        if e["dir"] == "x":
            g = lambda t: F.residual_np(U, dx, dy, lam, LIM, bc,
                                        sx=sxp + t * one, sy=syp)
        else:
            g = lambda t: F.residual_np(U, dx, dy, lam, LIM, bc,
                                        sx=sxp, sy=syp + t * one)
        Phi[:, k] = np.asarray(jax.jvp(g, (0.0,), (1.0,))[1]).reshape(-1)

    dlt = np.array([F.KINK_DELTA[(LIM, e["type"])] for e in ev_sel])
    Wd = np.zeros((m, 4 * nx * ny))
    Wg = np.zeros((m, 4 * nx * ny))
    for k, e in enumerate(ev_sel):
        i, j, cc_, d = e["i"], e["j"], e["comp"], e["dir"]
        r = e["r"]
        cp, cm = F.KINK_COEF[(LIM, e["type"])]
        dca, dcb = cp[0] - cm[0], cp[1] - cm[1]
        if np.isfinite(r):
            sl_d = (((i, j), 1.0 + r),
                    ((i - 1, j) if d == "x" else (i, j - 1), -1.0),
                    ((i + 1, j) if d == "x" else (i, j + 1), -r))
        else:
            sl_d = (((i, j), 1.0),
                    ((i - 1, j) if d == "x" else (i, j - 1), -1.0),
                    ((i + 1, j) if d == "x" else (i, j + 1), 0.0))
        sl_g = (((i, j), dca - dcb),
                ((i - 1, j) if d == "x" else (i, j - 1), -dca),
                ((i + 1, j) if d == "x" else (i, j + 1), dcb))
        for (ci, cj), val in sl_d:
            Wd[k, 4 * (ci * ny + cj) + cc_] += dlt[k] * val
        for (ci, cj), val in sl_g:
            Wg[k, 4 * (ci * ny + cj) + cc_] += val

    keep = [k for k in range(m) if dlt[k] != 0.0]
    PhD, WdD, WgD = Phi[:, keep], Wd[keep], Wg[keep]
    print(f"keep={len(keep)} of m={m}", flush=True)

    As = F.blocks_to_csr_np(F.jac_blocks_np(U, dx, dy, lam, LIM, bc),
                            nx, ny).tocsc()
    lu = spla.splu(As)
    X = lu.solve(PhD)
    solve_res = float(np.linalg.norm(As @ X - PhD) / np.linalg.norm(PhD))
    Gm = WdD @ X
    Gg = WgD @ X
    dd = np.array([(WgD[k] @ X[:, k]) / dlt[keep[k]] for k in range(len(keep))])
    eta = float(np.linalg.norm(Gm, 2))
    sv_m = np.linalg.svd(Gm, compute_uv=False)
    sv_g = np.linalg.svd(Gg, compute_uv=False)
    rel_sv = float(np.linalg.norm(sv_m - sv_g) / max(np.linalg.norm(sv_m), 1e-300))
    print(f"eta={eta:.16g}  archived={an['eta']['eta']:.16g}  "
          f"d_med={np.median(np.abs(dd)):.16g}  archived={an['d']['med']:.16g}",
          flush=True)
    print(f"sv(Gm) vs sv(Gg) rel diff {rel_sv:.2e}; solve_res {solve_res:.2e}",
          flush=True)

    np.savez_compressed(os.path.join(outdir, "deff_e1.npz"),
                        Gm=Gm, Gg=Gg, dd=dd, dlt=dlt[keep],
                        sv_m=sv_m, sv_g=sv_g,
                        ev_type=np.array([ev_sel[k]["type"] for k in keep]))
    meta = dict(case="structured_e1_64_minmod", nx=nx, ny=ny, lim=LIM,
                m=m, m_keep=len(keep), eta=eta,
                eta_archived=float(an["eta"]["eta"]),
                d_med=float(np.median(np.abs(dd))),
                d_med_archived=float(an["d"]["med"]),
                solve_resid=solve_res, sv_rel_gap=rel_sv,
                snap_pert=float(pert), snap_max_dist=float(dmax),
                lam=lam, n_events_pool=len(pool),
                t_wall_archived=float(sol.get("t_wall", np.nan)),
                sv=[float(v) for v in sv_m])
    with open(os.path.join(outdir, "deff_e1.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("wrote results/deff_e1.{npz,json}", flush=True)


if __name__ == "__main__":
    main()
