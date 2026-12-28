"""Soft-limiter (phi_sm, epsilon-homotopy) sweep on the 5.2k LS-59 RANS case.

phi_sm = clip( r_min - eps*log(sum_k exp(-(r_k-r_min)/eps)) , 0, 1 )   (fvm2d_unstr)
        -> phi_bj as eps -> 0, and always inside [0,1].

For each eps: LTS + PTC-Newton to |R_sm|/|R0| <= tol, then
  * |R_exact(U_sm)|/|R0|                      -- the singular-limit test
  * exact fold census / event pool, m, rank_sum, rank_dA
  * distance of the active ratios to the two kinks (r=0 and r=1)
  * d / eta / cond of the exact one-sided Jacobian
  * a 300-step exact-limiter run from U_sm: does it stay, or fall back to 1e-3?

  python3 smooth_sweep.py --eps 1e-2,1e-3,1e-4,1e-5
"""
import argparse
import json
import os
import time

import numpy as np
import jax
import jax.numpy as jnp

import fvm2d_unstr as F
import fvm3_cascade as C
import fvm_rans as R6
import rans_cascade as RC

NC = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", default="/workspace/rans_pilot/auto2/state_lts.npz")
    ap.add_argument("--out", default="/workspace/rans_pilot/smooth")
    ap.add_argument("--eps", default="1e-2,1e-3,1e-4,1e-5")
    ap.add_argument("--nwall", type=int, default=128)
    ap.add_argument("--hw", type=float, default=0.010)
    ap.add_argument("--hmax", type=float, default=0.045)
    ap.add_argument("--wall", default="auto")
    ap.add_argument("--lts", type=int, default=12000)
    ap.add_argument("--cfl", type=float, default=0.8)
    ap.add_argument("--newton", type=int, default=10)
    ap.add_argument("--pt", type=float, default=5.0)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--exact-steps", type=int, default=300)
    ap.add_argument("--mmax", type=int, default=16)
    ap.add_argument("--skip-diag", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.perf_counter()
    M = C.make_cascade_mesh(n_wall=args.nwall, h_wall=args.hw,
                            h_max=args.hmax, growth=0.11, jitter=0.05,
                            seed=7, verbose=False)
    M["dw"] = RC.wall_distance(M)
    J = RC.pack6_casc(M)
    J["wall_model"] = args.wall
    J["_M"] = M
    J["_A2"] = RC.cell_support(M)
    J["_color"] = RC.color_cells(J["_A2"])
    F.ghosts = RC.ghosts6_casc
    R6.ghosts6 = RC.ghosts6_casc
    U_init = RC.init_state_casc(J, M)
    f_ex = jax.jit(lambda q: R6.residual_rans(q, J, "bj"))
    R0 = float(jnp.linalg.norm(f_ex(U_init)))
    U = jnp.asarray(np.load(args.load)["U"])
    r0 = float(jnp.linalg.norm(f_ex(U))) / R0
    print(f"ncell {M['nc']}  R0 {R0:.4e}  start |R_exact|/|R0| {r0:.4e}",
          flush=True)
    eps_list = [float(e) for e in args.eps.split(",")]
    res = dict(R0=R0, ncell=M["nc"], wall=args.wall, r_start=r0,
               eps=eps_list, runs=[])

    def dump():
        with open(os.path.join(args.out, "smooth.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=float)

    for eps in eps_list:
        J["smeps"] = eps
        info = dict(eps=eps)
        t = time.perf_counter()
        U, o = RC.run_explicit(U, J, R0, args.cfl, args.lts, args.tol,
                               every=500, tag=f"eps{eps:g}", lim="sm")
        info.update(steps=o["steps"], r_sm=o["r_rel"], t_lts=o["t"],
                    hist=[(n, round(r, 12)) for n, r in o["hist"]])
        tail = [r for _, r in o["hist"][-6:]]
        info["limit_cycle"] = bool(len(tail) > 3 and
                                   (max(tail) - min(tail)) > 0.05 * max(tail))
        print(f"eps {eps:g}: LTS {o['steps']} steps  r_sm {o['r_rel']:.4e}"
              f"  cycle {info['limit_cycle']}  {o['t']:.0f}s", flush=True)
        if o["r_rel"] > args.tol:
            try:
                U, A, lu, on = RC.frozen_newton6(
                    U, J, R0, "sm", args.tol, args.newton, True, 96,
                    pt=args.pt, freeze=False)
                info["newton"] = dict(hist=on["hist"], r_rel=on["r_rel"],
                                      converged=on["converged"],
                                      fail=on.get("fail"))
                info["r_sm"] = on["r_rel"]
                print(f"  newton: {['%.2e' % x for x in on['hist']]}",
                      flush=True)
            except Exception as exc:
                info["newton_error"] = f"{type(exc).__name__}: {exc}"
        # ---------------- exact side at the smooth root ------------------
        fs = jax.jit(lambda q: R6.residual_rans(q, J, "sm"))
        info["r_sm_final"] = float(jnp.linalg.norm(fs(U))) / R0
        info["r_exact_at_sm"] = float(jnp.linalg.norm(f_ex(U))) / R0
        np.savez_compressed(os.path.join(args.out, f"state_eps{eps:g}.npz"),
                            U=np.asarray(U))
        print(f"  smooth {info['r_sm_final']:.4e}   exact {info['r_exact_at_sm']:.4e}",
              flush=True)
        if not args.skip_diag:
            Ua = np.asarray(U)
            Lm = F.fields(Ua, J, M)
            k, rmin, rsec = F.binding(Lm, "bj")
            act = np.isfinite(rmin) & (rmin < 1.0)
            dk = np.minimum(np.abs(rmin), np.abs(rmin - 1.0))
            info["binding"] = dict(
                n_active=int(act.sum()),
                rmin_p=[float(x) for x in np.percentile(rmin[act], [1, 50, 99])]
                if act.any() else [],
                dist_kink_p=[float(x) for x in np.percentile(dk[act], [50, 90, 99])]
                if act.any() else [],
                frac_within={f"{t:g}": float((dk[act] < t).mean())
                             for t in (1e-2, 1e-3, 1e-4, 1e-5)} if act.any() else {})
            info["census"] = RC.census(Lm, M, "bj", [1e-2, 1e-3, 1e-4])
            try:
                idn = RC.identity6(M, J, U, "bj", args.mmax, verbose=False)
            except Exception as exc:
                idn = None
                info["identity_error"] = f"{type(exc).__name__}: {exc}"
            if idn is not None:
                info["identity"] = {kk: idn[kk] for kk in
                                    ("m", "pool", "rank_sum", "rank_dA",
                                     "fro_rel_delta", "frac_support",
                                     "supp_med", "off2_frac_med",
                                     "frac_event_sparse_fail") if kk in idn}
                try:
                    de = RC.d_eta6(M, J, U, "bj", idn)
                    info["d_eta"] = {kk: de[kk] for kk in
                                     ("m", "eta", "offdiag_ratio", "cond",
                                      "t_jac", "t_lu", "nnz", "mem_mb")
                                     if kk in de}
                    info["d_eta"]["d"] = {kk: de["d"][kk] for kk in
                                          ("n", "med", "q10", "q90", "min",
                                           "max", "n_gt1")}
                except Exception as exc:
                    info["d_eta_error"] = f"{type(exc).__name__}: {exc}"
            print(f"  exact census: {[c['n_event'] for c in info['census']]}"
                  f"  binding active {info['binding']['n_active']}"
                  f"  within1e-3 {info['binding']['frac_within'].get('0.001')}",
                  flush=True)
            if "identity" in info:
                print(f"  identity m={info['identity'].get('m')} "
                      f"rank_sum={info['identity'].get('rank_sum')} "
                      f"rank_dA={info['identity'].get('rank_dA')} "
                      f"fro={info['identity'].get('fro_rel_delta'):.3e}",
                      flush=True)
            if "d_eta" in info:
                print(f"  d/eta: eta={info['d_eta']['eta']:.3f} "
                      f"cond={info['d_eta']['cond']['cond']:.2e} "
                      f"d(med)={info['d_eta']['d']['med']:.4f}", flush=True)
        # -------- does the exact limiter stay there or fall back? --------
        if args.exact_steps > 0:
            Ue, oe = RC.run_explicit(U, J, R0, args.cfl, args.exact_steps,
                                     args.tol, every=args.exact_steps,
                                     tag=f"ex{eps:g}", lim="bj")
            info["exact_run"] = dict(steps=oe["steps"], r_rel=oe["r_rel"],
                                     hist=[(n, round(r, 12))
                                           for n, r in oe["hist"]])
            print(f"  exact { args.exact_steps } steps -> "
                  f"{oe['r_rel']:.4e}", flush=True)
        info["t_total"] = time.perf_counter() - t
        res["runs"].append(info)
        dump()
        if not np.all(np.isfinite(np.asarray(U))):
            print("non-finite state, stopping the sweep", flush=True)
            break

    res["t_all"] = time.perf_counter() - t0
    dump()
    print(json.dumps([(r["eps"], r["r_sm_final"], r["r_exact_at_sm"])
                      for r in res["runs"]], indent=0), flush=True)
    print(f"total {res['t_all']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
