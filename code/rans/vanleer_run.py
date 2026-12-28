"""van Leer limiter on the 5.2k LS-59 RANS case (same grid / wall model as BJ).

phi_vl(r) = 2r/(1+r) for r > 0, 0 otherwise, minimised over the faces of the
cell.  Kink at r = 0 only; C1 at r = 1 (f(1)=1, f'(1)=1/2), so there is no
phi=1 plateau kink.  Everything else (mesh, auto wall, SST, CFL, LTS) is
identical to the BJ runs of sections 7 / 9.

  python3 vanleer_run.py --stage lts  --lts 12000          # residual history
  python3 vanleer_run.py --stage diag --load .../state_vl.npz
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["lts", "diag", "all"])
    ap.add_argument("--js", default="vanleer.json")
    ap.add_argument("--load", default="/workspace/rans_pilot/auto2/state_lts.npz")
    ap.add_argument("--out", default="/workspace/rans_pilot/vanleer")
    ap.add_argument("--nwall", type=int, default=128)
    ap.add_argument("--hw", type=float, default=0.010)
    ap.add_argument("--hmax", type=float, default=0.045)
    ap.add_argument("--wall", default="auto")
    ap.add_argument("--lts", type=int, default=12000)
    ap.add_argument("--cfl", type=float, default=0.8)
    ap.add_argument("--newton", type=int, default=12)
    ap.add_argument("--pt", type=float, default=5.0)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--exact-steps", type=int, default=300)
    ap.add_argument("--mmax", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t00 = time.perf_counter()

    M = C.make_cascade_mesh(n_wall=args.nwall, h_wall=args.hw, h_max=args.hmax,
                            growth=0.11, jitter=0.05, seed=7, verbose=False)
    M["dw"] = RC.wall_distance(M)
    J = RC.pack6_casc(M)
    J["wall_model"] = args.wall
    J["_M"] = M
    J["_A2"] = RC.cell_support(M)
    J["_color"] = RC.color_cells(J["_A2"])
    F.ghosts = RC.ghosts6_casc
    R6.ghosts6 = RC.ghosts6_casc

    U_init = RC.init_state_casc(J, M)
    f_bj = jax.jit(lambda q: R6.residual_rans(q, J, "bj"))
    f_vl = jax.jit(lambda q: R6.residual_rans(q, J, "vl"))
    R0 = float(jnp.linalg.norm(f_bj(U_init)))
    U = jnp.asarray(np.load(args.load)["U"])
    res = dict(R0=R0, ncell=M["nc"], wall=args.wall, cfl=args.cfl,
               r_bj_start=float(jnp.linalg.norm(f_bj(U))) / R0,
               r_vl_start=float(jnp.linalg.norm(f_vl(U))) / R0)
    print(f"ncell {M['nc']}  R0 {R0:.4e}  start: BJ {res['r_bj_start']:.4e}"
          f"  VL {res['r_vl_start']:.4e}", flush=True)

    def dump():
        with open(os.path.join(args.out, args.js), "w") as fh:
            json.dump(res, fh, indent=1, default=float)

    if args.stage in ("lts", "all"):
        L0 = F.fields(np.asarray(U), J, M)
        p0 = F.phis(L0, "vl")
        r0 = np.where(L0["gm"][..., None], L0["r"], np.nan)
        res["phi_start"] = dict(min=float(p0.min()), med=float(np.median(p0)),
                                max=float(p0.max()),
                                frac_gt1=float((p0 > 1).mean()))
        res["ratio_start"] = dict(
            pct=[float(x) for x in np.nanpercentile(r0, [1, 50, 99])],
            frac_neg=float(np.nanmean(r0 < 0)),
            frac_0_1=float(np.nanmean((r0 >= 0) & (r0 <= 1))),
            frac_gt1=float(np.nanmean(r0 > 1)))
        print(f"phi_vl min {p0.min():.4f} med {np.median(p0):.4f} "
              f"max {p0.max():.6f} >1 {(p0 > 1).mean():.2e}", flush=True)
        U, o = RC.run_explicit(U, J, R0, args.cfl, args.lts, args.tol,
                               every=500, tag="vl", lim="vl")
        res.update(steps=o["steps"], r_vl=o["r_rel"], t_lts=o["t"],
                   hist=[(n, round(r, 12)) for n, r in o["hist"]])
        tail = [r for _, r in o["hist"][-6:]]
        res["limit_cycle"] = bool(len(tail) > 3 and
                                  (max(tail) - min(tail)) > 0.05 * max(tail))
        print(f"LTS {o['steps']} steps  r_vl {o['r_rel']:.4e}  "
              f"cycle {res['limit_cycle']}  {o['t']:.0f}s", flush=True)
        np.savez_compressed(os.path.join(args.out, "state_vl.npz"),
                            U=np.asarray(U))
        dump()

    if args.stage in ("diag", "all"):
        if args.newton > 0 and float(jnp.linalg.norm(f_vl(U))) / R0 > args.tol:
            try:
                U, A, lu, on = RC.frozen_newton6(U, J, R0, "vl", args.tol,
                                                 args.newton, True, 96,
                                                 pt=args.pt, freeze=False)
                res["newton"] = dict(hist=on["hist"], r_rel=on["r_rel"],
                                     converged=on["converged"],
                                     fail=on.get("fail"))
                print(f"  newton: {['%.3e' % x for x in on['hist']]}  "
                      f"fail={on.get('fail')}", flush=True)
            except Exception as exc:
                res["newton_error"] = f"{type(exc).__name__}: {exc}"
                print(f"  newton failed: {res['newton_error']}", flush=True)
        res["r_vl_final"] = float(jnp.linalg.norm(f_vl(U))) / R0
        res["r_bj_at_vl"] = float(jnp.linalg.norm(f_bj(U))) / R0
        L0 = F.fields(np.asarray(U), J, M)
        p1 = F.phis(L0, "vl")
        res["phi_final"] = dict(min=float(p1.min()), med=float(np.median(p1)),
                                max=float(p1.max()),
                                frac_gt1=float((p1 > 1).mean()),
                                frac_ge_0999=float((p1 > 0.999).mean()),
                                frac_le_001=float((p1 < 1e-3).mean()))
        print(f"final: VL {res['r_vl_final']:.4e}   BJ at that state "
              f"{res['r_bj_at_vl']:.4e}   phi_vl max {p1.max():.4f}", flush=True)
        np.savez_compressed(os.path.join(args.out, "state_vl.npz"),
                            U=np.asarray(U))
        dump()

        # ---- diagnostics on the (possibly non-converged) end state --------
        try:
            Lm = F.fields(np.asarray(U), J, M)
            k, rmin, rsec = F.binding(Lm, "vl")
            act = np.isfinite(rmin)
            dk = np.abs(rmin)
            res["binding"] = dict(
                n_active=int(act.sum()),
                rmin_p=[float(x) for x in np.percentile(rmin[act], [1, 50, 99])],
                frac_within={f"{t:g}": float((dk[act] < t).mean())
                             for t in (1e-2, 1e-3, 1e-4, 1e-5)})
            res["census"] = RC.census(Lm, M, "vl", [1e-2, 1e-3, 1e-4])
            for row in res["census"]:
                print(f"  census tau {row['tau']:g}: {row['n_event']} events "
                      f"(interior {row['n_event_interior']}, cells "
                      f"{row['n_cell']})", flush=True)
            idn = RC.identity6(M, J, U, "vl", args.mmax, verbose=True)
            if idn is not None:
                res["identity"] = {kk: idn[kk] for kk in
                                   ("m", "pool", "rank_sum", "rank_dA",
                                    "fro_rel_delta", "frac_support", "supp_med",
                                    "off2_frac_med", "frac_event_sparse_fail")
                                   if kk in idn}
                res["events"] = idn.get("events", [])[:16]
                print(f"  identity m={idn['m']} pool={idn['pool']} "
                      f"rank_sum={idn['rank_sum']} rank_dA={idn.get('rank_dA')}",
                      flush=True)
                if idn["m"] >= 2:
                    de = RC.d_eta6(M, J, U, "vl", idn)
                    res["d_eta"] = {kk: de[kk] for kk in
                                    ("m", "eta", "offdiag_ratio", "cond",
                                     "t_jac", "t_lu", "nnz", "mem_mb")
                                    if kk in de}
                    res["d_eta"]["d"] = {kk: de["d"][kk] for kk in
                                         ("n", "med", "q10", "q90", "min",
                                          "max", "n_gt1")}
                    print(f"  d/eta: eta={de['eta']:.3g} "
                          f"cond={de['cond']['cond']:.3g} "
                          f"dmed={de['d']['med']:.3g}", flush=True)
            res["field"] = RC.field_diag(U, J, M)
            res["mass_balance"] = RC.mass_balance(U, J, M)
            print(f"  Fx={res['field']['Fx']:.5f} Fy={res['field']['Fy']:.5f} "
                  f"Mmax={res['field']['mach_max']:.4f} "
                  f"ident={res['mass_balance']['ident_rel_flow']:.2e}",
                  flush=True)
        except Exception as exc:
            res["diag_error"] = f"{type(exc).__name__}: {exc}"
            print(f"  diag failed: {res['diag_error']}", flush=True)
        dump()

        # ---- does the BJ limiter stay there? ------------------------------
        if args.exact_steps > 0:
            Ue, oe = RC.run_explicit(U, J, R0, args.cfl, args.exact_steps,
                                     args.tol, every=args.exact_steps,
                                     tag="bjfromvl", lim="bj")
            res["bj_run"] = dict(steps=oe["steps"], r_rel=oe["r_rel"],
                                 hist=[(n, round(r, 12)) for n, r in oe["hist"]])
            print(f"BJ {args.exact_steps} steps from the VL state -> "
                  f"{oe['r_rel']:.4e}", flush=True)
    res["t_all"] = time.perf_counter() - t00
    dump()
    print(f"total {res['t_all']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
