"""Table 10 candidate row: the 2D 24x12 closure-training run, made auditable.

Only the learning rate is varied (the user's allowed knob).  Every algorithmic
piece is imported unchanged from closure_train2d.py:

    Solver2.solve / newton      semismooth Newton, tol 1e-12, maxit 20
    grads                       exact = one-sided IFT (D masked at poles),
                                frozen = A0 only
    adam                        Adam, 15 steps, the same update
    fd_grad                     central difference, h = 1e-5

What this driver adds is *recording*: the per-step residual that closure_train2d
computes but does not save, plus the endpoint audit both at the state the
criterion uses (a cold S.solve(th1)) and at the state the trajectory actually
produced (warm, already converged).  No threshold, no update rule, no branch
rule is touched.

  python3 closure2d_table.py --lr 0.001
  python3 closure2d_table.py --lr 0.0005
"""
import argparse
import json
import os
import time

import numpy as np

import closure_train2d as C

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SEEDS = (20261215, 20261216, 20261217)
RES_TOL = 1e-8          # "clean step": |R| <= 1e-8 (asked: 1e-10 order)
FD_TOL = 1e-3           # "certified": tangent vs central FD


def one_seed(S, P, thr, Uref, Uobs, gam, sd, lr, steps):
    rng = np.random.default_rng(sd)
    th0 = thr + 0.4 * rng.standard_normal(4)
    rec = dict(seed=sd, theta0=th0.tolist(), modes={})
    for mode in ("exact", "frozen"):
        th_f, U_f, hist = C.adam(S, th0, Uobs, P, gam, mode, steps, lr,
                                 Uinit=Uref)
        cos = [C.cos(np.array(h["g_exact"]), np.array(h["g_frozen"]))
               for h in hist]
        rel = [float(np.linalg.norm(np.array(h["g_frozen"])
                                    - np.array(h["g_exact"]))
                     / max(np.linalg.norm(np.array(h["g_exact"])), 1e-300))
               for h in hist]
        sw = [0] + [int((np.array(hist[i]["active"], bool)
                         != np.array(hist[i - 1]["active"], bool)).sum())
                    for i in range(1, len(hist))]
        # endpoint audit, same criterion as closure_train2d.run(): a cold solve
        th1 = np.array(th_f)
        s1 = S.solve(th1)
        ge1, gf1, _, _, _ = C.grads(S, th1, s1["U"], Uobs, P, gam)
        gfd1 = C.fd_grad(S, th1, Uobs, P, gam, U0=s1["U"])
        # same audit at the state the trajectory actually ended on
        ge2, gf2, _, _, _ = C.grads(S, th1, U_f, Uobs, P, gam)
        gfd2 = C.fd_grad(S, th1, Uobs, P, gam, U0=U_f)
        rec["modes"][mode] = dict(
            theta=th_f.tolist(), J0=hist[0]["J"], J=hist[-1]["J"],
            cos=cos, rel=rel, switch=sw,
            active=[int(np.sum(h["active"])) for h in hist],
            res=[h["res"] for h in hist],
            J_hist=[h["J"] for h in hist],
            rel_K=[h["rel_K"] for h in hist],
            dU_rel=[h["dU_rel"] for h in hist],
            res_max=float(max(h["res"] for h in hist)),
            n_bad=int(sum(h["res"] > RES_TOL for h in hist)),
            end_cold=dict(res=s1["res"],
                          rel_exact=float(np.linalg.norm(ge1 - gfd1)
                                          / np.linalg.norm(gfd1)),
                          rel_frozen=float(np.linalg.norm(gf1 - gfd1)
                                           / np.linalg.norm(gfd1))),
            end_warm=dict(res=hist[-1]["res"],
                          rel_exact=float(np.linalg.norm(ge2 - gfd2)
                                          / np.linalg.norm(gfd2)),
                          rel_frozen=float(np.linalg.norm(gf2 - gfd2)
                                           / np.linalg.norm(gfd2))))
        m = rec["modes"][mode]
        print(f"  seed {sd} {mode:6s} lr={lr:g} J0={m['J0']:.3e} J={m['J']:.3e} "
              f"|R|max={m['res_max']:.2e} bad={m['n_bad']:2d}/{len(m['res'])} "
              f"cos_min={min(cos):.7f} rel=[{min(rel):.2e},{max(rel):.2e}] "
              f"cold(end)={m['end_cold']['res']:.2e} "
              f"FD(exact)={m['end_cold']['rel_exact']:.2e} "
              f"| warm(end)={m['end_warm']['res']:.2e} "
              f"FD={m['end_warm']['rel_exact']:.2e}", flush=True)
    e, f = rec["modes"]["exact"], rec["modes"]["frozen"]
    rec["dJ"] = f["J"] - e["J"]
    rec["dJ_rel"] = rec["dJ"] / max(abs(e["J0"] - e["J"]), 1e-300)
    rec["cos_min"] = float(min(min(e["cos"]), min(f["cos"])))
    rec["rel_range"] = [float(min(min(e["rel"]), min(f["rel"]))),
                        float(max(max(e["rel"]), max(f["rel"])))]
    rec["res_max"] = float(max(e["res_max"], f["res_max"]))
    rec["n_bad"] = int(e["n_bad"] + f["n_bad"])
    rec["end_cold_res"] = float(max(e["end_cold"]["res"], f["end_cold"]["res"]))
    rec["end_warm_res"] = float(max(e["end_warm"]["res"], f["end_warm"]["res"]))
    rec["end_cold_fd"] = float(max(e["end_cold"]["rel_exact"],
                                   f["end_cold"]["rel_exact"]))
    rec["end_warm_fd"] = float(max(e["end_warm"]["rel_exact"],
                                   f["end_warm"]["rel_exact"]))
    rec["clean"] = bool(rec["n_bad"] == 0
                        and rec["end_warm_res"] <= 1e-10
                        and rec["end_warm_fd"] <= FD_TOL)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--nx", type=int, default=24)
    ap.add_argument("--ny", type=int, default=12)
    ap.add_argument("--pe", type=float, default=3.0)
    ap.add_argument("--lim", default="vl")
    ap.add_argument("--gam", type=float, default=1e-4)
    ap.add_argument("--tag", default="closure2d")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    P = C.build(nx=args.nx, ny=args.ny, pe=args.pe, lim=args.lim)
    S = C.Solver2(P)
    thr = np.array([0.5, 0.4, 0.8, 0.4])
    t0 = time.perf_counter()
    ref = S.solve(thr)
    Uobs = ref["U"]
    print(f"reference |R|={ref['res']:.2e} nit={ref['nit']} nfloor="
          f"{int((ref['phi'] < 1e-6).sum())}/{P['n']}", flush=True)
    out = dict(setup=dict(nx=args.nx, ny=args.ny, pe=args.pe, cells=P["n"],
                          lim=args.lim, steps=args.steps, lr=args.lr,
                          gam=args.gam, theta_ref=thr.tolist(),
                          seeds=list(SEEDS), solver="closure_train2d.py "
                          "(tol 1e-12, maxit 20, warm start from theta_ref)"),
               ref=dict(res=ref["res"], nit=ref["nit"]),
               seeds=[])
    for sd in SEEDS:
        out["seeds"].append(one_seed(S, P, thr, ref["U"], Uobs, args.gam, sd,
                                     args.lr, args.steps))
    out["usable"] = bool(all(r["clean"] for r in out["seeds"]))
    out["t"] = time.perf_counter() - t0
    path = os.path.join(RES, f"{args.tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"usable={out['usable']}  wrote {path}  ({out['t']:.1f}s)")


if __name__ == "__main__":
    main()
