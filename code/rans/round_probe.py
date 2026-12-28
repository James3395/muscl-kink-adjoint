"""Rounding-amplification probe on the 5.2k LS-59 RANS state.

Two twins of the same state, one perturbed by 1e-14 relative (deterministic
pseudo-random), each advanced with the same production exact-limiter LTS
(`rans_cascade.run_explicit`, CFL 0.8, SSP-RK3 + positivity floor).

If the residual-norm gap goes from ~1e-14 to O(0.1) within a few hundred steps,
the |R| floor is set by cond(A)*eps_mach, not by the limiter.

  python3 round_probe.py --load /workspace/rans_pilot/smooth/state_eps0.001.npz
"""
import argparse
import json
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
    ap.add_argument("--load", default="/workspace/rans_pilot/smooth/state_eps0.001.npz")
    ap.add_argument("--out", default="/workspace/rans_pilot/smooth/round_probe.json")
    ap.add_argument("--nwall", type=int, default=128)
    ap.add_argument("--hw", type=float, default=0.010)
    ap.add_argument("--hmax", type=float, default=0.045)
    ap.add_argument("--wall", default="auto")
    ap.add_argument("--cfl", type=float, default=0.8)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--rel", type=float, default=1e-14)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    M = C.make_cascade_mesh(n_wall=args.nwall, h_wall=args.hw, h_max=args.hmax,
                            growth=0.11, jitter=0.05, seed=7, verbose=False)
    M["dw"] = RC.wall_distance(M)
    J = RC.pack6_casc(M)
    J["wall_model"] = args.wall
    J["_M"] = M
    F.ghosts = RC.ghosts6_casc
    R6.ghosts6 = RC.ghosts6_casc

    st = np.load(args.load, allow_pickle=False)
    U0 = jnp.asarray(st["U"])
    f_ex = jax.jit(lambda q: R6.residual_rans(q, J, "bj"))
    R0 = float(jnp.linalg.norm(f_ex(U0)))
    print(f"[probe] state {args.load}  |R(U0)| = {R0:.6e}  nc = {U0.shape[0]}",
          flush=True)

    rng = np.random.default_rng(args.seed)
    pert = (1.0 + args.rel * rng.standard_normal(U0.shape)).astype(np.float64)
    Ua = U0
    Ub = U0 * jnp.asarray(pert)

    t0 = time.perf_counter()
    Ua, oa = RC.run_explicit(Ua, J, R0, args.cfl, args.steps, 0.0,
                             every=args.every, tag="A", lim="bj")
    Ua, ra = Ua, oa["hist"]
    Ub, ob = RC.run_explicit(Ub, J, R0, args.cfl, args.steps, 0.0,
                             every=args.every, tag="B", lim="bj")
    rb = ob["hist"]
    dt_run = time.perf_counter() - t0

    hist = []
    for (n, a), (_, b) in zip(ra, rb):
        hist.append(dict(step=n, ra=a, rb=b,
                         d_rel=abs(b - a) / max(a, 1e-300)))
    for h in hist:
        print(f"[probe] {h['step']:5d}  r_a={h['ra']:.6e}  r_b={h['rb']:.6e}"
              f"  d|R|/|R|={h['d_rel']:.3e}", flush=True)
    du = float(jnp.linalg.norm(Ub - Ua) / jnp.linalg.norm(Ua))
    g = (np.log(max(hist[-1]["d_rel"], 1e-300) / max(hist[1]["d_rel"], 1e-300))
         / max(hist[-1]["step"] - hist[1]["step"], 1))
    out = dict(load=args.load, rel_pert=args.rel, seed=args.seed,
               steps=args.steps, cfl=args.cfl, wall=args.wall, R0=R0,
               hist=hist, du_rel_end=du, t_run=dt_run,
               growth_per_step=float(np.exp(g)),
               band=[min(h["ra"] for h in hist[1:]),
                     max(h["ra"] for h in hist[1:])])
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[probe] growth/step {np.exp(g):.4f}   dU/U {du:.3e}   "
          f"band [{out['band'][0]:.2e},{out['band'][1]:.2e}]   "
          f"{dt_run:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
