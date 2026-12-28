"""Adaptive per-cell limiter-branch freeze on the 5.2k LS-59 RANS state.

Idea: the |R|/|R0| ~ 2e-3 floor is believed to be limiter chatter (a few cells
flipping the active min-ratio face / phi=1 clip between pseudo-time steps).  So

  1. measure which (cell, component) actually chatter: run LTS and track the
     min/max of phi over a window;
  2. for exactly that set, replace phi by the tangent line of the branch the
     state is currently on (F._apply_ov, barth-jespersen mode), which is smooth;
  3. LTS + Newton on the smoothed residual;
  4. re-freeze (adaptive) up to --rounds times from the new state;
  5. evaluate the *exact* residual (ov=None) at the result: a true root of the
     original problem requires both |R| small and the frozen branch to be the
     branch the exact limiter would pick.

  python3 freeze_auto.py --load /workspace/rans_pilot/auto2/state_lts.npz
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import jax
import jax.numpy as jnp

import fvm2d_unstr as F
import fvm3_cascade as C
import fvm_rans as R6
import rans_cascade as RC

NC = 6


def build(nwall, hw, hmax, wall, seed, jitter):
    M = C.make_cascade_mesh(n_wall=nwall, h_wall=hw, h_max=hmax, growth=0.11,
                            jitter=jitter, seed=seed, verbose=False)
    M["dw"] = RC.wall_distance(M)
    J = RC.pack6_casc(M)
    J["wall_model"] = wall
    J["_M"] = M
    J["_A2"] = RC.cell_support(M)
    J["_color"] = RC.color_cells(J["_A2"])
    J["smeps"] = 1e-2
    F.ghosts = RC.ghosts6_casc
    R6.ghosts6 = RC.ghosts6_casc
    return M, J


def make_ov(Lm, mask, mode="const"):
    """Freeze phi on `mask` (nc,NC).

    mode='const' : phi = its current value (bounded in [0,1], smooth residual).
    mode='branch': tangent line of the active branch,
      k* = argmin_k r,  r_k* >= 1 -> phi = 1,  r_k* <= 0 -> phi = 0,
      else phi = r_k* = dU_c/(g_c.d)  (affine in U for frozen g).
    """
    nc = mask.shape[0]
    r = np.array(Lm["r"], float)
    G = np.array(Lm["G"], float)
    r = np.where(np.isfinite(r), r, 1e30)
    phi0 = np.clip(r.min(axis=1), 0.0, 1.0)          # current phi_bj
    alpha = np.zeros((nc, NC))
    beta = np.zeros((nc, NC))
    cc = phi0.copy() if mode == "const" else np.zeros((nc, NC))
    ksel = np.zeros((nc, NC), np.int32)
    if mode == "branch":
        for c in range(NC):
            idx = np.nonzero(mask[:, c])[0]
            if idx.size == 0:
                continue
            kk = np.argmin(r[idx, :, c], axis=1)
            rv = r[idx, kk, c]
            Gv = G[idx, kk, c]
            ksel[idx, c] = kk
            flat = rv >= 1.0
            zero = rv <= 0.0
            ratio = ~(flat | zero)
            cc[idx[flat], c] = 1.0
            cc[idx[zero], c] = 0.0
            ok = ratio & (np.abs(Gv) > 1e-4)
            ij = idx[ok]
            alpha[ij, c] = 1.0 / Gv[ok]
            beta[ij, c] = -rv[ok] / Gv[ok]
            cc[ij, c] = rv[ok]
            bad = ratio & ~ok                      # degenerate: hold the value
            cc[idx[bad], c] = np.clip(rv[bad], 0.0, 1.0)
    return (jnp.asarray(mask), jnp.asarray(alpha), jnp.asarray(beta),
            jnp.asarray(cc), jnp.ones((nc, NC)), jnp.ones((nc, NC)),
            jnp.asarray(ksel), 0)


def phi_exact(U, J):
    f = jax.jit(lambda q: R6.limiter6(
        jnp.concatenate([q, R6.ghosts6(q, J)], axis=0), J, "bj")[1])
    return np.asarray(f(U))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", required=True)
    ap.add_argument("--out", default="/workspace/rans_pilot/fa")
    ap.add_argument("--nwall", type=int, default=128)
    ap.add_argument("--hw", type=float, default=0.010)
    ap.add_argument("--hmax", type=float, default=0.045)
    ap.add_argument("--jitter", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--wall", default="auto")
    ap.add_argument("--det-steps", type=int, default=400)
    ap.add_argument("--det-every", type=int, default=5)
    ap.add_argument("--thr", type=float, default=1e-3,
                    help="phi peak-to-peak that counts as chattering")
    ap.add_argument("--win", type=int, default=25,
                    help="sliding window (phi snapshots) for the chatter test")
    ap.add_argument("--mode", default="const", choices=["const", "branch"],
                    help="freeze phi to its value, or to the branch tangent")
    ap.add_argument("--lts", type=int, default=1000)
    ap.add_argument("--cfl", type=float, default=0.8)
    ap.add_argument("--newton", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--pt", type=float, default=5.0)
    ap.add_argument("--grow", type=float, default=3.0)
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t_all = time.perf_counter()
    M, J = build(args.nwall, args.hw, args.hmax, args.wall, args.seed,
                 args.jitter)
    f_ex = jax.jit(lambda q: R6.residual_rans(q, J, "bj"))
    U_init = RC.init_state_casc(J, M)
    R0 = float(jnp.linalg.norm(f_ex(U_init)))
    U = jnp.asarray(np.load(args.load)["U"])
    res = dict(R0=R0, ncell=M["nc"], wall=args.wall, thr=args.thr,
               r_start=float(jnp.linalg.norm(f_ex(U))) / R0, rounds=[])
    print(f"ncell {M['nc']}  R0 {R0:.4e}  r_start {res['r_start']:.4e}",
          flush=True)

    def share(U):
        R = np.asarray(f_ex(U))
        nc2 = np.sum(R ** 2, axis=1)
        bw = np.unique(M["own"][M["bwall"]])
        m = np.zeros(M["nc"], bool)
        m[bw] = True
        return float(nc2[m].sum() / nc2.sum()), float(np.linalg.norm(R))

    def stepper(f, U, n, cfl):
        dt = RC.lts(U, J, cfl)[:, None]
        for i in range(n):
            if i % 200 == 0:
                dt = RC.lts(U, J, cfl)[:, None]
            u1 = R6.stage(U, f(U), dt, J)
            u2 = R6.enforce(0.75 * U + 0.25 * R6.stage(u1, f(u1), dt, J), J)
            U = R6.enforce((1.0 / 3.0) * U + (2.0 / 3.0)
                           * R6.stage(u2, f(u2), dt, J), J)
            if i % 50 == 0 and not bool(jnp.all(jnp.isfinite(U))):
                return None
        return U

    for rd in range(args.rounds):
        # ---- 1. detect chattering (cell, comp) -------------------------
        pmin = np.full((M["nc"], NC), 1e9)
        pmax = np.full((M["nc"], NC), -1e9)
        win = []
        actmax = np.zeros((M["nc"], NC))
        mask = np.zeros((M["nc"], NC), bool)
        dt = RC.lts(U, J, args.cfl)[:, None]
        for i in range(args.det_steps):
            if i % 200 == 0:
                dt = RC.lts(U, J, args.cfl)[:, None]
            if i % args.det_every == 0:
                ph = phi_exact(U, J)
                pmin = np.minimum(pmin, ph)
                pmax = np.maximum(pmax, ph)
                win.append(ph)
                if len(win) > args.win:
                    win.pop(0)
                if len(win) == args.win:
                    Wst = np.stack(win)
                    act = np.abs(np.diff(Wst, axis=0)).sum(axis=0)
                    net = np.abs(Wst[-1] - Wst[0])
                    actmax = np.maximum(actmax, act)
                    # oscillation = lots of path length, little net change
                    mask |= (act > 5.0 * net + 1e-6) & (act > args.thr)
            u1 = R6.stage(U, f_ex(U), dt, J)
            u2 = R6.enforce(0.75 * U + 0.25 * R6.stage(u1, f_ex(u1), dt, J), J)
            U = R6.enforce((1.0 / 3.0) * U + (2.0 / 3.0)
                           * R6.stage(u2, f_ex(u2), dt, J), J)
        r_now = float(jnp.linalg.norm(f_ex(U))) / R0
        sh, _ = share(U)
        info = dict(round=rd, r_after_detect=r_now, wall_share=sh,
                    n_chatter_cells=int(mask.any(axis=1).sum()),
                    n_chatter_pairs=int(mask.sum()),
                    per_comp=[int(mask[:, c].sum()) for c in range(NC)],
                    ptp_p50=float(np.median(actmax[mask])) if mask.any() else 0.0,
                    ptp_p99=float(np.percentile(actmax, 99)),
                    window=args.win, mode=args.mode)
        print(f"[rd {rd}] detect: {info['n_chatter_cells']} cells / "
              f"{info['n_chatter_pairs']} (cell,comp) chatter (> {args.thr:g}), "
              f"per comp {info['per_comp']}, r {r_now:.4e}, wall {sh:.1%}",
              flush=True)

        # ---- 2. freeze + smooth descent --------------------------------
        Lm = F.fields(np.asarray(U), J, M)
        ov = make_ov(Lm, mask, args.mode)
        f_ov = jax.jit(lambda q: R6.residual_rans(q, J, "bj", ov))
        t0 = time.perf_counter()
        U = stepper(f_ov, U, args.lts, args.cfl)
        if U is None:
            info["fail"] = "NaN in frozen LTS"
            print(f"[rd {rd}] frozen LTS diverged (NaN)", flush=True)
            res["rounds"].append(info)
            break
        r_lts = float(jnp.linalg.norm(f_ov(U))) / R0
        sh_lts, r_ex_lts = share(U)
        info.update(r_frozen_lts=r_lts, r_exact_lts=r_ex_lts / R0,
                    wall_share_lts=sh_lts, t_lts=time.perf_counter() - t0)
        print(f"[rd {rd}] frozen LTS {args.lts}: |R_frozen|/|R0| {r_lts:.4e}"
              f"  exact {r_ex_lts / R0:.4e}  wall {sh_lts:.1%}"
              f"  {time.perf_counter() - t0:.0f}s", flush=True)

        # ---- 3. Newton on the frozen branch ----------------------------
        hist = []
        p = args.pt
        for it in range(args.newton):
            R = np.asarray(f_ov(U)).ravel()
            rn = float(np.linalg.norm(R) / R0)
            hist.append(rn)
            if it % 5 == 0 or rn <= args.tol:
                print(f"[rd {rd}] newton {it:2d} |R|/|R0|={rn:.4e} pt={p:.2g}",
                      flush=True)
            if rn <= args.tol:
                break
            t0 = time.perf_counter()
            A = RC.jac_colored(U, J, "bj", ov).tocsc()
            t_j = time.perf_counter() - t0
            dtv = np.asarray(R6.dt_lts(U, J)) * p
            A = (A - sp.diags(
                np.repeat(1.0 / np.maximum(dtv, 1e-30), NC))).tocsc()
            try:
                lu = spla.splu(A)
            except RuntimeError as exc:
                info["fail"] = f"splu: {exc}"
                break
            dU = -lu.solve(R).reshape(M["nc"], NC)
            a = 1.0
            for _ in range(12):
                Un = R6.enforce(U + a * jnp.asarray(dU), J)
                rnn = float(jnp.linalg.norm(np.asarray(f_ov(Un)).ravel()) / R0)
                if rnn < rn:
                    break
                a *= 0.5
            U = Un
            if a < 0.25:
                p = max(p * 0.3, 1e-3)
            elif a >= 1.0:
                p = min(p * args.grow, 1e6)
            info.setdefault("t_jac", []).append(t_j)
        info["newton_hist"] = hist
        r_new = float(jnp.linalg.norm(f_ov(U))) / R0
        sh_n, r_ex_n = share(U)
        d = RC.field_diag(U, J, M)
        info.update(r_frozen=r_new, r_exact=r_ex_n / R0, wall_share=sh_n,
                    Fx=d["Fx"], Fy=d["Fy"], mach_max=d["mach_max"],
                    yplus=d["yplus"], n_frozen=int(mask.sum()))
        print(f"[rd {rd}] newton done: frozen {r_new:.4e}  exact "
              f"{r_ex_n / R0:.4e}  wall {sh_n:.1%}  Fx {d['Fx']:.4f} "
              f"Fy {d['Fy']:.4f} Mmax {d['mach_max']:.3f}", flush=True)
        res["rounds"].append(info)
        np.savez_compressed(os.path.join(args.out, f"state_rd{rd}.npz"),
                            U=np.asarray(U), mask=mask)
        with open(os.path.join(args.out, "freeze_auto.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=float)
        if r_new <= args.tol or r_ex_n / R0 <= args.tol:
            break
        # adaptive: next round re-detects on the new state and freezes afresh

    if U is not None:
        res["r_final_frozen"] = float(jnp.linalg.norm(f_ov(U))) / R0
        res["r_final_exact"] = float(jnp.linalg.norm(f_ex(U))) / R0
        np.savez_compressed(os.path.join(args.out, "state_final.npz"),
                            U=np.asarray(U))
    else:
        res["r_final_frozen"] = res["r_final_exact"] = float("nan")
    res["wall_s"] = time.perf_counter() - t_all
    res["peak_mb"] = R6.peak_mb()
    with open(os.path.join(args.out, "freeze_auto.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("r_final_frozen", "r_final_exact",
                                          "wall_s", "peak_mb")}, indent=1,
                     default=float), flush=True)


if __name__ == "__main__":
    main()
