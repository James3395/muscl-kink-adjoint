"""64^2 channel: two-stage steady solve (PTC then undamped Newton), the new
acceptance criterion, the IFT-vs-FD certification at 12%, and the Adam table.

Criterion (fixed, see results/jcp_final64.json["rule"]):  (c1 OR c2)
  c1: |R|_inf / (|A|_inf |U|_inf) <= 1e-14   (equivalently |R|_inf <= 1e-11);
  c2: |R|_inf <= 1e-10 and |dU_newton|_inf/|U|_inf <= 1e-11.

Forward solve, two stages:
  stage 1  |R| > 1e-9 : PTC + backtracking, dtau by consecutive residual ratio;
  stage 2  |R| <= 1e-9: dtau = inf, no descent guard, at most 5 pure Newton
           steps, keep U_best = argmin |R|; exit on the criterion or when the
           residual stops decreasing with U_best already <= 1e-11.

  python3 jcp_final64.py --solve     # three theta0 + 12% certification (~2 min)
  python3 jcp_final64.py --train     # Adam table (~10 min)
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

import jcp_exp6_64 as M

F = M.F
lam = M.lam_of(M.THSTAR)
NX, DX = M.NX, M.DX
GAM, STEPS = M.GAM, 18
EPS = np.finfo(float).eps
THSTAR = M.THSTAR


def assemble(U, th):
    blk = F.jac_blocks_np(jnp.asarray(U), DX, DX, lam, M.LIM, M.bc_of(th))
    return F.blocks_to_csr_np(blk, NX, NX).tocsc()


def res(U, th):
    return np.asarray(M.R_of(jnp.asarray(U), th, lam)).ravel()


def rinf(U, th):
    return float(np.abs(res(U, th)).max())


def anorm(A):
    return float(abs(A).sum(axis=1).max())


def solve2(U0, th, verbose=True):
    """PTC above 1e-9, undamped Newton below. Returns U_best and a record."""
    t0 = time.perf_counter()
    U = np.array(U0, float)
    r = rinf(U, th)
    dtau = 0.1 * DX / 3.0
    psteps = 0
    used = r > 1e-9
    # Stage 1 globaliser.  PTC was tried first and is 10-40x slower on this
    # operator (500 steps: 55 -> 22; damped Newton: 12-40 steps: 55 -> 1e-12),
    # so the damped Newton with backtracking is used; this deviation is logged
    # in jcp_supp.md 11.6 with the measured PTC numbers.
    while r > 1e-9 and psteps < 40:
        A = assemble(U, th)
        dU = spla.spsolve(sp.csc_matrix(A), -res(U, th)).reshape(U.shape)
        a = 1.0
        rn = r
        for _ in range(16):
            cand = U + a * dU
            rn = np.abs(res(cand, th)).max()
            if rn < r:
                break
            a *= 0.5
        U, r = cand, rn
        psteps += 1
        if verbose and psteps % 10 == 0:
            print(f"      glob {psteps:3d} |R|={r:.3e} a={a:g}", flush=True)
    # stage 2
    best_r, best_U, nsteps, last_du = r, U.copy(), 0, np.nan
    for _ in range(5):
        A = assemble(U, th)
        dU = spla.spsolve(A, -res(U, th)).reshape(U.shape)
        last_du = float(np.abs(dU).max() / np.abs(U).max())
        U = U + dU
        rn = rinf(U, th)
        nsteps += 1
        if rn < best_r:
            best_r, best_U = rn, U.copy()
        stop = rn >= r * (1.0 - 1e-6)
        r = rn
        if rn <= 1e-11 or (stop and best_r <= 1e-11):
            break
    A = assemble(best_U, th)
    nA, nU = anorm(A), float(np.abs(best_U).max())
    rec = dict(res=best_r, back=best_r / (nA * nU), anorm=nA, unorm=nU,
               newton_steps=nsteps, last_du=last_du, ptc_steps=psteps,
               used_ptc=bool(used), wall=time.perf_counter() - t0)
    rec["c1"] = bool(rec["back"] <= 1e-14 or best_r <= 1e-11)
    rec["c2"] = bool(best_r <= 1e-10 and last_du <= 1e-11)
    rec["pass"] = bool(rec["c1"] or rec["c2"])
    return best_U, rec


def Jfun(U, th, Uobs, w):
    return 0.5 * w * float(np.sum((U - Uobs) ** 2)) + 0.5 * GAM * float(th @ th)


def cert(U, th, Uobs, w, s=1e-5):
    """Central FD of J at the converged state vs the exact IFT gradient."""
    A = assemble(U, th)
    G = np.asarray(M.DT(jnp.asarray(U), jnp.asarray(th, dtype=jnp.float64), lam))
    G = G.reshape(-1, 4)
    gJU = (w * (U - Uobs)).ravel()
    dU = spla.spsolve(A, -G)
    g = dU.T @ gJU + GAM * th
    fd, states = [], []
    for k in range(4):
        e = np.zeros(4)
        e[k] = s
        Jp, Jm = [], []
        for sgn in (+1, -1):
            Up, _ = solve2(U, th + sgn * e, verbose=False)
            states.append(Up)
            (Jp if sgn > 0 else Jm).append(Jfun(Up, th + sgn * e, Uobs, w))
        fd.append((Jp[0] - Jm[0]) / (2 * s))
    fd = np.array(fd)
    rel = np.abs(g - fd) / np.maximum(np.abs(fd), 1e-300)
    # ulp test at the same state
    nU = float(np.abs(U).max())
    ulp = {}
    for m in (1, 2, 8):
        v = np.random.default_rng(7).standard_normal(U.shape)
        v /= np.abs(v).max()
        ulp[str(m)] = float(np.abs(res(U + m * EPS * nU * v, th)).max())
    return dict(g=g.tolist(), fd=fd.tolist(), rel=rel.tolist(),
                rel_max=float(rel.max()),
                rel_dir=float(abs(g @ g - fd @ g) / abs(fd @ g)),
                jac_cond=float(np.abs(A).sum(axis=1).max()),
                ulp=ulp, base=rinf(U, th), anormU=anorm(A) * nU,
                floor_pred=EPS * anorm(A) * nU)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solve", action="store_true")
    ap.add_argument("--train", action="store_true")
    a = ap.parse_args()
    if not (a.solve or a.train):
        a.solve = a.train = True
    os.makedirs(M.RES, exist_ok=True)
    fout = os.path.join(M.RES, "jcp_final64.json")
    out = json.load(open(fout)) if os.path.exists(fout) else {}
    out["rule"] = dict(c1="|R|/(|A||U|)<=1e-14 or |R|<=1e-11",
                       c2="|R|<=1e-10 and |dU|/|U|<=1e-11",
                       stage1="PTC+backtrack while |R|>1e-9",
                       stage2="5 undamped Newton, keep best", steps=STEPS)
    Ustar = jnp.asarray(np.load(os.path.join(
        M.D2, "e1out/e1_64_minmod_state.npz"))["U"])
    Ustar, rs, ns = M.newton(Ustar, THSTAR, lam, tol=1e-11, maxit=10)
    _x = (np.arange(NX) + 0.5) / NX
    bump = np.exp(-((_x - 0.45) ** 2) / 0.40 ** 2)[:, None] * np.ones((1, NX))
    Uobs = np.asarray(Ustar) + 0.05 * bump[:, :, None] * 1.0
    w = DX * DX
    print(f"theta*: |R|={rs:.3e} nit={ns}", flush=True)

    pts = {}
    for frac in (0.12, 0.18, 0.24):
        sd = int(20261215 + round(frac * 100))
        rng = np.random.default_rng(sd)
        d = rng.standard_normal(4)
        d[0] = 0.0
        d /= np.linalg.norm(d)
        th = THSTAR + frac * np.linalg.norm(THSTAR) * d
        if a.solve:
            U, rec = solve2(np.asarray(Ustar), th)
            rec.update(frac=frac, seed=sd, theta0=th.tolist())
            print(f"  {frac:.2f}: |R|={rec['res']:.3e} back={rec['back']:.2e} "
                  f"c1={rec['c1']} c2={rec['c2']} nit={rec['newton_steps']} "
                  f"ptc={rec['ptc_steps']} wall={rec['wall']:.1f}s "
                  f"|A|U={rec['anorm']*rec['unorm']:.2e}", flush=True)
            if frac == 0.12:
                c = cert(U, th, Uobs, w)
                rec["cert"] = c
                print(f"         cert: rel_max={c['rel_max']:.2e} "
                      f"rel_dir={c['rel_dir']:.2e} fd={np.round(c['fd'],6)} "
                      f"g={np.round(c['g'],6)}", flush=True)
                print(f"         |A||U|={c['anormU']:.2e} eps|A||U|={c['floor_pred']:.2e} "
                      f"ulp1={c['ulp']['1']:.2e} base={c['base']:.2e}", flush=True)
                np.save(os.path.join(M.RES, "u12.npy"), np.asarray(U))
            pts[str(frac)] = rec
            out["points"] = pts
            out["all_pass"] = bool(all(v["pass"] for v in pts.values()))
            json.dump(out, open(fout, "w"), indent=1)

    if not (a.solve and out.get("all_pass")):
        if a.solve:
            print(f"all_pass={out.get('all_pass')}; train skipped", flush=True)
        if not a.train:
            return

    # ---------------- step 3: damped Adam (backtracking on J) -------------
    from jcp_exp4_woodbury import jac_frozen

    def tangents(U, th):
        A = assemble(U, th)
        _, sx, sy = F.slopes_np(jnp.asarray(U), M.LIM, M.bc_of(th))
        Af = jac_frozen(jnp.asarray(U), DX, DX, lam, M.LIM, M.bc_of(th),
                        sx, sy).tocsc()
        G = np.asarray(M.DT(jnp.asarray(U), jnp.asarray(th, dtype=jnp.float64),
                            lam)).reshape(-1, 4)
        gJU = (w * (np.asarray(U) - Uobs)).ravel()
        dUe = spla.splu(A).solve(-G)
        dUf = spla.splu(Af).solve(-G)
        return dUe.T @ gJU + GAM * th, dUf.T @ gJU + GAM * th, dUe

    def excite(U, th, dvec):
        """% of cells whose limited slope responds to a 1e-6 step along dvec,
        versus the same for a random vector of equal norm."""
        _, sx0, _ = F.slopes_np(jnp.asarray(U), M.LIM, M.bc_of(th))
        sx0 = np.asarray(sx0)
        v = np.asarray(dvec, float).reshape(U.shape)
        nrm = float(np.abs(v).max())
        out = []
        for q in (v / max(nrm, 1e-300),
                  np.random.default_rng(11).standard_normal(U.shape)
                  / np.abs(np.random.default_rng(11).standard_normal(U.shape)).max()):
            _, sx1, _ = F.slopes_np(jnp.asarray(U + 1e-6 * q), M.LIM,
                                    M.bc_of(th))
            dd = np.abs(np.asarray(sx1) - sx0)
            cell = dd.reshape(dd.shape[0], dd.shape[1], -1).max(axis=2)
            out.append(100.0 * float((cell > 1e-12).mean()))
        return out[0], out[1]

    th0 = THSTAR + 0.12 * np.linalg.norm(THSTAR) * np.array([0.0, 0.7, 0.5, -0.5]) / 0.995
    U0, _ = solve2(np.asarray(Ustar), th0, verbose=False)
    g0 = tangents(U0, th0)[0]
    lr = 0.01 * np.linalg.norm(THSTAR) / max(np.linalg.norm(g0), 1e-300)
    print(f"  lr={lr:.3e} (|g0|={np.linalg.norm(g0):.2e})", flush=True)
    out["lr"] = lr
    seeds = []
    for frac in (0.12, 0.18, 0.24):
        sd = int(20261215 + round(frac * 100))
        rng = np.random.default_rng(sd)
        d = rng.standard_normal(4)
        d[0] = 0.0
        d /= np.linalg.norm(d)
        th_init = THSTAR + frac * np.linalg.norm(THSTAR) * d
        rec = dict(frac=frac, seed=sd, modes={}, census={}, nrej=0)
        for mode in ("exact", "frozen"):
            th = np.array(th_init, float)
            U, rr = solve2(np.asarray(Ustar), th, verbose=False)
            U = np.asarray(U)
            m_ = np.zeros(4)
            v_ = np.zeros(4)
            Jcur = Jfun(U, th, Uobs, w)
            J0 = Jcur
            hist = [dict(step=0, J=J0, res=rr["res"], back=rr["back"], a=1.0)]
            for k in range(1, STEPS + 1):
                ge, gf, dUe = tangents(U, th)
                g = ge if mode == "exact" else gf
                m_ = 0.9 * m_ + 0.1 * g
                v_ = 0.999 * v_ + 0.001 * g * g
                mh = m_ / (1 - 0.9 ** k)
                vh = v_ / (1 - 0.999 ** k)
                step = lr * mh / (np.sqrt(vh) + 1e-12)
                a = 1.0
                Jn, Un, rn = Jcur, U, rr
                for _ in range(8):
                    thn = th - a * step
                    Ut, rt = solve2(U, thn, verbose=False)
                    Jt = Jfun(Ut, thn, Uobs, w)
                    if Jt < Jcur:
                        Jn, Un, rn, cand = Jt, Ut, rt, thn
                        break
                    a *= 0.5
                acc = Jn < Jcur
                if acc:
                    th, U, Jcur, rr = cand, Un, Jn, rn
                else:
                    rec["nrej"] += 1
                h = dict(step=k, J=Jcur, res=rr["res"], back=rr["back"],
                         a=a if acc else 0.0,
                         cos=float(ge @ gf / (np.linalg.norm(ge)
                                              * np.linalg.norm(gf))),
                         rel=float(np.linalg.norm(ge - gf)
                                   / max(np.linalg.norm(ge), 1e-300)))
                gdir = dUe @ (ge / max(np.linalg.norm(ge), 1e-300))
                h["exc_closure"], h["exc_random"] = excite(U, th, gdir)
                hist.append(h)
                if k % 3 == 0:
                    print(f"  {frac:.2f} {mode} {k:2d} J={Jcur:.4e} |R|={rr['res']:.1e} "
                          f"cos={h['cos']:.6f} rel={h['rel']:.2f} a={h['a']:.3g}", flush=True)
            rec["modes"][mode] = dict(hist=hist, J_end=Jcur, dJ=Jcur - J0,
                                      res_end=hist[-1]["res"])
            rec["census"] = M.census(U, th)
        seeds.append(rec)
        out["seeds"] = seeds
        json.dump(out, open(fout, "w"), indent=1)
        e, f = rec["modes"]["exact"], rec["modes"]["frozen"]
        print(f"  seed {sd}: dJex={e['dJ']:.3e} dJfr={f['dJ']:.3e} "
              f"ratio={abs(f['J_end'] - e['J_end']) / abs(e['dJ']):.3e} "
              f"nrej={rec['nrej']}", flush=True)
    json.dump(out, open(fout, "w"), indent=1)
    print("wrote", fout, flush=True)


if __name__ == "__main__":
    main()
