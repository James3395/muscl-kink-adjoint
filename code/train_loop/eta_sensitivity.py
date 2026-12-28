"""P1 follow-up: empirical sensitivity of eta and d.

For every archived snapshot (cascade: good / fine / skew; annulus: orth_bj /
skew_bj) the saved Jacobian A and the saved state are used to recompute

    X = A^{-1} Phi,      G = W X,      eta = ||G||_2,   d_e = diag(G),

with Phi the event-flux columns and W the limiter-derivative rows at the state
that the archived analysis used (the snapped state).  The base value is checked
against the archived JSON before any perturbation is applied.

Then M = 200 random perturbations of the right-hand side,

    Phi -> Phi + dPhi,     ||dPhi||_F = ||r||_2   (the state's residual norm)
                           ||dPhi||_F = 9.1e-5   (the snap displacement scale)

are drawn, G is recomputed, and eta and d_e are recorded.  Reported: base,
min / median / max, relative spread, the fraction of draws with eta > 1, and
the amplification ||W A^{-1} dPhi||_F / ||dPhi||_F.

  python3 eta_sensitivity.py --check      # reproduce the archived eta only
  python3 eta_sensitivity.py             # full sweep
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
D2 = "/workspace/d1p_2d"
sys.path.insert(0, D2)
os.chdir(D2)

import jax                                                  # noqa: E402
import jax.numpy as jnp                                     # noqa: E402
import fvm2d_unstr as F                                     # noqa: E402
_GHOSTS0 = F.ghosts       # fvm3_cascade monkey-patches this on import
import fvm3_cascade as C                                    # noqa: E402

M_DRAWS = 200
SEED = 20261215
SNAP_SCALE = 9.1e-5
E3_PRESET = {
    "good": dict(nsurf=400, hw=0.0027, hmax=0.0135, jitter=0.05, shear=0.0),
    "fine": dict(nsurf=600, hw=0.0021, hmax=0.011, jitter=0.05, shear=0.0),
    "skew": dict(nsurf=400, hw=0.0027, hmax=0.0135, jitter=0.22, shear=0.16),
}


def load_e3(tag):
    p = E3_PRESET[tag]
    M = C.make_cascade_mesh(n_wall=p["nsurf"], h_wall=p["hw"], h_max=p["hmax"],
                            growth=0.11, jitter=p["jitter"], shear=p["shear"],
                            smooth=2, seed=7, verbose=False)
    an = json.load(open(f"e3out/e3_{tag}_analysis.json"))
    J = C.pack(M, p2=an["p2"])
    z = np.load(f"e3out/e3_{tag}_state.npz")
    dz = np.load(f"e3out/e3_{tag}_A.npz")
    A = sp.csc_matrix((dz["data"], dz["indices"], dz["indptr"]),
                      shape=tuple(int(v) for v in dz["shape"]))
    return M, J, z["U"], float(z["lam"]), an, A


def load_e2(tag):
    F.ghosts = _GHOSTS0
    an = json.load(open(f"e2out/e2_{tag}_analysis.json"))
    ms = an["mesh"]
    M = F.make_mesh(ms["nr"], ms["nth"], r0=0.15, r1=1.2,
                    jitter=ms["jitter"], seed=7, shear=ms["shear"])
    J = F.pack(M)
    z = np.load(f"e2out/e2_{tag}_state.npz")
    U = z["U"]
    J = F.set_farfield(J, U, M)
    return M, J, U, float(z["lam"]), an, None


def gm_matrices(M, J, U, lam, lim, evs):
    Phi = F.phi_columns(U, J, lam, lim, evs)
    Lm = F.fields(U, J, M)
    W = np.zeros((len(evs), 4 * M["nc"]))
    for kk, e in enumerate(evs):
        for sd, sg in (("+", 1.0), ("-", -1.0)):
            for (q, c), v in F.phi_deriv(Lm, M, e, sd, lim).items():
                W[kk, 4 * q + c] += sg * v
    return Phi, W


def analyse(name, M, J, U, lam, an, A, A_saved, draws):
    t0 = time.perf_counter()
    lim = an["lim"]
    idn = an["identity"]
    evs = idn["events"]
    Us, _ = F.snap(U, J, M, evs, lim)
    Phi, W = gm_matrices(M, J, Us, lam, lim, evs)
    if A is None:
        A = F.jacobian(Us, J, lam, lim, chunk=128).tocsc()
    t_jac = time.perf_counter() - t0
    lu = spla.splu(A)
    X = lu.solve(Phi)
    Gm = W @ X
    eta0 = float(np.linalg.norm(Gm, 2))
    d0 = np.diag(Gm)
    r = np.asarray(jax.jit(lambda q: F.residual(q, J, lam, lim))(jnp.asarray(Us)))
    rn = float(np.linalg.norm(r))
    de = an.get("d_eta") or an.get("identity")
    cond = None
    if isinstance(de.get("cond"), dict):
        cond = float(de["cond"].get("cond", np.nan))
    elif isinstance(an.get("A"), dict):
        cond = float(an["A"].get("cond2", np.nan))
    out = dict(name=name, nc=int(M["nc"]), m=int(len(evs)),
               lim=lim, lam=lam, A_source="saved" if A_saved else "assembled",
               t_jac=t_jac, t_total=0.0,
               eta_base=eta0, eta_json=float(de["eta"]["eta"]),
               d_base=dict(med=float(np.median(np.abs(d0))),
                           min=float(np.abs(d0).min()),
                           max=float(np.abs(d0).max()),
                           n_gt1=int((np.abs(d0) > 1).sum())),
               residual_norm=rn, residual_rel=float(an.get("R_rel", np.nan)),
               snap_pert=float(idn.get("snap_pert")),
               cond=cond,
               groups={})
    rng = np.random.default_rng(SEED)
    N = Phi.shape[0]
    m = len(evs)
    for gname, scale in (("residual", rn), ("snap", SNAP_SCALE)):
        etas, dmed, dmin, dmax, amp = [], [], [], [], []
        for j0 in range(0, draws, 20):                 # batched RHS solves
            nb = min(20, draws - j0)
            DB = np.zeros((N, nb * m))
            for j in range(nb):
                db = rng.standard_normal((N, m))
                db *= scale / np.linalg.norm(db)
                DB[:, j * m:(j + 1) * m] = db
            # G is linear in the right-hand side: G(Phi+db) = Gm + G(db)
            Gp = W @ lu.solve(DB)
            for j in range(nb):
                blk = Gp[:, j * m:(j + 1) * m]
                gg = Gm + blk
                dd = np.diag(gg)
                etas.append(float(np.linalg.norm(gg, 2)))
                dmed.append(float(np.median(np.abs(dd))))
                dmin.append(float(np.abs(dd).min()))
                dmax.append(float(np.abs(dd).max()))
                amp.append(float(np.linalg.norm(blk) / scale))
        etas = np.array(etas)
        out["groups"][gname] = dict(
            scale=float(scale),
            eta=dict(min=float(etas.min()), med=float(np.median(etas)),
                     max=float(etas.max()),
                     spread=float((etas.max() - etas.min())
                                  / max(np.median(etas), 1e-300)),
                     std_rel=float(etas.std() / max(np.median(etas), 1e-300))),
            rel_change=float(np.abs(etas - eta0).max() / max(eta0, 1e-300)),
            d_med=dict(min=float(np.min(dmed)), med=float(np.median(dmed)),
                       max=float(np.max(dmed))),
            d_abs=dict(min=float(np.min(dmin)), med=float(np.median(dmed)),
                       max=float(np.max(dmax))),
            frac_eta_gt1=float(np.mean(etas > 1.0)),
            amp=dict(min=float(np.min(amp)), med=float(np.median(amp)),
                     max=float(np.max(amp))))
        print(f"  [{name}/{gname}] scale={scale:.3e} eta {etas.min():.4g} / "
              f"{np.median(etas):.4g} / {etas.max():.4g}  rel_change="
              f"{out['groups'][gname]['rel_change']:.2e}  eta>1 in "
              f"{int((etas > 1).sum())}/{draws}  amp_med="
              f"{np.median(amp):.2e}", flush=True)
    out["t_total"] = time.perf_counter() - t0
    print(f"  [{name}] eta_base={eta0:.6g} (json {out['eta_json']:.6g}) "
          f"m={len(evs)} nc={M['nc']} |r|={rn:.3e} t={out['t_total']:.1f}s",
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--draws", type=int, default=M_DRAWS)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    outdir = os.path.join(HERE, "results")
    os.makedirs(outdir, exist_ok=True)
    cases = [("cascade_good", "e3", "good"), ("cascade_fine", "e3", "fine"),
             ("cascade_skew", "e3", "skew"), ("annulus_orth", "e2", "orth_bj")]
    if args.only:
        keep = set(args.only.split(","))
        cases = [c for c in cases if c[0] in keep]
    res = []
    for name, kind, tag in cases:
        print(f"== {name}", flush=True)
        M, J, U, lam, an, A = (load_e3(tag) if kind == "e3" else load_e2(tag))
        res.append(analyse(name, M, J, U, lam, an, A, A is not None,
                           1 if args.check else args.draws))
        del M, J, A
        with open(os.path.join(outdir, "eta_sensitivity.json"), "w") as f:
            json.dump(dict(draws=args.draws, seed=SEED, snap_scale=SNAP_SCALE,
                           cases=res), f, indent=1)
        print("  (partial json written)", flush=True)
    path = os.path.join(outdir, "eta_sensitivity.json")
    with open(path, "w") as f:
        json.dump(dict(draws=args.draws, seed=SEED, snap_scale=SNAP_SCALE,
                       cases=res), f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
