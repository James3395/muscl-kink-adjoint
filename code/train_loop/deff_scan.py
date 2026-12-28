"""Effective dimension and spectral decay of the event-gradient matrix.

For each archived snapshot we rebuild

    Phi_e = dR/ds_e          (event-flux columns)
    w_e                      (limiter-derivative rows at the snapped state)
    G     = W A^{-1} Phi     (m x m event-gradient matrix)
    eta   = ||G||_2 = sigma_1

and take the singular-value spectrum sigma_1 >= ... >= sigma_m.

The paper's Eq. 18-20 are not in this workspace, so the two derived quantities
are read as follows (stated again in pinned_regime.md):

  d_eff   effective number of event directions that G actually mixes.
          primary:   d_eff = (sum sigma^2)^2 / sum sigma^4      (participation
                     ratio of the energy; 1 for rank-1, m for a flat spectrum)
          secondary: (sum sigma)^2 / sum sigma^2               (nuclear ratio)
          plus numerical ranks at 1%, 0.1%, 1e-6 of sigma_1.
  nu      exponent of the ranked spectrum, sigma_k ~ k^{-nu}, least-squares fit
          of log sigma_k on log k.  Reported for k >= 2 (drop sigma_1), for
          k <= m/2, and for the top-8 part; R^2 of each fit is given so that a
          non-power-law spectrum is visible rather than hidden in one number.

Also recorded (clearly marked order dependent): the prefix sequence
eta(mm) = ||G[:mm,:mm]||_2 and its log-log slope -- the only other quantity in
the archived JSONs that could plausibly be meant by "nu".  The event order is
greedy and geometric, so this slope is *not* a dimension.

Structured (e1) G comes from results/deff_e1.npz (deff_e1.py); annulus (e2) and
cascade (e3) are rebuilt here with the same helpers as eta_sensitivity.py.

  python3 deff_scan.py
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eta_sensitivity as ES                                  # noqa: E402

import jax                                                    # noqa: E402
import jax.numpy as jnp                                       # noqa: E402
import fvm2d_unstr as F                                        # noqa: E402

RES = os.path.join(HERE, "results")


def sv_fit(ks, sv):
    x = np.log(np.asarray(ks, float))
    y = np.log(sv[np.asarray(ks) - 1])
    A = np.vstack([x, np.ones_like(x)]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ sol
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / sst if sst > 0 else 1.0
    return dict(nu=float(-sol[0]), r2=r2, kmin=int(ks[0]), kmax=int(ks[-1]),
                n=int(len(ks)))


def spectrum_stats(sv):
    sv = np.sort(np.asarray(sv, float))[::-1]
    m = len(sv)
    s1 = float(sv[0])
    e2 = float(np.sum(sv ** 2))
    e4 = float(np.sum(sv ** 4))
    s1n = float(np.sum(sv))
    out = dict(m=int(m), sigma_max=s1, sigma_min=float(sv[-1]),
               sigma_max_over_min=float(s1 / max(sv[-1], 1e-300)),
               fro=float(np.sqrt(e2)),
               d_eff_energy=float(e2 ** 2 / max(e4, 1e-300)),
               d_eff_nuclear=float(s1n ** 2 / max(e2, 1e-300)),
               rank_1pct=int((sv > 1e-2 * s1).sum()),
               rank_0p1pct=int((sv > 1e-3 * s1).sum()),
               rank_1em6=int((sv > 1e-6 * s1).sum()))
    fits = {}
    if m >= 4:
        fits["k>=2"] = sv_fit(np.arange(2, m + 1), sv)
    if m >= 6:
        fits["k<=m/2"] = sv_fit(np.arange(2, max(3, m // 2) + 1), sv)
    if m >= 5:
        fits["top8"] = sv_fit(np.arange(2, min(8, m) + 1), sv)
    out["powerlaw"] = fits
    # prefix eta(mm): order dependent, recorded only for completeness
    return out, sv


def prefix_eta(G, ms=(1, 2, 4, 8, 16, 32, 64)):
    m = G.shape[0]
    rows = [dict(m=int(mm), eta=float(np.linalg.norm(G[:mm, :mm], 2)))
            for mm in ms if mm <= m]
    if len(rows) >= 2:
        x = np.log([r["m"] for r in rows])
        y = np.log([r["eta"] for r in rows])
        A = np.vstack([x, np.ones_like(x)]).T
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ sol
        sst = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum((y - pred) ** 2)) / sst if sst > 0 else 1.0
        slope = float(sol[0])
    else:
        slope, r2 = float("nan"), float("nan")
    return dict(prefix=rows, slope=slope, r2=r2)


def case_e2(tag):
    t0 = time.perf_counter()
    F.ghosts = ES._GHOSTS0          # fvm3_cascade patches F.ghosts on import
    M, J, U, lam, an, _ = ES.load_e2(tag)
    evs = an["identity"]["events"]
    Us, _ = F.snap(U, J, M, evs, an["lim"])
    Phi, W = ES.gm_matrices(M, J, Us, lam, an["lim"], evs)
    A = F.jacobian(Us, J, lam, an["lim"], chunk=128).tocsc()
    lu = spla.splu(A)
    X = lu.solve(Phi)
    G = W @ X
    meta = dict(case=f"annulus_{tag}", nc=int(M["nc"]), m=int(len(evs)),
                lim=an["lim"], lam=lam, A_source="assembled",
                eta_json=float(an["identity"]["eta"]["eta"]),
                eta=float(np.linalg.norm(G, 2)),
                solve_resid=float(np.linalg.norm(A @ X - Phi)
                                  / np.linalg.norm(Phi)),
                t=time.perf_counter() - t0)
    return G, meta


def case_e3(tag):
    t0 = time.perf_counter()
    F.ghosts = ES.C.ghosts          # cascade ghost model, not the annulus one
    M, J, U, lam, an, A = ES.load_e3(tag)
    evs = an["identity"]["events"]
    Us, _ = F.snap(U, J, M, evs, an["lim"])
    Phi, W = ES.gm_matrices(M, J, Us, lam, an["lim"], evs)
    lu = spla.splu(A.tocsc())
    X = lu.solve(Phi)
    G = W @ X
    de = an.get("d_eta") or an.get("identity")
    meta = dict(case=f"cascade_{tag}", nc=int(M["nc"]), m=int(len(evs)),
                lim=an["lim"], lam=lam, A_source="saved",
                eta_json=float(de["eta"]["eta"]),
                eta=float(np.linalg.norm(G, 2)),
                solve_resid=float(np.linalg.norm(A @ X - Phi)
                                  / np.linalg.norm(Phi)),
                t=time.perf_counter() - t0)
    return G, meta


def main():
    os.makedirs(RES, exist_ok=True)
    cases = []

    # ---- structured (e1): G saved by deff_e1.py -------------------------
    p = os.path.join(RES, "deff_e1.npz")
    if os.path.exists(p):
        z = np.load(p)
        for key, name in (("Gm", "structured_e1_64_minmod"),
                          ("Gg", "structured_e1_64_minmod_general")):
            G = z[key]
            st, sv = spectrum_stats(sv=np.linalg.svd(G, compute_uv=False))
            meta = json.load(open(os.path.join(RES, "deff_e1.json")))
            rec = dict(case=name, nc=64 * 64, m=int(G.shape[0]), lim="minmod",
                       A_source="assembled (deff_e1.py)",
                       eta_json=meta["eta_archived"], eta=float(sv[0]),
                       solve_resid=meta["solve_resid"],
                       t=0.0, note=("rows = delta_e * grad r_e (the rows behind eta)"
                                    if key == "Gm" else
                                    "rows = general coefficient jump (the rows behind d)"))
            rec.update(st)
            rec["prefix_eta"] = prefix_eta(G)
            rec["sv"] = [float(v) for v in sv]
            cases.append(rec)
            print(f"[{name}] m={rec['m']} eta={rec['eta']:.6g} "
                  f"d_eff(E)={rec['d_eff_energy']:.3f} "
                  f"d_eff(N)={rec['d_eff_nuclear']:.3f} "
                  f"rank1%={rec['rank_1pct']} nu={rec['powerlaw'].get('k>=2', {}).get('nu')}",
                  flush=True)
    else:
        print("!! results/deff_e1.npz missing: run deff_e1.py first", flush=True)

    # ---- annulus + cascade ----------------------------------------------
    for tag in ("orth_bj",):
        G, meta = case_e2(tag)
        st, sv = spectrum_stats(np.linalg.svd(G, compute_uv=False))
        meta.update(st)
        meta["prefix_eta"] = prefix_eta(G)
        meta["sv"] = [float(v) for v in sv]
        cases.append(meta)
        print(f"[{meta['case']}] m={meta['m']} eta={meta['eta']:.6g} "
              f"(json {meta['eta_json']:.6g}) d_eff(E)={meta['d_eff_energy']:.3f} "
              f"rank1%={meta['rank_1pct']}", flush=True)
        del G
        with open(os.path.join(RES, "deff.json"), "w") as f:
            json.dump(dict(cases=cases), f, indent=1)

    for tag in ("good",):
        G, meta = case_e3(tag)
        st, sv = spectrum_stats(np.linalg.svd(G, compute_uv=False))
        meta.update(st)
        meta["prefix_eta"] = prefix_eta(G)
        meta["sv"] = [float(v) for v in sv]
        cases.append(meta)
        print(f"[{meta['case']}] m={meta['m']} eta={meta['eta']:.6g} "
              f"(json {meta['eta_json']:.6g}) d_eff(E)={meta['d_eff_energy']:.3f} "
              f"rank1%={meta['rank_1pct']}", flush=True)
        del G
        with open(os.path.join(RES, "deff.json"), "w") as f:
            json.dump(dict(cases=cases), f, indent=1)

    with open(os.path.join(RES, "deff.json"), "w") as f:
        json.dump(dict(cases=cases), f, indent=1)
    print("wrote", os.path.join(RES, "deff.json"), flush=True)


if __name__ == "__main__":
    main()
