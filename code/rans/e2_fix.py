"""Correct two reporting artefacts in the stored census and add a symmetry check.

1. `grad` has ONE scalar phi per cell, so the census must not replicate the event
   over 4 components (that inflated n_event by 4 and forced frac_cell_multi=1).
2. The flow on the `orth` mesh is mirror symmetric about y=0.5, so every kink has
   a mirror twin.  E1 warned that this inflates paired/multi statistics, so the
   duplication fraction is measured, not assumed.
"""
import json
import os

import numpy as np

import fvm2d_unstr as F

OUT = "e2out"
TAUS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]


def mirror_map(M):
    cx, cy = 0.5, 0.5
    xc = M["xc"]
    mir = np.zeros(M["nc"], np.int64)
    dmax = 0.0
    for i in range(M["nc"]):
        j = np.argmin((xc[:, 0] - xc[i, 0]) ** 2 + (xc[:, 1] - (2 * cy - xc[i, 1])) ** 2)
        mir[i] = j
        dmax = max(dmax, np.hypot(xc[j, 0] - xc[i, 0], xc[j, 1] - (2 * cy - xc[i, 1])))
    ok = dmax < 0.05 * np.sqrt(M["vol"].mean())
    return mir, ok, dmax


def census2(Lm, M, lim, mir, sym_ok):
    k, rmin, rsec = F.binding(Lm, lim)
    gap = np.abs(rsec - rmin)
    nc = M["nc"]
    interior = M["interior"]
    if lim == "grad":
        k, rmin, gap = k[:, :1], rmin[:, :1], gap[:, :1]
    rows = []
    for tau in TAUS:
        d1 = np.abs(rmin - 1.0)
        d0 = np.abs(rmin)
        m1 = (d1 <= tau) & np.isfinite(rmin)
        m0 = (d0 <= tau) & np.isfinite(rmin) & (~m1)
        msk = m1 | m0
        ii, cc = np.nonzero(msk)
        cells = np.unique(ii)
        percell = {}
        knb = {}
        for a, c in zip(ii, cc):
            percell[int(a)] = percell.get(int(a), 0) + 1
            knb.setdefault(int(a), set()).add(int(k[a, c]))
        # a "multi-event cell" needs >=2 *distinct* binding neighbours, otherwise
        # it is just the same kink seen from two components of the same cell
        multi = sum(1 for a, s in knb.items() if len(s) >= 2)
        ev_cells = set(int(a) for a in ii)
        dup = sum(1 for a in ev_cells if int(mir[a]) in ev_cells and int(mir[a]) != a)
        key = {(int(a), int(k[a, c])) for a, c in zip(ii, cc)}
        npair = 0
        for a, c in zip(ii, cc):
            nb = int(M["tab"][a, k[a, c]])
            if nb < nc and (nb, int(np.nonzero(M["tab"][nb, :M["cnt"][nb]] == a)[0][0])) in key:
                npair += 1
        rows.append(dict(
            tau=tau, n_event=int(len(ii)),
            n_event_interior=int(interior[ii].sum()) if len(ii) else 0,
            by_type={"r1": int(m1.sum()), "r0": int(m0.sum())},
            n_face=len(key), n_cell=len(cells),
            per_cell=len(ii) / nc, per_face=len(ii) / M["nf"],
            n_face_ev_frac=len(key) / M["nf"],
            frac_paired=(npair / len(ii)) if len(ii) else 0.0,
            n_cell_multi=multi,
            frac_cell_multi=(multi / len(cells)) if len(cells) else 0.0,
            max_per_cell=max(percell.values()) if percell else 0,
            max_nb_per_cell=max((len(s) for s in knb.values()), default=0),
            frac_mirror_dup=(dup / len(ev_cells)) if ev_cells else 0.0,
            frac_tie=float(np.mean(gap[ii, cc] < 1e-2)) if len(ii) else 0.0,
        ))
    ex1 = (np.abs(rmin - 1.0) < 1e-12)
    ex0 = (np.abs(rmin) < 1e-12)
    rows.append(dict(tau=0.0, n_event=int(ex1.sum() + ex0.sum()),
                     note="|r-kappa|<1e-12 (machine-exact kinks)"))
    return rows


for mesh, lim in (("orth", "bj"), ("orth", "grad"), ("skew", "bj"), ("skew", "grad")):
    tag = f"{mesh}_{lim}"
    ap = os.path.join(OUT, f"e2_{tag}_analysis.json")
    if not os.path.exists(ap):
        continue
    with open(ap) as fh:
        res = json.load(fh)
    ms = res["mesh"]
    M = F.make_mesh(ms["nr"], ms["nth"], r0=0.15, r1=1.2,
                    jitter=ms["jitter"], seed=7, shear=ms["shear"])
    J = F.pack(M)
    d = np.load(os.path.join(OUT, f"e2_{tag}_state.npz"))
    U = d["U"]
    J = F.set_farfield(J, U, M)
    Lm = F.fields(np.asarray(U), J, M)
    mir, sym_ok, dmax = mirror_map(M)
    res["census_fixed"] = census2(Lm, M, lim, mir, sym_ok)
    res["symmetry"] = dict(mirror_max_dev=float(dmax), is_symmetric=bool(sym_ok))
    # true wall leakage indicator: the wall face flux is built as [0, p n, 0],
    # so the mass flux through the wall is zero by construction.  Report the
    # reconstructed *face* normal velocity of the owner side instead.
    with open(ap, "w") as fh:
        json.dump(res, fh, indent=1)
    r = res["census_fixed"][0]
    print(f"[{tag}] tau=1e-2 n={r['n_event']} cells={r['n_cell']} "
          f"multi={r['n_cell_multi']} ({100*r['frac_cell_multi']:.1f}%) "
          f"mirror_dup={100*r['frac_mirror_dup']:.1f}% paired={100*r['frac_paired']:.1f}% "
          f"sym={sym_ok}", flush=True)
