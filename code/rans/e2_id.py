"""Re-run only the rank-sum identity with a wider event pool (TAU_POOL) and patch
the existing e2_*_analysis.json.  The solve is NOT repeated: the saved state is
reused, so the identity is verified on exactly the state the census used.
"""
import json
import os
import sys

import numpy as np

import fvm2d_unstr as F
import e2

OUT = "e2out"
TAU = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-2
ONLY = sys.argv[2] if len(sys.argv) > 2 else None
e2.TAU_POOL = TAU

for mesh, lim in (("orth", "bj"), ("orth", "grad"), ("skew", "bj"), ("skew", "grad")):
    tag = f"{mesh}_{lim}"
    if ONLY and ONLY != tag:
        continue
    ap = os.path.join(OUT, f"e2_{tag}_analysis.json")
    if not os.path.exists(ap):
        print(f"[skip] {tag}: no analysis json")
        continue
    with open(ap) as fh:
        res = json.load(fh)
    ms = res["mesh"]
    M = F.make_mesh(ms["nr"], ms["nth"], r0=0.15, r1=1.2,
                    jitter=ms["jitter"], seed=7, shear=ms["shear"])
    assert M["nc"] == ms["ncell"], (M["nc"], ms["ncell"])
    J = F.pack(M)
    d = np.load(os.path.join(OUT, f"e2_{tag}_state.npz"))
    U, lam = d["U"], float(d["lam"])
    J = F.set_farfield(J, U, M)
    idn, _ = e2.identity(M, J, U, lam, lim, mmax=64)
    res["identity"] = idn
    res["identity_tau_pool"] = TAU
    with open(ap, "w") as fh:
        json.dump(res, fh, indent=1)
    if idn:
        print(f"[{tag}] pool={idn['pool']} m={idn['m']} "
              f"snap={idn['snap_pert']:.2e} rel={idn['fro_rel_delta']:.2e} "
              f"sparse={idn['fro_rel_sparse']:.2e} fail={idn['frac_event_sparse_fail']:.2f} "
              f"eta={idn['eta']['eta']:.3f} rank={idn['rank_sum']}", flush=True)
    else:
        print(f"[{tag}] identity not tested (pool too small)", flush=True)
