"""Where do the small-tau interior kink events live?  Run on the saved states.

Adds to e1_lines.json: per case, the (dir,type) histogram of interior events at
tau=1e-6, the modal line index, and the size of the exact symmetry plane of the
field (a symmetry plane that coincides with a cell face produces exact a=0 / b=0
events with no physics behind them).
"""
import json
import os

import numpy as np
import jax
import jax.numpy as jnp

import fvm2d as F
import e1

jax.config.update("jax_enable_x64", True)

CASES = [(64, "minmod"), (64, "vanleer"), (128, "minmod"), (128, "vanleer"),
         (256, "minmod")]
out = {}
for nx, lim in CASES:
    p = f"e1out/e1_{nx}_{lim}_state.npz"
    if not os.path.exists(p):
        continue
    U = np.load(p)["U"]
    Uin = e1.inlet_state(nx, d0=0.45)
    bc = dict(left=jnp.asarray(Uin), right=None)
    rf = F.r_fields_np(U, bc)
    ev = e1.event_list(rf, lim, 1e-6, True, nx, nx)
    hist = {}
    lines = {}
    for e in ev:
        k = f"{e['dir']}:{e['type']}"
        hist[k] = hist.get(k, 0) + 1
        ln = e["j"] if e["dir"] == "y" else e["i"]
        lines[ln] = lines.get(ln, 0) + 1
    top = max(lines.items(), key=lambda kv: kv[1]) if lines else (None, 0)
    # exact symmetry plane at the mid-face (j = nx/2 - 1 / nx/2)
    j1, j2 = nx // 2 - 1, nx // 2
    rel = np.abs(U[:, j2] - U[:, j1]).max() / np.abs(U).max()
    relv = np.abs(U[:, j2, 2] + U[:, j1, 2]).max() / np.abs(U).max()
    out[f"{nx}_{lim}"] = dict(n_small=len(ev), hist=hist, n_lines=len(lines),
                              top_line=int(top[0]) if top[0] is not None else None,
                              top_share=float(top[1] / max(len(ev), 1)),
                              sym_plane_rel=float(rel), sym_plane_v_rel=float(relv),
                              mid_faces=(j1, j2))
with open("e1out/e1_lines.json", "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
