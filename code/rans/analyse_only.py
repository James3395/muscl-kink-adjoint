"""Re-run only the analysis stage from a saved state (reuses stored timings)."""
import json, os, sys
import numpy as np
import jax.numpy as jnp
import run_pilot as RP

tag = sys.argv[1]
nx = int(tag.split("_")[0])
lim = tag.split("_")[1]
old = json.load(open(f"2d_analysis_{tag}.json"))
tim = old["timings"]
U = np.load(f"2d_state_{tag}.npz")["U"]
lam = tim["lam_final"]
dt = tim["steps"][-1]["dt"] if tim["steps"] else tim["dt_max"]
res = RP.analyse(jnp.asarray(U), nx, nx, lim, lam,
                 [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8], 96, tag, dt_reg=dt)
res["timings"] = tim
json.dump(res, open(f"2d_analysis_{tag}.json", "w"), indent=1, default=float)
i = res["identity"]
print(tag, "idn", dict(fro_rel=i["fro_rel"], max_abs=i["max_abs"], m=i["n_term"], rank=i["rank_sum"]),
      "dmax", res["snap"]["max_dist_after"], "dropped", res["snap"]["n_dropped"],
      "eta", round(res["eta"]["eta"], 4), "d_med", round(res["d"]["med_abs"], 4))
