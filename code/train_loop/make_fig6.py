"""Figure 6: the constructed r=1 kink state and the event-term test."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import closure_train as C1
import sens_boundary as SB

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
D = json.load(open(os.path.join(RES, "sens_boundary.json")))["part2"]
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 130, "savefig.bbox": "tight"})

P = SB.build_linear()
S = C1.Solver(P)
thr = np.zeros(4)
sol = S.solve(thr)
U, r = sol["U"], sol["r"]
Uobs = U + 0.05 * np.asarray(P["b3"])
g, d, w, hist, stable = SB.exact_dir(S, thr, U, sol["phi"], r, P, Uobs,
                                    1e-4, np.ones(P["N"]))
x = P["x"]

fig, ax = plt.subplots(1, 3, figsize=(9.4, 2.7))
fig.subplots_adjust(wspace=0.42)

ax[0].plot(x, U, "k.", ms=3, label=r"$U^*$")
ax[0].plot(x, P["Ulin"], "C1-", lw=0.8, label=r"$1-x/2$")
ax[0].set_xlabel("$x$"); ax[0].set_ylabel("$U$")
ax[0].set_title("constructed fixed point", fontsize=8)
ax[0].legend(fontsize=7)

ax[1].plot(x, np.clip(r, -0.2, 1.6), "C0.", ms=3)
ax[1].axhline(1.0, color="k", lw=0.6, ls="--")
ax[1].set_xlabel("$x$"); ax[1].set_ylabel("$r_i$")
ax[1].set_ylim(0.3, 1.3)
ax[1].set_title(f"{D['n_kink']} of 64 cells on the $r=1$ kink", fontsize=8)

ratio = np.array(w) > 0.5
ax[2].bar(x[ratio], np.ones(ratio.sum()), width=P["dx"] * 0.8, color="C0",
          label=f"ratio branch ({D['n_ratio']})")
ax[2].bar(x[~ratio], np.ones((~ratio).sum()), width=P["dx"] * 0.8, color="C3",
          label=f"plateau / non-kink ({64 - D['n_ratio']})")
ax[2].set_ylim(0, 1.6); ax[2].set_xlabel("$x$")
ax[2].set_yticks([])
ax[2].set_title("branch taken along the step", fontsize=8)
ax[2].legend(fontsize=7, loc="upper right")
save = lambda n: [fig.savefig(os.path.join(RES, f"{n}.{e}")) for e in ("png", "pdf")]
save("fig6_kink_case")
print("wrote fig6_kink_case")
