"""Figures for the P1 closure-and-differentiate experiment (reads results/)."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
D = json.load(open(os.path.join(RES, "summary.json")))
S = np.load(os.path.join(RES, "solutions.npz"))
KINDS = ("global", "local")
LBL = {"global": "global misfit", "local": "local misfit"}
SEEDS = [20261215, 20261216, 20261217]
COL = {"exact": "C0", "frozen": "C3"}

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 130, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(RES, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


# --- fig 1: reference state and limiter field -----------------------------
fig, ax = plt.subplots(2, 1, figsize=(6.2, 4.4), sharex=True)
ax[0].plot(S["x"], S["Uref"], "k-", lw=1.4)
ax[0].plot(S["x"], S["Uref"], "k.", ms=2)
ax[0].set_ylabel(r"$U^*(\theta_{\rm ref})$")
ax[0].set_title("1D steady FVM reference solution and Barth-Jespersen field")
ax[1].plot(S["x"], S["phi_ref"], "C0-", lw=1.2, label=r"$\phi_i$")
ax[1].plot(S["x"], np.clip(S["r_ref"], -0.5, 2.0), "C1.", ms=3,
           label=r"$r_i$ (clipped to $[-0.5,2]$)")
ax[1].axhline(1.0, color="k", lw=0.6, ls="--")
ax[1].set_ylabel(r"$\phi_i,\ r_i$")
ax[1].set_xlabel(r"$x$")
ax[1].legend(loc="lower right", fontsize=8)
np_ = int(((S["phi_ref"] < 1 - 1e-6)).sum())
ax[1].set_title(f"{np_} of {S['phi_ref'].size} cells limited, "
                f"min $\\phi$ = {S['phi_ref'].min():.3f}", fontsize=8)
save(fig, "fig1_state_limiter")

# --- fig 2: loss curves ---------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
for j, kind in enumerate(KINDS):
    for rec in D[kind]["seeds"]:
        for mode in ("exact", "frozen"):
            h = rec[mode]["J_hist"]
            ax[j].semilogy(range(len(h)), h, color=COL[mode],
                           ls="-" if mode == "exact" else "--", lw=1.2,
                           marker="o" if mode == "exact" else "s", ms=2.5)
    ax[j].set_title(f"{LBL[kind]}", fontsize=9)
    ax[j].set_xlabel("Adam step")
ax[0].set_ylabel(r"$J(\theta_k)$")
ax[0].plot([], [], "C0-o", label="exact IFT")
ax[0].plot([], [], "C3--s", label="frozen limiter")
ax[0].legend(fontsize=8)
save(fig, "fig2_loss")

# --- fig 3: per-step gradient agreement -----------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0))
for rec in D["global"]["seeds"]:
    k = np.arange(len(rec["exact"]["cos"]))
    ax[0].semilogy(k, np.maximum(1.0 - np.array(rec["exact"]["cos"]), 1e-12),
                   "o-", ms=3, lw=1, label=str(rec["seed"]))
    ax[1].semilogy(k, rec["exact"]["rel"], "o-", ms=3, lw=1)
ax[0].set_ylabel(r"$1-\cos(g_{\rm exact},g_{\rm frozen})$")
ax[1].set_ylabel(r"$\|g_{\rm frozen}-g_{\rm exact}\|/\|g_{\rm exact}\|$")
for a in ax:
    a.set_xlabel("Adam step")
ax[1].axhline(1e-2, color="k", lw=0.6, ls=":")
ax[0].legend(fontsize=7, title="seed", title_fontsize=7)
fig.suptitle("global misfit, three seeds", fontsize=8)
save(fig, "fig3_gradient")

# --- fig 4: trajectory difference -----------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(9.0, 2.7))
fig.subplots_adjust(wspace=0.85)
w = 0.35
for j, kind in enumerate(KINDS):
    dJ = [r["dJ"] for r in D[kind]["seeds"]]
    rel = [r["dJ_rel"] for r in D[kind]["seeds"]]
    x = np.arange(3) + (j - 0.5) * w
    ax[0].bar(x, np.array(dJ) * 1e6, width=w, label=LBL[kind])
    ax[1].bar(x, rel, width=w, label=LBL[kind])
ax[0].axhline(0, color="k", lw=0.6)
ax[1].axhline(0, color="k", lw=0.6)
ax[0].set_ylabel(r"$J_{\rm fr}-J_{\rm ex}\ [10^{-6}]$", fontsize=8)
ax[1].set_ylabel(r"$\Delta J/\Delta J_{\rm ach}$", fontsize=8)
ax[0].set_title("final objective difference", fontsize=8)
ax[1].set_title("normalised by the achieved reduction", fontsize=8)
dt = [r["dtheta"] for r in D["global"]["seeds"]]
ax[2].bar(np.arange(3), dt, width=0.5)
ax[2].set_yscale("log")
ax[2].set_ylabel(r"$\|\theta_{\rm fr}-\theta_{\rm ex}\|$")
ax[2].set_title("final parameter distance", fontsize=8)
for a in ax:
    a.set_xticks([0, 1, 2])
    a.set_xticklabels([str(s) for s in SEEDS], fontsize=7, rotation=20)
ax[0].legend(fontsize=7)
save(fig, "fig4_deltaJ")

# --- fig 5: FD certification ----------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
fig.subplots_adjust(wspace=0.62)
rows = []
for kind in KINDS:
    for tag in ("rel0", "rel1"):
        for m in ("exact", "noevt", "frozen"):
            rows.append((f"{kind}/{tag}/{m}", D[kind]["fd"][tag][m], kind))
vals = [r[1] for r in rows]
cl = {"exact": "C0", "noevt": "C2", "frozen": "C3"}
bars = ax[0].barh([r[0] for r in rows], vals,
                  color=[cl[r[0].split("/")[-1]] for r in rows])
ax[0].set_xscale("log")
ax[0].axvline(1e-6, color="k", ls=":", lw=0.6)
ax[0].set_xlabel("relative error against central FD")
ax[0].set_title("tangent vs finite difference", fontsize=8)
ax[0].tick_params(axis="y", labelsize=6)
fd = D["global"]["fd"]
gfd = np.array(fd["gfd0"])
for m in ("exact", "noevt", "frozen"):
    ax[1].plot(gfd, np.array(fd["g"][m]), "o", label=m)
lim = [min(gfd.min(), -0.4) * 1.2, max(gfd.max(), 0.05) * 1.2]
ax[1].plot(lim, lim, "k-", lw=0.6)
ax[1].set_xlabel(r"$g_{\rm fd}$")
ax[1].set_ylabel(r"$g_{\rm tangent}$")
ax[1].legend(fontsize=7)
ax[1].set_title("global misfit, seed 20261215, $\\theta_0$", fontsize=8)
save(fig, "fig5_fd")
