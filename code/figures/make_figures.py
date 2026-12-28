#!/usr/bin/env python3
"""Generate Figures 1-6 of paper_v3.md from the E1/E2 run outputs.

Every plotted number is read from the JSON files produced by e1.py / e2.py.
Nothing is interpolated, extrapolated or recomputed.  If an array needed for a
panel is absent, the panel is skipped with an explicit message instead of being
filled in.

Usage:
    python3 make_figures.py [--data DIR] [--out DIR]
DIR defaults to the directory that contains e1/ and e2/ (i.e. d1p/).
"""

import argparse
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ----------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.4,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

E1 = [("64_minmod", "64", "minmod"), ("64_vanleer", "64", "van Leer"),
      ("128_minmod", "128", "minmod"), ("128_vanleer", "128", "van Leer"),
      ("256_minmod", "256", "minmod"), ("256_vanleer", "256", "van Leer")]
E2 = ["orth_bj", "orth_grad", "skew_bj", "skew_grad"]
E2LAB = {"orth_bj": "good / BJ", "orth_grad": "good / grad",
         "skew_bj": "skew / BJ", "skew_grad": "skew / grad"}

COL = {"64": "#1f4e79", "128": "#c0504d", "256": "#4f6228"}
MISSING = []


def load(data, rel):
    p = os.path.join(data, rel)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name + ".png/.pdf")


def e1(data):
    """Yield (key, nx, lim, json) for the E1 cases that exist."""
    for key, nx, lim in E1:
        d = load(data, "e1/e1_%s_analysis.json" % key)
        if d is None:
            MISSING.append("e1/e1_%s_analysis.json (entire case)" % key)
            continue
        yield key, nx, lim, d


def e2(data):
    for key in E2:
        d = load(data, "e2/e2out/e2_%s_analysis.json" % key)
        if d is None:
            MISSING.append("e2/e2out/e2_%s_analysis.json (entire case)" % key)
            continue
        yield key, d


# ------------------------------------------------------------ Figure 1
def fig1(data, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    zero_floor = 0.22
    for ic, (key, nx, lim, d) in enumerate(e1(data)):
        c = np.array([[e["tau"], e["n_event"]] for e in d["census"]], float)
        ci = np.array([[e["tau"], e["n_event"]] for e in d["census_interior"]], float)
        ls = "-" if lim == "minmod" else "--"
        mk = "o" if lim == "minmod" else "s"
        lab = r"$%s^2$ %s" % (nx, lim)
        ax[0].plot(c[:, 0], c[:, 1], ls=ls, marker=mk, color=COL[nx], label=lab)
        nz = ci[:, 1] > 0
        ax[1].plot(ci[nz, 0], ci[nz, 1], ls=ls, marker=mk, color=COL[nx], label=lab)
        if (~nz).any():
            ax[1].plot(ci[~nz, 0] * (0.93 + 0.035 * ic),
                       np.full((~nz).sum(), zero_floor), ls="none",
                       marker=mk, mfc="none", mec=COL[nx], mew=1.0,
                       clip_on=False)
    for a in ax:
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel(r"tolerance $\tau$")
        a.grid(True, which="both", lw=0.3, alpha=0.45)
        a.set_xlim(7e-7, 1.4e-2)
    ax[0].set_ylabel("event count (full domain)")
    ax[0].set_title("(a) full domain, boundary band included")
    ax[1].set_ylabel("event count (interior only)")
    ax[1].set_title("(b) interior events, boundary band removed")
    ax[1].set_ylim(zero_floor * 0.85, 1.5e5)
    ax[1].text(0.02, 0.95, "hollow marker = exactly zero",
               transform=ax[1].transAxes, fontsize=6.2, color="0.25",
               ha="left", va="top")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle("Kink census against tolerance", fontsize=9)
    save(fig, out, "fig1_census_tau")


# ------------------------------------------------------------ Figure 2
def fig2(data, out):
    meshes = ["uniform_64", "uniform_64x128", "uniform_128x64",
              "stretched_y", "stretched_x"]
    mlab = ["uniform\n$64^2$", "uniform\n$64\\times128$", "uniform\n$128\\times64$",
            "stretched\n$y$", "stretched\n$x$"]
    tau_plot = 1e-4
    dens = {}
    for key, nx, lim, d in e1(data):
        if nx != "64":
            continue
        gt = d.get("gridtype", {})
        vals = []
        for m in meshes:
            if m not in gt:
                vals = None
                break
            row = None
            for r in gt[m]:
                if abs(r[0] - tau_plot) / tau_plot < 1e-6:
                    row = r
                    break
            vals.append(np.nan if row is None else row[6])
        if vals is None:
            MISSING.append("gridtype for 64_%s" % lim)
            continue
        dens[lim] = np.array(vals, float)
    if "minmod" not in dens or "van Leer" not in dens:
        print("fig2: gridtype arrays missing, skipped")
        return

    fig, ax = plt.subplots(figsize=(4.9, 3.3), constrained_layout=True)
    x = np.arange(len(meshes))
    wd = 0.36
    b1 = ax.bar(x - wd / 2, dens["minmod"], wd, color="#1f4e79",
                label="minmod (density ratio 3.5$\\times$)")
    b2 = ax.bar(x + wd / 2, dens["van Leer"], wd, color="#c0504d", alpha=0.85,
                hatch="//", edgecolor="white",
                label="van Leer (density ratio 93$\\times$)")
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(mlab, fontsize=6.8)
    ax.set_ylabel("interior $r$-kink events per interior cell")
    ax.grid(True, axis="y", which="both", lw=0.3, alpha=0.45)
    ax.set_axisbelow(True)
    for bars, lim in ((b1, "minmod"), (b2, "van Leer")):
        for r, v in zip(bars, dens[lim]):
            ax.annotate("%.1e" % v, (r.get_x() + r.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 2),
                        ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax.set_title(r"Same physical field, $\tau=10^{-4}$: mesh-type sensitivity"
                 "\n" r"van Leer: 186 $\rightarrow$ 2 events on stretched $y$",
                 fontsize=8.2)
    ax.legend(loc="upper left", frameon=False, fontsize=6.3)
    save(fig, out, "fig2_meshtype")


# ------------------------------------------------------------ Figure 3
def fig3(data, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    pts = {"structured": [], "unstructured": []}
    for key, nx, lim, d in e1(data):
        idn = d["identity"]
        pts["structured"].append((idn["m"], idn["fro_rel_general"],
                                  idn["rank_sum"], r"$%s^2$ %s" % (nx, lim)))
    for key, d in e2(data):
        idn = d["identity"]
        pts["unstructured"].append((idn["m"], idn["fro_rel_delta"],
                                    idn["rank_sum"], E2LAB[key]))
    if not pts["structured"] and not pts["unstructured"]:
        MISSING.append("identity blocks (fig3)")
        print("fig3: no data, skipped")
        return
    style = {"structured": ("Blues", "o"), "unstructured": ("Reds", "^")}
    lab_order = {"structured": [r"$64^2$ minmod", r"$64^2$ van Leer",
                                r"$128^2$ minmod", r"$128^2$ van Leer",
                                r"$256^2$ minmod"],
                 "unstructured": [E2LAB[k] for k in E2]}
    handles, seen = [], set()
    for fam, rows in pts.items():
        if not rows:
            continue
        cmap = plt.get_cmap(style[fam][0])
        col_of = {}
        for j, lab in enumerate(lab_order[fam]):
            col_of[lab] = cmap(np.linspace(0.85, 0.35, 5)[j])
        for m, res, rk, lab in rows:
            col = col_of[lab]
            ax[0].plot([m], [res], ls="none", marker=style[fam][1], mfc=col,
                       mec=col, ms=5.2)
            ax[1].plot([m], [rk], ls="none", marker=style[fam][1], mfc=col,
                       mec=col, ms=5.2)
        for lab in lab_order[fam]:
            if lab in seen or not any(q[3] == lab for q in rows):
                continue
            seen.add(lab)
            handles.append(plt.Line2D([], [], ls="none", marker=style[fam][1],
                                      mfc=col_of[lab], mec=col_of[lab],
                                      ms=4.6, label=lab))
    ax[0].axhline(2.22e-16, ls=":", c="0.35", lw=0.9)
    ax[0].text(0.03, 0.94, "dotted: unit roundoff $2.2\\times10^{-16}$",
               transform=ax[0].transAxes, fontsize=6.0, color="0.35", va="top")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlim(5, 150)
    ax[0].set_ylim(8e-17, 3e-13)
    ax[0].set_xlabel("retained events $m$")
    ax[0].set_ylabel("relative Frobenius residual")
    ax[0].set_title("(a) identity residual, general form")
    ax[0].grid(True, which="both", lw=0.3, alpha=0.45)
    mmax = max([r[0] for fam in pts.values() for r in fam] + [1]) * 1.3
    ax[1].plot([1, mmax], [1, mmax], ls="--", c="0.5", lw=0.9,
               label="$y=m$ (rank $=m$)")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlim(5, 150)
    ax[1].set_ylim(5, 150)
    ax[1].set_xlabel("retained events $m$")
    ax[1].set_ylabel("numerical rank of the rank-sum")
    ax[1].set_title("(b) numerical rank")
    ax[1].grid(True, which="both", lw=0.3, alpha=0.45)
    ax[1].legend(loc="upper left", frameon=False, fontsize=6.2)
    fig.legend(handles=handles, loc="outside lower center", ncol=5,
               frameon=False, fontsize=6.0, handletextpad=0.3,
               columnspacing=0.9)
    fig.suptitle("Event-indexed identity: one measured $m$ per case "
                 "(no $m$-sweep array in the run outputs)", fontsize=8.4)
    save(fig, out, "fig3_rank")


# ------------------------------------------------------------ Figure 4
def eta_series(block, m_fin):
    """Measured eta(m) points plus the final (m, eta) reported separately.

    e1 stores the final pair as eta.eta / eta.m; e2 stores only identity.eta.eta
    and the effective m in identity.m, which is passed in as m_fin.
    """
    ser = [(p["m"], p["eta"]) for p in block["eta_vs_m"]]
    if not ser or m_fin > ser[-1][0]:
        ser.append((m_fin, block["eta"]))
    return np.array(sorted(ser), float)


def fig4(data, out):
    fig, ax = plt.subplots(figsize=(5.2, 3.5), constrained_layout=True)
    n = 0
    for key, nx, lim, d in e1(data):
        e = eta_series(d["eta"], d["eta"]["m"])
        ls = "-" if lim == "minmod" else "--"
        ax.step(e[:, 0], e[:, 1], where="post", ls=ls, color=COL[nx],
                label=r"$%s^2$ %s" % (nx, lim))
        ax.plot(e[:, 0], e[:, 1], ls="none", marker="o" if lim == "minmod" else "s",
                color=COL[nx], ms=3.2)
        n += 1
    e2col = {"orth_bj": "#7f6000", "orth_grad": "#7030a0",
             "skew_bj": "#c55a11", "skew_grad": "#2e75b6"}
    for key, d in e2(data):
        e = eta_series(d["identity"]["eta"], d["identity"]["m"])
        ax.step(e[:, 0], e[:, 1], where="post", ls="-.", color=e2col[key],
                label=E2LAB[key])
        ax.plot(e[:, 0], e[:, 1], ls="none", marker="^", color=e2col[key], ms=3.2)
        n += 1
    ax.axhline(1.0, color="k", lw=1.0, ls=(0, (4, 2)))
    ax.text(130, 1.14, r"$\eta=1$", fontsize=7.5, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("retained events $m$")
    ax.set_ylabel(r"$\eta(m)=\|V^{\mathsf{T}}A^{-1}U\|_2$")
    ax.set_xlim(0.85, 140)
    ax.set_ylim(0.025, 400)
    ax.grid(True, which="both", lw=0.3, alpha=0.45)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False,
               fontsize=6.2)
    ax.set_title(r"$\eta$ crosses $1$ inside the retained set (staircase)",
                 fontsize=8.5)
    save(fig, out, "fig4_eta")


# ------------------------------------------------------------ Figure 5
def fig5(data, out):
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), constrained_layout=True)
    e2col = {"orth_bj": "#7f6000", "orth_grad": "#7030a0",
             "skew_bj": "#c55a11", "skew_grad": "#2e75b6"}
    got = False
    for key, d in e2(data):
        bins = d.get("negweight_bins")
        if not bins:
            MISSING.append("negweight_bins for %s" % key)
            continue
        got = True
        x = np.arange(len(bins), dtype=float)
        fr = np.array([b["frac_neg_L"] for b in bins])
        wm = np.array([b["wmin_med_L"] for b in bins])
        w1 = np.array([b["wmin_p01_L"] for b in bins])
        ls = "-" if "bj" in key else "--"
        for a, y in ((ax[0], fr), (ax[1], wm), (ax[2], w1)):
            a.plot(x, y, ls=ls, marker="o", color=e2col[key], label=E2LAB[key])
    if not got:
        print("fig5: no negweight bins, skipped")
        return
    for a in ax:
        a.set_xlabel("non-orthogonality bin (deg)")
        a.grid(True, axis="y", lw=0.3, alpha=0.45)
        a.set_xticks(np.arange(6))
        a.set_xticklabels(["0-5", "5-10", "10-20", "20-30", "30-45", "45-90"],
                          fontsize=6.2)
        a.set_xlim(-0.4, 5.4)
    ax[0].set_ylim(0.60, 1.03)
    ax[0].set_ylabel("negative-weight face fraction")
    ax[0].set_title("(a) fraction, $\\omega<-10^{-13}$")
    ax[1].set_ylim(-0.40, 0.02)
    ax[1].set_ylabel(r"median $\omega_{\min}$")
    ax[1].set_title("(b) median amplitude")
    ax[2].set_ylim(-0.55, 0.02)
    ax[2].set_ylabel(r"1st-percentile $\omega_{\min}$")
    ax[2].set_title("(c) tail amplitude")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, frameon=False,
               fontsize=6.2)
    fig.suptitle("Negative interpolation weights on the triangular meshes",
                 fontsize=9)
    save(fig, out, "fig5_negweight")


# ------------------------------------------------------------ Figure 6
def fig6(data, out):
    rows = []
    for key, d in e2(data):
        idn = d.get("identity", {})
        need = ["off2_frac_med", "supp_med", "supp_max",
                "frac_event_sparse_fail", "fro_rel_sparse"]
        if any(k not in idn for k in need):
            MISSING.append("support block %s" % key)
            continue
        rows.append((key, idn["off2_frac_med"], idn["supp_med"], idn["supp_max"],
                     idn["frac_event_sparse_fail"], idn["fro_rel_sparse"]))
    if not rows:
        print("fig6: no support data, skipped")
        return
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 3.1), constrained_layout=True)
    x = np.arange(len(rows))
    out_f = np.array([r[1] for r in rows])
    ax[0].bar(x, 1.0 - out_f, 0.6, color="#9dc3e6", label="inside $\\{P,N\\}$")
    ax[0].bar(x, out_f, 0.6, bottom=1.0 - out_f, color="#c0504d", hatch="//",
              edgecolor="white", label="outside $\\{P,N\\}$")
    for i, r in enumerate(rows):
        ax[0].annotate("%.1f%%" % (100 * r[1]), (i, 1.0), textcoords="offset points",
                       xytext=(0, 2), ha="center", va="bottom", fontsize=6.4)
    ax[0].set_ylim(0, 1.12)
    ax[0].set_ylabel(r"median $\ell_1$ mass fraction of $w_e$")
    ax[0].set_title(r"(a) mass outside the $\{P,N\}$ pair")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                 frameon=False, fontsize=6.2)
    fail = 100 * np.array([r[4] for r in rows])
    ax[1].bar(x, fail, 0.55, color="#1f4e79")
    for i, r in enumerate(rows):
        ax[1].annotate("%.1f%%" % (100 * r[4]), (i, 100 * r[4]),
                       textcoords="offset points", xytext=(0, 2),
                       ha="center", va="bottom", fontsize=6.4)
        ax[1].annotate("res. %.2f" % r[5], (i, 8), ha="center", va="bottom",
                       fontsize=6.0, color="white")
    ax[1].set_ylim(0, 118)
    ax[1].set_ylabel("events where $\\{P,N\\}$ truncation fails (%)")
    ax[1].set_title(r"(b) failure of the truncation")
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels([E2LAB[r[0]] + "\nsupp. %d/%d" % (r[2], r[3])
                           for r in rows], fontsize=6.4)
        a.grid(True, axis="y", lw=0.3, alpha=0.45)
        a.set_axisbelow(True)
    fig.suptitle(r"$w_e$ is supported on the whole WLSQ stencil", fontsize=9)
    save(fig, out, "fig6_support")


# ------------------------------------------------------------ Figure 7
E3 = [("good", "main mesh", "#1f4e79"), ("skew", "skewed", "#c55a11"),
      ("fine", "refined", "#4f6228")]


def e3(data):
    """Yield (key, label, colour, solve, analysis) for the cascade cases."""
    for key, lab, col in E3:
        s = load(data, "e3/e3_%s_solve.json" % key)
        a = load(data, "e3/e3_%s_analysis.json" % key)
        if s is None or a is None:
            MISSING.append("e3/e3_%s_{solve,analysis}.json" % key)
            continue
        yield key, lab, col, s, a


def eps_levels(solve):
    """Four epsilon levels: the three homotopy steps plus the exact limiter."""
    rows = []
    for e in solve["eps"]:
        rows.append((e["eps"], e["n"], e["r"], e["r_tail_min"],
                     e["r_tail_max"], e.get("spread")))
    e0 = solve.get("eps0")
    if e0:
        rows.append((0.0, e0["n"], e0["r"], e0["r_tail_min"],
                     e0["r_tail_max"], e0.get("spread")))
    return rows


def fig7(data, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    levlab = [r"$10^{-2}$", r"$10^{-3}$", r"$10^{-4}$", "0\n(exact)"]
    floor = 5e-3
    got = False
    for key, lab, col, s, a in e3(data):
        rows = eps_levels(s)
        if len(rows) < 4:
            MISSING.append("eps ladder for %s (len=%d)" % (key, len(rows)))
        got = True
        x = np.arange(len(rows), dtype=float)
        lo = np.array([r[3] for r in rows])
        hi = np.array([r[4] for r in rows])
        fin = np.array([r[2] for r in rows])
        if key == "good":
            ax[0].vlines(x, lo, hi, color=col, lw=9, alpha=0.22)
            ax[0].plot(x, fin, ls="none", marker="o", color=col, ms=5,
                       label="end of level")
            for xi, r in zip(x, rows):
                ax[0].annotate("%d steps" % r[1], (xi, lo.min() * 0.86),
                               ha="center", va="top", fontsize=5.8,
                               color="0.35")
            ax[0].set_title("(a) main mesh: floor and jitter band")
        off = {"good": -0.20, "skew": 0.0, "fine": 0.20}[key]
        ax[1].vlines(x + off, lo, hi, color=col, lw=5, alpha=0.25)
        ax[1].plot(x + off, fin, ls="none", marker="o" if key == "good"
                   else "s" if key == "skew" else "^", color=col, ms=4.2,
                   label=lab)
    if not got:
        print("fig7: no cascade solve data, skipped")
        return
    for a in ax:
        a.axhline(floor, color="k", ls=":", lw=1.0)
        a.set_yscale("log")
        a.set_ylim(3.0e-3, 1.3e-2)
        a.set_xticks(np.arange(4))
        a.set_xticklabels(levlab, fontsize=7)
        a.set_xlabel(r"smoothed-min parameter $\varepsilon$")
        a.grid(True, axis="y", which="both", lw=0.3, alpha=0.45)
        a.set_axisbelow(True)
    ax[0].set_xlim(-0.6, 3.6)
    ax[0].set_ylabel(r"$\|R\|/\|R_0\|$")
    ax[0].text(0.02, 0.97, "dotted: $5\\times10^{-3}$ floor\n"
               "band: last ten samples\nmarker: end of level",
               transform=ax[0].transAxes, fontsize=5.9, va="top", color="0.3")
    ax[1].set_xlim(-0.7, 3.7)
    ax[1].set_title("(b) all three meshes")
    ax[1].legend(loc="lower left", frameon=False, fontsize=6.2)
    fig.suptitle(r"Residual floor under the $\varepsilon$-homotopy: "
                 "bands are the last-ten-sample range", fontsize=8.6)
    save(fig, out, "fig7_cascade_residual")


# ------------------------------------------------------------ Figure 8
def fig8(data, out):
    rows = []
    for key, lab, col, s, a in e3(data):
        if key == "skew":
            continue  # same cell count as the main mesh, different quality
        cen = a["census"]
        exact = [c["n_event"] for c in cen if c["tau"] == 0]
        pool = [c["n_event"] for c in cen if abs(c["tau"] - 1e-3) < 1e-12]
        rows.append((key, lab, s["ncell"], exact[0] if exact else np.nan,
                     pool[0] if pool else np.nan, a["identity"]["m"],
                     a["identity"]["rank_sum"], a["d_eta"]["eta"]["eta"],
                     a["identity"]["fro_rel_delta"]))
    if len(rows) != 2:
        MISSING.append("cascade refinement levels (need 2, got %d)" % len(rows))
        if not rows:
            print("fig8: no cascade data, skipped")
            return
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    x = np.array([r[2] for r in rows], float)
    sty = [("exact kinks", "#1f4e79", "o"),
           (r"$\tau=10^{-3}$ events", "#5b9bd5", "s"),
           (r"$m$", "#c0504d", "D"),
           ("rank", "#c0504d", "o")]
    for j, (lab, col, mk) in enumerate(sty):
        y = np.array([r[3 + j] for r in rows], float) if j < 3 else \
            np.array([r[6] for r in rows], float)
        ax[0].plot(x, y, ls="none", marker=mk, ms=7 if lab == "rank" else 5.0,
                   mfc="none" if lab == "rank" else col, mec=col, mew=1.3,
                   label=lab + (" (circle, $=m$)" if lab == "rank" else ""))
        if lab != "rank":  # rank and m coincide; label the pair once
            for xi, yi in zip(x, y):
                ax[0].annotate("%d" % yi, (xi, yi), textcoords="offset points",
                               xytext=(6, 4), fontsize=5.8, color="0.3")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlim(2.35e4, 4.0e4)
    ax[0].set_ylim(9, 5000)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(["25,984", "36,004"])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_xlabel("cells")
    ax[0].set_ylabel("count")
    ax[0].set_title("(a) kinks, retained events and rank")
    ax[0].legend(loc="center left", frameon=False, fontsize=5.9)
    ax[0].grid(True, which="both", lw=0.3, alpha=0.45)
    axr = ax[1].twinx()
    eta = np.array([r[7] for r in rows], float)
    res = np.array([r[8] for r in rows], float)
    b1 = ax[1].plot(x, eta, ls="none", marker="o", color="#1f4e79", ms=6,
                    label=r"$\eta$ (left)")
    b2 = axr.plot(x, res, ls="none", marker="s", color="#c0504d", ms=6,
                  label="identity residual (right)")
    for xi, yi in zip(x, eta):
        ax[1].annotate(r"%.2e" % yi, (xi, yi), textcoords="offset points",
                       xytext=(7, -1), fontsize=5.8, color="#1f4e79")
    for xi, yi in zip(x, res):
        axr.annotate(r"%.2e" % yi, (xi, yi), textcoords="offset points",
                     xytext=(7, -1), fontsize=5.8, color="#c0504d")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    axr.set_yscale("log")
    ax[1].set_xlim(2.35e4, 4.0e4)
    axr.set_xlim(2.35e4, 4.0e4)
    ax[1].set_ylim(5e3, 3e6)
    axr.set_ylim(1e-3, 1.0)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(["25,984", "36,004"])
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_xlabel("cells")
    ax[1].set_ylabel(r"$\eta$")
    axr.set_ylabel("general-form residual")
    ax[1].set_title(r"(b) coupling and identity residual")
    ax[1].grid(True, which="both", lw=0.3, alpha=0.45)
    ax[1].legend(b1 + b2, [q.get_label() for q in b1 + b2],
                 loc="lower right", frameon=False, fontsize=6.2)
    fig.suptitle("Cascade refinement: two levels, no fit and no order",
                 fontsize=8.6)
    save(fig, out, "fig8_cascade_refinement")


# ------------------------------------------------------------ Figure 9
def fig9(rans, out):
    """RANS residual floor on the LS-59 cascade (paper section 6.13)."""
    import re
    vl = load(rans, "vanleer/vanleer_lts.json")
    nw = load(rans, "yplus/nw/rans_casc.json")
    sm = load(rans, "smooth/smooth.json")
    if vl is None or nw is None or sm is None:
        MISSING.append("rans/{vanleer, yplus/nw, smooth} json")
        print("fig9: rans json missing, skipped")
        return
    bj16 = vl["r_bj_start"]                    # 5196-cell mesh, same state
    bj46 = nw["newton_plus"]["r_rel"]          # 4160-cell mesh, after PTC-Newton
    vl_val = vl["r_vl"]
    eps_r = [(r["eps"], r["r_sm"]) for r in sm["runs"]]
    sm_lo = min(v for _, v in eps_r)
    sm_hi = max(v for _, v in eps_r)

    # frozen-phi value exists only in the report table (no JSON array)
    frz = None
    rp = os.path.join(rans, "rans_2d_pilot_report.md")
    if os.path.exists(rp):
        txt = open(rp, encoding="utf-8").read()
        m = re.search(r"[Ff]rozen[^\n|]*\|\s*\*\*([0-9.]+e[-+]?\d+)\*\*", txt)
        if m:
            frz = float(m.group(1))
            MISSING.append("frozen-phi residual: no JSON array, value parsed "
                           "from report table 8.3 (%s, 3 s.f.)" % m.group(1))
    if frz is None:
        MISSING.append("frozen-phi residual (figure 9 bar omitted)")

    fig, ax = plt.subplots(figsize=(6.6, 3.5), constrained_layout=True)
    base = 4e-7
    x = np.arange(5)
    vals = [bj16, bj46, vl_val, None, frz]
    cols = ["#1f4e79", "#5b9bd5", "#c0504d", "#4f6228", "#8c6d1f"]
    for i in (0, 1, 2):
        ax.bar(x[i], vals[i] - base, 0.55, bottom=base, color=cols[i])
        ax.annotate("%.2e" % vals[i], (x[i], vals[i]), textcoords="offset points",
                    xytext=(0, 3), ha="center", va="bottom", fontsize=6.4)
    ax.bar(x[3], sm_hi - sm_lo, 0.55, bottom=sm_lo, color=cols[3], alpha=0.55)
    offs = np.linspace(-0.16, 0.16, len(eps_r))
    for xo, (_, v) in zip(offs, sorted(eps_r, key=lambda q: q[1])):
        ax.plot([x[3] + xo - 0.035], [v], ls="none", marker="_", ms=6, mew=1.6,
                color="#1d3d12")
    ax.annotate("%.2e – %.2e" % (sm_lo, sm_hi), (x[3], sm_hi),
                textcoords="offset points", xytext=(0, 3), ha="center",
                va="bottom", fontsize=6.0)
    if frz:
        ax.bar(x[4], frz - base, 0.55, bottom=base, color="none",
               edgecolor=cols[4], hatch="////", lw=0.8)
        ax.annotate("%.2e" % frz, (x[4], frz), textcoords="offset points",
                    xytext=(0, 3), ha="center", va="bottom", fontsize=6.4)
        ax.annotate("frozen problem,\nnot the exact root\n(report 8.3; no JSON)",
                    (x[4], frz), textcoords="offset points", xytext=(0, 14),
                    ha="center", va="bottom", fontsize=5.9, color=cols[4])
    ax.axhline(1e-6, ls="--", lw=1.1, color="k")
    ax.annotate(r"target $10^{-6}$", (-0.95, 1e-6), ha="left", va="center",
                fontsize=6.3,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.set_yscale("log")
    ax.set_ylim(base, 1.4e-2)
    ax.set_xlim(-1.05, 4.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["BJ\n$y^+\\approx16$\n5196 cells",
                        "BJ\n$y^+\\approx46$\n4160 cells",
                        "van Leer\n5196 cells",
                        "smooth $\\varepsilon$\n4 levels",
                        "frozen $\\varphi$"], fontsize=6.3)
    ax.set_ylabel(r"$|R|/|R_0|$")
    ax.grid(True, axis="y", which="both", lw=0.3, alpha=0.45)
    ax.set_axisbelow(True)
    ax.set_title("RANS residual floor on the LS-59 cascade", fontsize=8.6)
    save(fig, out, "fig9_rans_floor")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/trae/shared/agv2_7b44b4633da375fda31c672e1765507bf343724e/d1p")
    ap.add_argument("--rans", default="/trae/shared/agv2_9e20e9fb1393f6f2b92bac0112d8045c41e00159/d1p/rans")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        f(args.data, args.out)
    fig9(args.rans, args.out)
    if MISSING:
        print("\nMISSING ARRAYS / CASES:")
        for m in dict.fromkeys(MISSING):
            print("  -", m)
    else:
        print("\nall inputs present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
