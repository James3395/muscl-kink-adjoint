"""Cost model, E1/E3 core-hour estimates and bottleneck attribution.

Reads the per-case JSONs produced by run_pilot.py, plus 2d_single_core.json
and 2d_hw.json, and prints (and writes) the estimate table.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(tag):
    with open(os.path.join(HERE, f"2d_analysis_{tag}.json")) as fh:
        return json.load(fh)


def med(xs):
    return float(np.median(xs)) if len(xs) else float("nan")


def per_iter(d):
    st = d["timings"]["steps"]
    ok = [s for s in st if s.get("conv")]
    jac = med([s["t_jac"] / max(s["its"], 1) for s in ok])
    lu = med([s["t_lu"] / max(s["its"], 1) for s in ok])
    res = med([s["t_res"] / max(3 * s["its"], 1) for s in ok])
    its = med([s["its"] for s in ok])
    return dict(jac=jac, lu=lu, res=res, its=its, nstep=len(ok),
                nfail=d["timings"].get("nfail", 0))


def main():
    cases = {}
    for nx in (64, 128):
        for lim in ("minmod", "vanleer"):
            tag = f"{nx}_{lim}"
            if not os.path.exists(os.path.join(HERE, f"2d_analysis_{tag}.json")):
                continue
            d = load(tag)
            p = per_iter(d)
            p["mem_mb"] = d["timings"]["mem_peak_mb"]
            p["wall"] = d["timings"]["t_wall"]
            p["cells"] = nx * nx
            p["t_newton_iter_wall"] = p["jac"] + p["lu"] + p["res"]
            cases[tag] = p

    hw = {}
    if os.path.exists(os.path.join(HERE, "2d_hw.json")):
        hw = json.load(open(os.path.join(HERE, "2d_hw.json")))
    sc = {}
    if os.path.exists(os.path.join(HERE, "2d_single_core.json")):
        sc = json.load(open(os.path.join(HERE, "2d_single_core.json")))

    print("### per-Newton-iteration cost")
    print("| case | cells | its/step | t_jac (s) | t_lu (s) | t_res (s) | "
          "t_iter (s) | LU frac | peak mem (MB) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for tag, p in cases.items():
        print(f"| {tag} | {p['cells']} | {p['its']:.1f} | {p['jac']:.3f} | "
              f"{p['lu']:.3f} | {p['res']:.4f} | {p['t_newton_iter_wall']:.3f} | "
              f"{p['lu']/p['t_newton_iter_wall']*100:.0f}% | {p['mem_mb']:.0f} |")

    # ---- extrapolation in N ------------------------------------------------
    fit = {}
    for lim in ("minmod", "vanleer"):
        xs, yj, yl = [], [], []
        for nx in (64, 128):
            tag = f"{nx}_{lim}"
            if tag in cases:
                xs.append(nx * nx)
                yj.append(cases[tag]["jac"])
                yl.append(cases[tag]["lu"])
        if len(xs) == 2:
            a_j = yj[1] / xs[1]          # per cell
            p_l = np.log(yl[1] / yl[0]) / np.log(xs[1] / xs[0])
            c_l = yl[0] / xs[0] ** p_l
            fit[lim] = dict(per_cell_jac=a_j, lu_exp=float(p_l), lu_coef=float(c_l))
    print("\n### fitted model  t_jac = a*N,  t_lu = c*N^p")
    for lim, f in fit.items():
        print(f"- {lim}: a={f['per_cell_jac']*1e6:.2f} us/cell, p={f['lu_exp']:.2f}, "
              f"c={f['lu_coef']:.3e}")

    print("\n### E1: 64/128/256 x {minmod, vanleer}, 20 Newton iterations each")
    rows = []
    B256 = {}
    if os.path.exists(os.path.join(HERE, "2d_256.json")):
        B256 = json.load(open(os.path.join(HERE, "2d_256.json")))
    for nx in (64, 128, 256):
        N = nx * nx
        for lim in ("minmod", "vanleer"):
            f = fit[lim]
            t_j = f["per_cell_jac"] * N
            t_l = f["lu_coef"] * N ** f["lu_exp"]
            if nx == 256 and lim in B256:     # measured 256^2 data point
                t_j = B256[lim]["t_jac"]
                t_l = B256[lim]["t_lu"]
            t_tot = 20 * (t_j + t_l)
            rows.append(dict(grid=f"{nx}^2", lim=lim, N=N, t_jac_iter=t_j,
                             t_lu_iter=t_l, core_s_20=float(t_tot),
                             core_h_20=float(t_tot / 3600)))
            print(f"| {nx}^2 | {lim} | {N} | {t_j:.2f} | {t_l:.2f} | "
                  f"{t_tot/3600:.2f} |")
    print("\n| grid | limiter | N | t_jac/it (s) | t_lu/it (s) | core-h (20 its) |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['grid']} | {r['lim']} | {r['N']} | {r['t_jac_iter']:.2f} | "
              f"{r['t_lu_iter']:.2f} | {r['core_h_20']:.2f} |")

    # ---- E3: transonic cascade --------------------------------------------
    # assumptions (documented in the report):
    # single passage 2D mid-span O-grid, N = 1e5 cells; 40 Newton iterations
    # per operating point (steady Newton, 4-8 iterations x 6-10 CFL stages);
    # kernel surcharge x1.8 for curvilinear metrics + BC + limiter on 2 families
    print("\n### E3: transonic cascade (2D mid-span, N=1e5, 40 Newton its/point)")
    e3 = {}
    for lim in ("minmod", "vanleer"):
        f = fit[lim]
        N = 1e5
        t_j = 1.8 * f["per_cell_jac"] * N * 40
        t_l = f["lu_coef"] * N ** f["lu_exp"] * 40
        e3[lim] = dict(core_h_kernel=t_j / 3600, core_h_lu=t_l / 3600,
                       core_h_total=(t_j + t_l) / 3600)
        print(f"- {lim}: kernel {t_j/3600:.1f} core-h, LU {t_l/3600:.1f} core-h, "
              f"total {(t_j+t_l)/3600:.1f} core-h per operating point")
    sweep = {lim: 6 * v["core_h_total"] for lim, v in e3.items()}
    print("- 6-point operating map: " + ", ".join(f"{k} {v:.0f} core-h" for k, v in sweep.items()))

    out = dict(cases=cases, fit=fit, e1=rows, e3=e3, e3_sweep=sweep, hw=hw, single_core=sc)
    json.dump(out, open(os.path.join(HERE, "2d_estimates.json"), "w"), indent=1)
    print("\nwrote 2d_estimates.json")


if __name__ == "__main__":
    main()
