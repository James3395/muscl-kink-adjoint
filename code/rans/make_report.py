"""Emit the numeric tables of 2d_pilot.md from the JSON artefacts."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAGS = ["64_minmod", "64_vanleer", "128_minmod", "128_vanleer"]


def g(tag):
    with open(os.path.join(HERE, f"2d_analysis_{tag}.json")) as fh:
        return json.load(fh)


def f(x, n=3):
    if x is None:
        return "-"
    if isinstance(x, float) and (abs(x) >= 1e5 or (x != 0 and abs(x) < 1e-3)):
        return f"{x:.{n-1}e}"
    return f"{x:.{n}f}"


def main():
    D = {t: g(t) for t in TAGS if os.path.exists(os.path.join(HERE, f"2d_analysis_{t}.json"))}
    L = []
    A = L.append

    A("## T1  Cases and solution state\n")
    A("| case | cells | max Ma | rho range | p range | cells with strong pressure jump | limiter active fraction (x/y) |")
    A("|---|---|---|---|---|---|---|")
    for t, d in D.items():
        fl = d["flow"]
        A(f"| {t} | {d['timings']['nx']**2} | {f(fl['max_mach'],3)} | "
          f"{f(fl['min_rho'],3)}–{f(fl['max_rho'],3)} | {f(fl['min_p'],3)}–{f(fl['max_p'],3)} | "
          f"{fl['n_cell_strong_jump']} | {fl['_x'] if False else f(d['limiter_active_frac']['x'],3)}/"
          f"{f(d['limiter_active_frac']['y'],3)} |")
    A("")

    A("## T2  Kink-face census (events / face / cell)\n")
    A("| case | tau | r=0 (a=0) | r=1 (a=b) | r=inf (b=0) | total | per cell | per face | multi-event cells (>=2) | hit faces |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for t, d in D.items():
        for c in d["census"]:
            nface_tot = 2 * d["timings"]["nx"] ** 2
            A(f"| {t} | {c['tau']:g} | {c['by_type']['r0']} | {c['by_type']['r1']} | "
              f"{c['by_type']['rinf']} | {c['n_event']} | {f(c['per_cell_mean'],4)} | "
              f"{f(c['n_face']/nface_tot,4)} | {c['n_cell_multi']} | {c['n_face']} |")
    A("")

    A("## T3  Rank-sum identity  A+ - A- = sum_e delta_e Phi_e w_e^T\n")
    A("| case | m (terms) | numerical rank | rel Frobenius residual | max|residual| | max|A+-A-| | same-state error | max|r-kappa| after snap | state perturbation |")
    A("|---|---|---|---|---|---|---|---|---|")
    for t, d in D.items():
        i = d["identity"]
        A(f"| {t} | {i['n_term']} | {i['rank_sum']} | {f(i['fro_rel'],3)} | {f(i['max_abs'],3)} | "
          f"{f(i['scale'],3)} | {f(d['same_state_rel'],3)} | {f(d['snap']['max_dist_after'],3)} | "
          f"{f(d['snap']['pert_rel'],3)} |")
    A("")

    A("## T4  d distribution and eta\n")
    A("| case | m | d median | d min | d max | eta=||V^T A_tau^-1 U||_2 | cond(A) steady | cond(A_tau) |")
    A("|---|---|---|---|---|---|---|---|")
    for t, d in D.items():
        A(f"| {t} | {d['eta']['m']} | {f(d['d']['med_abs'],4)} | {f(d['d']['min_abs'],4)} | "
          f"{f(d['d']['max_abs'],4)} | {f(d['eta']['eta'],3)} | {f(d['A']['cond_est'],3)} | "
          f"{f(d['A']['cond_est_reg'],3)} |")
    A("")

    A("### Growth of eta with the number of events m\n")
    ms = sorted({e["m"] for t, d in D.items() for e in d["eta"]["eta_vs_m"]})
    A("| case | " + " | ".join(f"m={m}" for m in ms) + " |")
    A("|---" * (len(ms) + 1) + "|")
    for t, d in D.items():
        row = {e["m"]: e["eta"] for e in d["eta"]["eta_vs_m"]}
        A(f"| {t} | " + " | ".join(f(row.get(m), 3) for m in ms) + " |")
    A("")

    A("## T5  Per-case wall clock / memory / Newton\n")
    A("| case | explicit start-up steps | implicit steps | Newton iterations per step | total Newton iterations | t_jac total (s) | t_lu total (s) | "
      "t_res total (s) | wall clock (s) | peak RSS (MB) | failed steps |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for t, d in D.items():
        tm = d["timings"]
        its = [s["its"] for s in tm["steps"] if s.get("conv")]
        A(f"| {t} | {tm.get('n_exp','-')} | {len(its)} | {'/'.join(map(str, its))} | "
          f"{tm['newton_total']} | {f(tm['t_jac_total'],2)} | {f(tm['t_lu_total'],2)} | "
          f"{f(tm['t_res_total'],3)} | {f(tm['t_wall'],2)} | {f(tm['mem_peak_mb'],0)} | {tm.get('nfail',0)} |")
    A("")

    if os.path.exists(os.path.join(HERE, "2d_hw.json")):
        hw = json.load(open(os.path.join(HERE, "2d_hw.json")))
        A("## T6  Hardware benchmark\n")
        A("| item | value |")
        A("|---|---|")
        A(f"| logical cores | {hw.get('nproc')} |")
        A(f"| dgemm peak (GFLOPS) | {hw.get('gemm_gflops')} |")
        A(f"| triad (GFLOPS) | {hw.get('triad_gflops')} |")
        A(f"| copy bandwidth (GB/s) | {hw.get('copy_gbs')} |")
        A(f"| machine balance (flop/byte) | {hw.get('balance_flop_per_byte')} |")
        A("")

    if os.path.exists(os.path.join(HERE, "2d_estimates.json")):
        e = json.load(open(os.path.join(HERE, "2d_estimates.json")))
        A("## T7  Cost per Newton iteration\n")
        A("| case | cells | its/step | t_jac (s) | t_lu (s) | t_res (s) | per iteration (s) | LU share |")
        A("|---|---|---|---|---|---|---|---|")
        for k, p in e["cases"].items():
            A(f"| {k} | {p['cells']} | {f(p['its'],1)} | {f(p['jac'],3)} | {f(p['lu'],3)} | "
              f"{f(p['res'],4)} | {f(p['t_newton_iter_wall'],3)} | {f(p['lu']/p['t_newton_iter_wall']*100,0)}% |")
        A("")
        A("### Fit  t_jac = a*N,  t_lu = c*N^p\n")
        for lim, ff in e["fit"].items():
            A(f"- {lim}: a = {ff['per_cell_jac']*1e6:.2f} us/cell, p = {ff['lu_exp']:.2f}, "
              f"c = {ff['lu_coef']:.3e}")
        A("")
        A("### E1 estimate (20 Newton iterations)\n")
        A("| grid | limiter | N | t_jac/iter (s) | t_lu/iter (s) | core-h (20 its) |")
        A("|---|---|---|---|---|---|")
        for r in e["e1"]:
            A(f"| {r['grid']} | {r['lim']} | {r['N']} | {f(r['t_jac_iter'],2)} | "
              f"{f(r['t_lu_iter'],2)} | {f(r['core_h_20'],2)} |")
        A("")
        A("### E3 estimate (2D mid-span cascade, N=1e5, 40 Newton iterations per case)\n")
        A("| limiter | kernel core-hours | LU core-hours | total (core-h) | 6 cases (core-h) |")
        A("|---|---|---|---|---|")
        for lim, v in e["e3"].items():
            A(f"| {lim} | {f(v['core_h_kernel'],1)} | {f(v['core_h_lu'],1)} | "
              f"{f(v['core_h_total'],1)} | {f(e['e3_sweep'][lim],0)} |")
        A("")

    if os.path.exists(os.path.join(HERE, "2d_single_core.json")):
        sc = json.load(open(os.path.join(HERE, "2d_single_core.json")))
        A("## T8  Single-core kernel cost\n")
        A("| grid | cells | t_res (ms) | t_jac minmod (s) | t_jac vanleer (s) |")
        A("|---|---|---|---|---|")
        for k in ("64", "128", "256"):
            if k in sc:
                v = sc[k]
                A(f"| {k}^2 | {v['cells']} | {v['t_res']*1e3:.2f} | {v['t_jac_minmod']:.2f} | "
                  f"{v['t_jac_vanleer']:.2f} |")
        A("")

    out = os.path.join(HERE, "2d_tables.md")
    open(out, "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
