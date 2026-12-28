"""Assemble 2d_pilot.md from the JSON artefacts (all numbers are measured)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAGS = ["64_minmod", "64_vanleer", "128_minmod", "128_vanleer"]


def g(tag):
    p = os.path.join(HERE, f"2d_analysis_{tag}.json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


D = {t: g(t) for t in TAGS}
HW = json.load(open(os.path.join(HERE, "2d_hw.json"))) if os.path.exists(
    os.path.join(HERE, "2d_hw.json")) else {}
SC = json.load(open(os.path.join(HERE, "2d_single_core.json"))) if os.path.exists(
    os.path.join(HERE, "2d_single_core.json")) else {}
B256 = json.load(open(os.path.join(HERE, "2d_256.json"))) if os.path.exists(
    os.path.join(HERE, "2d_256.json")) else {}
EST = json.load(open(os.path.join(HERE, "2d_estimates.json"))) if os.path.exists(
    os.path.join(HERE, "2d_estimates.json")) else {}


def fm(x, n=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        if x != 0 and (abs(x) >= 1e4 or abs(x) < 1e-3):
            return f"{x:.{n-1}e}"
        return f"{x:.{n}f}"
    return str(x)


T = {}
for tag, d in D.items():
    if d is None:
        continue
    k = tag.replace("_", "")
    T[f"flow_{k}"] = (f"Ma {fm(d['flow']['max_mach'],2)}, "
                      f"p in [{fm(d['flow']['min_p'],2)},{fm(d['flow']['max_p'],2)}], "
                      f"strong jumps {d['flow']['n_cell_strong_jump']}")
    i = d["identity"]
    T[f"idn_{k}"] = fm(i["fro_rel"], 2)
    T[f"idnmax_{k}"] = fm(i["max_abs"], 2)
    T[f"m_{k}"] = str(i["n_term"])
    T[f"rank_{k}"] = str(i["rank_sum"])
    T[f"dmed_{k}"] = fm(d["d"]["med_abs"], 4)
    T[f"eta_{k}"] = fm(d["eta"]["eta"], 3)
    T[f"cond_{k}"] = fm(d["A"]["cond_est"], 2)
    T[f"condreg_{k}"] = fm(d["A"]["cond_est_reg"], 2)
    T[f"wall_{k}"] = fm(d["timings"]["t_wall"], 1)
    T[f"mem_{k}"] = fm(d["timings"]["mem_peak_mb"], 0)
    T[f"its_{k}"] = "/".join(str(s["its"]) for s in d["timings"]["steps"])
    T[f"nstep_{k}"] = str(len(d["timings"]["steps"]))
    T[f"nmul_{k}"] = str(d["multi_face"]["n_cell_ge2"])
    T[f"act_{k}"] = fm(d["limiter_active_frac"]["x"], 2)
    if "sigma1" in d:
        T[f"d1_{k}"] = fm(d["sigma1"]["d_med"], 4)
        T[f"eta1_{k}"] = fm(d["sigma1"]["eta"], 3)
    if EST.get("cases", {}).get(tag):
        c = EST["cases"][tag]
        T[f"titer_{k}"] = fm(c["t_newton_iter_wall"], 2)
        T[f"lufrac_{k}"] = fm(c["lu"] / c["t_newton_iter_wall"] * 100, 0)
        T[f"jac_{k}"] = fm(c["jac"], 2)
        T[f"lu_{k}"] = fm(c["lu"], 2)


def tab_census():
    L = ["| case | tau | r=0 (a=0) | r=1 (a=b) | r=inf (b=0) | total | per cell | per face | cells with >=2 events | hit faces |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t, d in D.items():
        if d is None:
            continue
        nf = 2 * d["timings"]["nx"] ** 2
        for c in d["census"]:
            L.append(f"| {t} | {c['tau']:g} | {c['by_type']['r0']} | {c['by_type']['r1']} | "
                     f"{c['by_type']['rinf']} | {c['n_event']} | {fm(c['per_cell_mean'],3)} | "
                     f"{fm(c['n_face']/nf,3)} | {c['n_cell_multi']} | {c['n_face']} |")
    return "\n".join(L)


def tab_flow():
    L = ["| case | cells | max Ma | rho | p | cells with strong pressure jump | limiter active fraction x/y |",
         "|---|---|---|---|---|---|---|"]
    for t, d in D.items():
        if d is None:
            continue
        fl = d["flow"]
        L.append(f"| {t} | {d['timings']['nx']**2} | {fm(fl['max_mach'],2)} | "
                 f"{fm(fl['min_rho'],2)}–{fm(fl['max_rho'],2)} | {fm(fl['min_p'],2)}–{fm(fl['max_p'],2)} | "
                 f"{fl['n_cell_strong_jump']} | {fm(d['limiter_active_frac']['x'],2)}/"
                 f"{fm(d['limiter_active_frac']['y'],2)} |")
    return "\n".join(L)


def tab_identity():
    L = ["| case | m | numerical rank | rel Frobenius residual | max abs residual | max abs(A+-A-) | same-state error | max|r-kappa| after snap | state perturbation | dropped events |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t, d in D.items():
        if d is None:
            continue
        i = d["identity"]
        L.append(f"| {t} | {i['n_term']} | {i['rank_sum']} | {fm(i['fro_rel'],2)} | {fm(i['max_abs'],2)} | "
                 f"{fm(i['scale'],3)} | {fm(d['same_state_rel'],2)} | {fm(d['snap']['max_dist_after'],2)} | "
                 f"{fm(d['snap']['pert_rel'],2)} | {d['snap'].get('n_dropped',0)} |")
    return "\n".join(L)


def tab_deta():
    L = ["| case | m | d median | d min | d max | eta spectral norm | cond(A) steady | cond(resolvent) | d median (sigma=1) | eta (sigma=1) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t, d in D.items():
        if d is None:
            continue
        L.append(f"| {t} | {d['eta']['m']} | {fm(d['d']['med_abs'],4)} | {fm(d['d']['min_abs'],4)} | "
                 f"{fm(d['d']['max_abs'],4)} | {fm(d['eta']['eta'],3)} | {fm(d['A']['cond_est'],2)} | "
                 f"{fm(d['A']['cond_est_reg'],2)} | {T.get('d1_'+t.replace('_',''),'—')} | "
                 f"{T.get('eta1_'+t.replace('_',''),'—')} |")
    return "\n".join(L)


def tab_etam():
    ms = sorted({e["m"] for t, d in D.items() if d for e in d["eta"]["eta_vs_m"]})
    L = ["| case | " + " | ".join(f"m={m}" for m in ms) + " |", "|---" * (len(ms) + 1) + "|"]
    for t, d in D.items():
        if d is None:
            continue
        row = {e["m"]: e["eta"] for e in d["eta"]["eta_vs_m"]}
        L.append(f"| {t} | " + " | ".join(fm(row.get(m), 3) for m in ms) + " |")
    return "\n".join(L)


def tab_cost():
    L = ["| case | explicit start-up | implicit steps | Newton per step | Newton total | t_jac (s) | t_lu (s) | t_res (s) | wall clock (s) | peak RSS (MB) | failed steps |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, d in D.items():
        if d is None:
            continue
        tm = d["timings"]
        its = [s["its"] for s in tm["steps"] if s.get("conv")]
        L.append(f"| {t} | {tm.get('n_exp','—')} | {len(its)} | {'/'.join(map(str,its))} | "
                 f"{tm['newton_total']} | {fm(tm['t_jac_total'],2)} | {fm(tm['t_lu_total'],2)} | "
                 f"{fm(tm['t_res_total'],3)} | {fm(tm['t_wall'],1)} | {fm(tm['mem_peak_mb'],0)} | "
                 f"{tm.get('nfail',0)} |")
    return "\n".join(L)


def tab_periter():
    if not EST.get("cases"):
        return ""
    L = ["| case | cells | Newton per step | t_jac/it (s) | t_lu/it (s) | t_res/it (s) | per iteration (s) | LU share |",
         "|---|---|---|---|---|---|---|---|"]
    for k, p in EST["cases"].items():
        L.append(f"| {k} | {p['cells']} | {fm(p['its'],1)} | {fm(p['jac'],3)} | {fm(p['lu'],3)} | "
                 f"{fm(p['res'],4)} | {fm(p['t_newton_iter_wall'],3)} | "
                 f"{fm(p['lu']/p['t_newton_iter_wall']*100,0)}% |")
    return "\n".join(L)


def tab_e1():
    if not EST.get("e1"):
        return ""
    L = ["| mesh | limiter | N | t_jac/it (s) | t_lu/it (s) | core-h (20 iterations) |",
         "|---|---|---|---|---|---|"]
    for r in EST["e1"]:
        L.append(f"| {r['grid']} | {r['lim']} | {r['N']} | {fm(r['t_jac_iter'],2)} | "
                 f"{fm(r['t_lu_iter'],2)} | {fm(r['core_h_20'],2)} |")
    return "\n".join(L)


def tab_e3():
    if not EST.get("e3"):
        return ""
    L = ["| limiter | kernel core-hours | LU core-hours | per-case total | 6 cases |",
         "|---|---|---|---|---|"]
    for lim, v in EST["e3"].items():
        L.append(f"| {lim} | {fm(v['core_h_kernel'],1)} | {fm(v['core_h_lu'],1)} | "
                 f"{fm(v['core_h_total'],1)} | {fm(EST['e3_sweep'][lim],0)} |")
    return "\n".join(L)


def tab_hw():
    if not HW:
        return ""
    L = ["| item | measured value |", "|---|---|",
         f"| visible logical cores | {HW.get('nproc')} |",
         f"| dgemm peak | {HW.get('gemm_gflops')} GFLOPS |",
         f"| triad | {HW.get('triad_gflops')} GFLOPS |",
         f"| copy bandwidth | {HW.get('copy_gbs')} GB/s |",
         f"| machine balance | {HW.get('balance_flop_per_byte')} flop/byte |"]
    return "\n".join(L)


def tab_single():
    if not SC:
        return ""
    L = ["| mesh | cells | single-core t_res (ms) | single-core t_jac minmod (s) | single-core t_jac vanleer (s) |",
         "|---|---|---|---|---|"]
    for k in ("64", "128", "256"):
        if k in SC:
            v = SC[k]
            L.append(f"| {k}^2 | {v['cells']} | {v['t_res']*1e3:.2f} | {v['t_jac_minmod']:.2f} | "
                     f"{v['t_jac_vanleer']:.2f} |")
    return "\n".join(L)


def tab_256():
    if not B256:
        return ""
    L = ["| limiter | cells | nnz(J) | LU fill nnz | t_jac (s) | t_csr (s) | t_splu (s) | t_solve (s) | peak RSS (MB) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for lim, v in B256.items():
        L.append(f"| {lim} | {v['cells']} | {v['nnz']} | {v['fill']} | {fm(v['t_jac'],2)} | "
                 f"{fm(v['t_csr'],2)} | {fm(v['t_lu'],2)} | {fm(v['t_solve'],3)} | {fm(v['mem_mb'],0)} |")
    return "\n".join(L)


def tab_delta():
    return ("| limiter | kink | r position | phi'(-) | phi'(+) | delta=phi'(+)-phi'(-) | first-order slope coefficients (plus/minus) |\n"
            "|---|---|---|---|---|---|---|\n"
            "| minmod | kappa=0 | r=0 (a=0, b>0) | 0 | 1 | +1 | (1,0) / (0,0) |\n"
            "| minmod | kappa=1 | r=1 (a=b>0) | 1 | 0 | −1 | (0,1) / (1,0) |\n"
            "| minmod | pole | r=inf (b=0, a>0) | 0 | 0 | 0 | (0,1) / (0,0) |\n"
            "| van Leer | kappa=0 | r=0 (a=0, b>0) | 0 | 2 | +2 | (2,0) / (0,0) |\n"
            "| van Leer | pole | r=inf (b=0, a>0) | 0 | 0 | 0 | (0,2) / (0,0) |")


T["tab_flow"] = tab_flow()
T["tab_census"] = tab_census()
T["tab_identity"] = tab_identity()
T["tab_deta"] = tab_deta()
T["tab_etam"] = tab_etam()
T["tab_cost"] = tab_cost()
T["tab_periter"] = tab_periter()
T["tab_e1"] = tab_e1()
T["tab_e3"] = tab_e3()
T["tab_hw"] = tab_hw()
T["tab_single"] = tab_single()
T["tab_256"] = tab_256()
T["tab_delta"] = tab_delta()

# ---- scalar tokens used in the prose ------------------------------------
import platform
T["hw"] = (f"{HW.get('nproc','?')} visible cores / 10 GiB RAM, JAX {__import__('jax').__version__} (CPU, x64), "
           f"{platform.machine()}")
for tag, d in D.items():
    if d is None:
        continue
    k = tag.replace("_", "")
    T[f"pert_{k}"] = fm(d["snap"]["pert_rel"], 2)
    T[f"drop_{k}"] = str(d["snap"].get("n_dropped", 0))
    T[f"samestate_{k}"] = fm(d["same_state_rel"], 2)
    T[f"nnz_{k}"] = str(d["A"]["nnz"])
    c2 = [c for c in d["census"] if abs(c["tau"] - 1e-2) < 1e-12]
    if c2:
        c = c2[0]
        T[f"percell_{k}"] = fm(c["per_cell_mean"], 3)
        T[f"nfacefrac_{k}"] = fm(c["n_face"] / (2 * d["timings"]["nx"] ** 2), 3)
    c8 = [c for c in d["census"] if abs(c["tau"] - 1e-8) < 1e-12]
    if c8:
        T[f"c8_{k}"] = str(c8[0]["n_event"])
    em = d["eta"]["eta_vs_m"]
    if em:
        T[f"etagrow_{k}"] = fm(em[-1]["eta"] / max(em[0]["eta"], 1e-30), 1)
    T[f"etamaxm_{k}"] = str(em[-1]["m"]) if em else "—"

d64 = D.get("64_minmod")
if d64:
    rs = []
    for c in d64["census"]:
        if c["tau"] in (1e-1, 1e-2, 1e-3):
            rs.append(f"{c['n_event']/c['tau']:.2e}")
    T["tau_lin"] = " / ".join(rs)
    T["eta_growth"] = T.get("etagrow_64vanleer", "—")
if EST.get("fit"):
    T["lu_exp"] = f"{list(EST['fit'].values())[0]['lu_exp']:.2f}"
    T["e1_total"] = fm(sum(r["core_h_20"] for r in EST["e1"]), 2)
if EST.get("e3"):
    T["e3_total_minmod"] = fm(EST["e3"]["minmod"]["core_h_total"], 1)
    T["e3_sweep"] = fm(max(EST["e3_sweep"].values()), 0)
if B256:
    T["t_splu_256"] = fm(list(B256.values())[0]["t_lu"], 1)
    T["fill256"] = str(list(B256.values())[0]["fill"])
    T["nnz256"] = str(list(B256.values())[0]["nnz"])
    if D.get("128_minmod"):
        v0 = list(B256.values())[0]
        T["fill128"] = str(int(v0["fill"] / v0["nnz"] * D["128_minmod"]["A"]["nnz"]))


if not EST.get("fit"):
    pass
else:
    for lim, f in EST["fit"].items():
        T[f"fit_{lim}"] = (f"a={f['per_cell_jac']*1e6:.2f} us/cell (Jacobian), "
                           f"p={f['lu_exp']:.2f}, c={f['lu_coef']:.3e} (LU)")

TPL = open(os.path.join(HERE, "2d_pilot_template.md")).read()
for k, v in T.items():
    TPL = TPL.replace(f"@@{k}@@", str(v))
open(os.path.join(HERE, "2d_pilot.md"), "w").write(TPL)
print("wrote 2d_pilot.md", len(TPL), "chars")
left = [l for l in TPL.split("\n") if "@@" in l]
print("unfilled:", left[:10])
