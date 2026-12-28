# How figures 1-9 were produced

This directory holds the finished versions of figures 1-9 of `paper_v3.md` (PNG at 300 dpi plus vector PDF), the generating script and the input manifest.
Figures 1-8 come from E1/E2/E3 (`agv2_7b44…/d1p`); figure 9 comes from the RANS pilot runs (`agv2_9e20…/d1p/rans`).

## 0. Reproduction

```bash
python3 -m venv /tmp/figvenv && /tmp/figvenv/bin/pip install matplotlib numpy
/tmp/figvenv/bin/python make_figures.py \
    --data /trae/shared/agv2_7b44b4633da375fda31c672e1765507bf343724e/d1p \
    --rans /trae/shared/agv2_9e20e9fb1393f6f2b92bac0112d8045c41e00159/d1p/rans \
    --out  .
```

- Dependencies: matplotlib 3.11.0, numpy 2.5.3, font DejaVu Sans (no external LaTeX).
- The script only reads JSON; it performs no interpolation, extrapolation or recomputation. If a field is missing it skips that panel and prints `MISSING` to the terminal.
- Data source directory (written `d1p/` below):
  - `d1p/e1/e1_{64,128,256}_{minmod,vanleer}_analysis.json`
  - `d1p/e2/e2out/e2_{orth,skew}_{bj,grad}_analysis.json`
  - `d1p/e3/e3_{good,skew,fine}_{solve,analysis}.json`
  - `d1p/rans/{vanleer,yplus,smooth}/*.json` + `d1p/rans/rans_2d_pilot_report.md` (figure 9)
  - Reports: `d1p/e1_report.md`, `d1p/e2/e2_report.md`, `d1p/e3/e3_report.md` (used to cross-check numbers, not used for plotting)

## 1. Inputs per figure

### Figure 1 `fig1_census_tau.png`

| item | content |
|---|---|
| input files | `e1/e1_64_minmod_analysis.json`, `e1_64_vanleer`, `e1_128_minmod`, `e1_128_vanleer`, `e1_256_minmod` (same-named `_analysis.json`) |
| fields used | `census[*].tau`, `census[*].n_event` (whole domain); `census_interior[*].tau`, `census_interior[*].n_event` (interior) |
| panels | (a) whole-domain event count vs tau; (b) interior event count vs tau. Both log-log |
| notes | in (b) points whose count is 0 are drawn as open markers placed on the y=0.22 floor line (stated in the figure), so that the log axis does not drop them. The tau grid has five levels, 1e-2…1e-6 |
| missing | **256² van Leer was not run** (`e1_256_vanleer_analysis.json` does not exist), hence only 5 curves; according to §7 of `e1_report.md` that row is itself an extrapolated value, so it is not added |

### Figure 2 `fig2_meshtype.png`

| item | content |
|---|---|
| input files | `e1/e1_64_minmod_analysis.json`, `e1/e1_64_vanleer_analysis.json` |
| fields used | `gridtype[mesh][k][6]` = "interior event count / interior cell count" at that tau (the interior version of `per_cell`); the tau=1e-4 row is used |
| mesh family | `uniform_64`, `uniform_64x128`, `uniform_128x64`, `stretched_y`, `stretched_x` (bicubic resampling of the same physical field) |
| panels | grouped bars: five meshes x two limiters, vertical axis is the interior kink density (log) |
| key numbers | minmod density range 3.5x; van Leer range 93x (`stretched_y` drops from 186 events to 2) |
| missing | none |

### Figure 3 `fig3_rank.png`

| item | content |
|---|---|
| input files | the five `e1/e1_*_analysis.json` plus the four `e2/e2out/e2_*_analysis.json` |
| fields used | `identity.m`, `identity.rank_sum`; residuals: `identity.fro_rel_general` for E1 and `identity.fro_rel_delta` for E2 (**the key names differ between the two JSON sets**: in E2 `fro_rel_delta` stores the "general form" residual, while the "delta form" is identically 0 in E2 and does not apply) |
| panels | (a) relative Frobenius residual vs m; (b) numerical rank vs m, with the y=m reference line |
| notes | each case has **only one m** (E1: 94/12/34/29/39; E2: 25/7/26/9) and the output contains no residual-versus-m sweep, so (a) shows markers only, **with no connecting line**, and the figure title says so; the numerical rank equals m point by point, so (b) lies on y=m |
| missing | an m sweep of the residual and of the numerical rank (`identity` stores a single point). A genuine curve would require rerunning the assembly for each m |

### Figure 4 `fig4_eta.png`

| item | content |
|---|---|
| input files | the same nine `*_analysis.json` as figure 3 |
| fields used | E1: `eta.eta_vs_m[*]` plus `eta.m`/`eta.eta` (last point); E2: `identity.eta.eta_vs_m[*]` plus `identity.m`/`identity.eta.eta` |
| panels | eta vs m, log-log, dashed line at eta=1; E1 solid = minmod, dashed = van Leer; E2 dash-dot |
| notes | `eta_vs_m` stops at m=8/16/32/64 and **the final m and eta of a case are stored separately**, so the script appends that last point as the final data point (a measured value, not an extrapolation); steps between measured points use `step(where="post")`, so no value is claimed between unmeasured m |
| missing | none (all nine cases present) |

### Figure 5 `fig5_negweight.png`

| item | content |
|---|---|
| input files | the four `e2/e2out/e2_*_analysis.json` |
| fields used | `negweight_bins[*].bin`, `frac_neg_L`, `wmin_med_L`, `wmin_p01_L` (L = face owner side) |
| panels | (a) fraction of faces with a negative weight; (b) median omega_min; (c) 1% quantile of omega_min; horizontal axis is the non-orthogonality bin (0-5…45-90, categorical axis) |
| key numbers | negative-weight faces 95.0%/95.2% (good), 94.9%/95.2% (strongly skewed); median omega_min -0.091/-0.139 -> -0.120/-0.162; global minimum -0.323 -> -0.572 |
| missing | none. The R side (`*_R` fields) is of the same order as the L side and is not plotted again |

### Figure 6 `fig6_support.png`

| item | content |
|---|---|
| input files | the four `e2/e2out/e2_*_analysis.json` |
| fields used | `identity.off2_frac_med` (median fraction of the l1 mass of omega_e lying outside {P,N}), `supp_med`, `supp_max`, `frac_event_sparse_fail`, `fro_rel_sparse` |
| panels | (a) stacked bars of the median l1 mass inside/outside {P,N}; (b) fraction of events where truncation fails, with the post-truncation relative residual written inside the bars |
| key numbers | outside mass 33.1/33.0/33.1/29.6%; failure rate 100/100/92.3/100%; residual 0.40/0.41/0.38/0.39; support 4/4 or 16/16 |
| missing | **a per-event l1 mass distribution** (`identity.events` only holds `cell/comp/k/type/r/gap`, without support or mass components), so (a) can only give median fractions rather than a histogram; support sizes are likewise available only as median/maximum |

### Figure 7 `fig7_cascade_residual.png`

| item | content |
|---|---|
| input files | `e3/e3_good_solve.json`, `e3_skew_solve.json`, `e3_fine_solve.json` |
| fields used | `eps[*].n/r/r_tail_min/r_tail_max` (eps=1e-2, 1e-3, 1e-4) plus `eps0.n/r/r_tail_min/r_tail_max` (eps=0), and `ncell` |
| panels | (a) for the main case, the tail min-max band of the four eps levels + an end-of-level marker per level + the 5e-3 floor line + the step count of each level; (b) the same convention for three meshes x four eps levels |
| key numbers | main-case end values 8.21e-3 / 6.85e-3 / 8.73e-3 / 5.32e-3; tail band widths 22%/49%/27%/52%; all three meshes sit in a limit cycle |
| missing | **no per-iteration residual series**: the JSON stores only `n` (steps) and the min/max of 10 tail samples per level, and `newton.hist` has a single point. So no |R|/|R0| vs iteration curve can be drawn, only the band plus the end value; moreover **the JSON has no tail median**, so the marker is the end-of-level value, not a median, as the caption states |

### Figure 8 `fig8_cascade_refinement.png`

| item | content |
|---|---|
| input files | `e3/e3_good_{solve,analysis}.json`, `e3/e3_fine_{solve,analysis}.json` |
| fields used | `ncell`; in `census` the `tau=0` (machine-exact kinks) and `tau=1e-3` (event pool) entries; `identity.m`, `identity.rank_sum`, `d_eta.eta.eta`, `identity.fro_rel_delta` (general-form residual) |
| panels | (a) exact kinks 1253->1877, tau=1e-3 events 1616->2404, m 17->23, numerical rank 17->23 vs cell count (log-log, no connecting line); (b) eta 15 677.82->4.7e5 (left axis) and residual 2.8e-2->2.7e-1 (right axis), both log |
| notes | only the two levels 2.6e4 and 3.6e4 (good/fine) are used; the strongly skewed level has 25 984 cells as well and only changes mesh quality, so it is not a refinement level and is not plotted. No line, no fit and no convergence order is claimed between the two points |
| missing | none |

### Figure 9 `fig9_rans_floor.png`

| item | content |
|---|---|
| input files | `rans/vanleer/vanleer_lts.json`, `rans/yplus/nw/rans_casc.json`, `rans/yplus/lts/rans_casc.json`, `rans/smooth/smooth.json`, `rans/rans_2d_pilot_report.md` |
| fields used | BJ $y^+\!\approx\!16$: `vanleer_lts.r_bj_start`; BJ $y^+\!\approx\!46$: `yplus/nw.rans_casc.newton_plus.r_rel`; van Leer: `vanleer_lts.r_vl`; smooth: the four levels of `smooth.runs[*].r_sm` (eps=1e-2/1e-3/1e-4/1e-5); frozen: **no JSON**, the value 2.93e-6 is taken by regex from row "frozen, round 3" of the §8.3 table in the report |
| graphics | log bar chart, five groups; smooth is drawn as a min-max floating band with four eps ticks; the frozen bar is hatched and annotated "frozen problem, not the exact root (report 8.3; no JSON)"; the $10^{-6}$ target line is dashed |
| exact values | 1.866222480731298e-3 (BJ16), 1.3896893359308105e-3 (BJ46, after Newton), 5.445522984997886e-3 (VL), 1.3127e-3-1.7975e-3 (four smooth levels), 2.93e-6 (frozen) |
| notes | bars start from the axis floor 4e-7 (standard practice on a log axis, not a claim of 0); the pure-LTS value on the same BJ46 mesh is 1.6006609478935302e-3, which is not plotted but is stated in the caption |
| missing | **there is no JSON array for the frozen-phi residual** (no frozen record anywhere under `rans/`, only the 3-significant-digit value in the report table). That bar is plotted from the report value with its source stated explicitly; it was neither recomputed nor extrapolated |

## 2. Summary of missing arrays / missing cases

1. `e1/e1_256_vanleer_analysis.json` **does not exist**: 256² van Leer was not run (§7 of `e1_report.md` marks it explicitly as requiring a cloud node and not measured). This affects figure 1 (one curve short) and figures 3/4 (one case point short). As instructed, nothing was added and nothing extrapolated.
2. The "residual and numerical rank versus m" sweep arrays for figure 3 do not exist (`identity` holds a single m/residual/rank set per case). The figure shows the measured single point only, with no connecting line.
3. The per-event support/mass arrays for figure 6 do not exist, only medians and maxima.
4. The per-iteration residual series and the tail median for figure 7 do not exist, only "steps + end value + tail min/max" per level. Figure 7 therefore has no |R|/|R0| vs iteration curve.
5. The frozen phi value for figure 9 has no JSON, only the 3 significant digits in §8.3 of the report; that group comes from the report table while the other four groups come from full-precision JSON fields.

## 3. Cross-check of figures 1-6 against the current captions

The captions of `paper_v3.md` were updated on 12-15 and largely agree with this batch of figures; the check is itemised below (only items needing action are listed):

| figure | status | note / suggestion |
|---|---|---|
| 1 | consistent | the caption already says "five curves only … 256² van Leer was not run" |
| 2 | **one change needed** | the caption says "the 64² minmod steady field resampled onto five meshes", but the van Leer bars come from the **64² van Leer steady field** (the two fields are each resampled), not from the same minmod field. Suggested wording: "the 64² steady field of each limiter resampled onto five meshes"; also the caption quotes the **count** 186->2 while the vertical axis is a **density**, so add "counts on the 3844-cell meshes, hence ratio identical to density" |
| 3 | essentially consistent | the caption says the numerical rank is on "the same axes", but the rank is in the right panel (b), not on the same axis; suggested wording "in the right panel" |
| 4 | consistent | - |
| 5 | suggestion to add | the figure has three panels (fraction / median omega_min / 1% quantile) while the caption mentions only "fraction and omega_min"; also the fraction falls to 0.684/0.859 in the 45-90° bin, so it is not "flat" throughout. Suggested wording: "flat up to 45°, lower in the 45-90° bin" |
| 6 | consistent | the caption already says "Median l1 mass fraction outside {P,N} … a summary, not a distribution", which matches the figure exactly |

## 4. Final captions for figures 7/8 (for the writing pass to adopt)

**Figure 7.** `figures/fig7_cascade_residual.png` — Residual floor and jitter band under the $\varepsilon$-homotopy on the LS-59 cascade. (a) Main mesh (25 984 cells): for each level $\varepsilon=10^{-2},10^{-3},10^{-4}$ and for the exact Barth–Jespersen limiter ($\varepsilon=0$), the band is the range of the last ten samples of $\lVert R\rVert/\lVert R_0\rVert$, the filled marker is the end-of-level value (which need not lie inside the band, since it is not one of those ten samples), the dotted line is the $5\times10^{-3}$ floor, and the step count of each level is printed beneath its band. (b) The same four levels on all three meshes. No per-iteration residual series was written by the run, so the bands are the only temporal information available; every level, including $\varepsilon=0$, sits in a limit cycle of $17\%$–$58\%$ band width and the residual does not fall monotonically as $\varepsilon$ is tightened.

**Figure 8.** `figures/fig8_cascade_refinement.png` — Cascade refinement, two levels only: 25 984 and 36 004 cells, same limiter (`bj`) and same wall spacing. (a) Machine-exact kink count ($1253\to1877$), $\tau=10^{-3}$ event pool ($1616\to2404$), retained $m$ ($17\to23$) and numerical rank of the rank-sum ($17\to23$; the open circles coincide with the filled diamonds). (b) Neumann parameter $\eta$ ($1.57\times10^{4}\to4.7\times10^{5}$, left axis) and general-form identity residual ($2.8\times10^{-2}\to2.7\times10^{-1}$, right axis). Markers only: with two levels no fit and no grid-convergence order is claimed. The skewed mesh shares the cell count of the main mesh and is therefore not a refinement level and is not plotted here.

**Figure 9.** `figures/fig9_rans_floor.png` — Residual floor of the 2D compressible RANS ($k$–$\omega$ SST) cascade run, $\lvert R\rvert/\lvert R_0\rvert$ on a logarithmic axis. Five groups: Barth–Jespersen on the $y^+\approx16$ mesh (5196 cells, $1.87\times10^{-3}$); Barth–Jespersen on the wall-function mesh $y^+\approx46$ (4160 cells, $1.39\times10^{-3}$ after pseudo-transient Newton; the LTS-only value on the same mesh is $1.60\times10^{-3}$); van Leer on the $y^+\approx16$ mesh ($5.45\times10^{-3}$); the $\varepsilon$-soft-min family, drawn as a band covering its four levels $\varepsilon=10^{-2}$–$10^{-5}$ ($1.31\times10^{-3}$–$1.80\times10^{-3}$), with a tick per level; and the frozen-$\varphi$ reference ($2.93\times10^{-6}$), hatched. The frozen bar is a **frozen problem, not the exact root**: it holds the limiter fixed at the detected state, so it bounds the amplification channel rather than demonstrating convergence of the exact limiter; it is also the only bar whose value comes from the report table rather than a JSON field, and it is quoted to three significant digits only. The dashed line is the $10^{-6}$ target. No group reaches it: the best exact-limiter floor is $1.39\times10^{-3}$, i.e. 3.1 decades short, and the four $\varepsilon$ levels move the floor by less than a factor of $1.4$, so smoothing the minimum is not the remedy. Bars are drawn from the axis floor $4\times10^{-7}$, which is a plotting convention and not a measured value.

## 5. Layout conventions

- Single-column figures (figures 2 and 4) are 4.9-5.2 in wide, the others 6.6-7.2 in; height 2.9-3.5 in, `bbox_inches="tight"`.
- Font sizes: 8 pt for in-figure annotations, 7.5 pt for ticks, 6-6.5 pt for legends; Type 42 fonts embedded in the PDF.
- Colours: structured meshes are colour-coded by N (blue/red/green), unstructured meshes use four fixed colours, E3 is colour-coded by mesh level, RANS is colour-coded by limiter with hatching for the frozen case; line styles distinguish limiters - figures 1/4 use solid for minmod, dashed for van Leer and dash-dot for E2; figure 5 uses solid for BJ and dashed for the gradient type; figures 2/6 use fills/hatching.
