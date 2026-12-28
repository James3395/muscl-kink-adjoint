# MUSCL Kink Adjoint

Numerical laboratory for studying nonsmooth implicit differentiation through
MUSCL-limited finite-volume solvers. It contains standalone solvers
(one-dimensional finite volumes, structured and unstructured two-dimensional
Euler solvers, an LS-59 turbine cascade, and RANS follow-on prototypes),
analysis drivers for limiter-event censuses and one-sided Jacobian
identities, training-loop and shock-pinning experiments, and the archived
JSON/CSV/NPZ outputs consumed by the analysis and figure scripts.

The archive contains source code, scripts and numerical outputs only. It
does not contain correspondence, account credentials, or personal data.

## Repository layout

```
README.md            this file
SHA256SUMS.txt       SHA-256 of every tracked file
code/                solvers, analysis drivers, figure builder
  1d/               one-dimensional FVM, event census, algebra audits
  2d/               two-dimensional FVM (structured, triangular, cascade)
  rans/             RANS / k-omega SST follow-on studies
  train_loop/       training-loop, pinning and sensitivity experiments
  figures/          figure builder for the analysis bundle
  tools/            small shared helpers
data/                archived outputs (JSON, CSV, NPZ) and geometry
  1d/               event table and algebra audits
  2d_pilot/         structured-channel pilot states and censuses
  e1/               structured-channel (E1) states and analyses
  e2/               triangular-annulus (E2) states and analyses
  e3/               LS-59 cascade (E3) states and analyses
  geometry/         LS-59 corrected coordinates and case notes
  train_loop/       training, pinning and sensitivity results
  rans/             RANS pilot states (flat plate, cascade, y+ studies)
```

## Case labels

`E1`, `E2`, `E3` name the three main verification configurations: the
structured Euler channel, the unstructured triangular annulus, and the
LS-59 transonic cascade. `e1/e2/e3` under `code/rans/` are follow-on RANS
variants of the same configurations.

## Environment

* Python 3.10 or newer (the archived runs used 3.13).
* `numpy`, `scipy`, `matplotlib`, `jax` (the CPU build is sufficient).
* No commercial solver, no GPU, and no network access is required at run time.

```bash
python3 -m pip install numpy scipy matplotlib jax
```

No package pins are recorded: the scripts only use stable public APIs of these
four packages. All runs are serial unless a script states otherwise.

## File conventions

* Steady states are `.npz` archives. Typical keys are `U` (cell-centred
  conservative state, shape `(n, 4)`), `xc` (cell centres), `dw` (cell volumes
  or widths) and, for the cascade, the mesh coordinates used by the analyser.
* `data/1d/events.csv` has one row per switching event with columns
  `N, stretch, limiter, kappa, theta, cell, delta, d, a, rho, g_minus, g_plus,
  lhs, rhs, err_rel, rank1_rel, one_plus, cond_plus, dJ, dJ_pred`.
* Result files are plain JSON with the run parameters and measured quantities.
  Summary values are read from these fields, not from a separate
  post-processing database.
* Most drivers write into a `results/` directory next to the script. The
  archived copies of the runs are the files under `data/`; to inspect an
  archived run, read `data/` rather than re-running the solver.

## Experiment index

| Configuration | Script(s) | Archived data |
|---|---|---|
| One-dimensional event census (730 events; 387 in the reduction: 157 computed steady states and 230 constructed device events; 343 outside) | `code/1d/run_all.py`, `code/1d/d1p_fv.py`, `code/1d/limiters.py` | `data/1d/events.csv`, `dist.json`, `ladder.json`, `classify.json`, `pole*.json`, `multi.json` |
| Algebra audits (identity independence, isolation ratio, determinism, one-dimensional eta) | `code/1d/audit.py`, `audit_iso_R.py`, `audit_determinism.py`, `eta_check.py` | `data/1d/audit*.json`, `audit_ladder.json`, `eta_check.json`, `eta_matrices.npz` |
| Constructed-kink isolation census (4x3 mesh, 120 random fields, `tau_iso = 1e-3`) | `code/1d/verify_2d_kinks.py` | `verify_2d_kinks.json` (written to the working directory) |
| Lattice census on five `64^2`-family meshes; mesh-type sensitivity | `code/2d/e1.py` (resampling stage), `code/2d/fvm2d.py` | `data/2d_pilot/2d_analysis_*.json`, `2d_events_*.csv`, `2d_state_*.npz` |
| Structured channel; rank identity and tolerance censuses | `code/2d/e1.py`, `code/2d/fvm2d.py` | `data/e1/*.json`, `data/e1/*.npz` |
| Triangular annulus; negative weights, support and truncation checks | `code/2d/e2.py`, `code/2d/fvm2d_unstr.py` | `data/e2/*.json`, `data/e2/*.npz` |
| LS-59 cascade at three mesh levels | `code/2d/e3.py`, `code/2d/fvm3_cascade.py` | `data/e3/*.json`, `data/e3/*.npz`, `data/geometry/ls59_coords.csv` |
| Cross-checks: coupling statistics, rank and refinement | `code/2d/e1_lines.py`, `code/2d/e2_id.py`, `code/2d/e2_fix.py`, and the report builders `code/2d/*_md.py` | analyser JSONs in `data/e1`, `data/e2`, `data/e3` |
| One-dimensional training loop (`N = 64`, `Pe_h = 3`, Barth-Jespersen, 15 Adam steps, three seeds) | `code/train_loop/closure_train.py` | `data/train_loop/summary.json`, `deff_e1.json` |
| Two-dimensional `64^2` training and gradient-agreement runs | the self-contained drivers in `code/train_loop/` | `data/train_loop/*.json`, including basis and receipt records |
| Shock pinning across viscosity | `code/train_loop/fd_pinned_only.py`, `kink_pinned.py`, `wrong_side.py` | `data/train_loop/fd_pinned.json`, `prereg_kink.json` |
| Sensitivity studies (`eta`, `deff`, `nu`, group runs) | `code/train_loop/eta_sensitivity.py`, `deff_scan.py`, `nu_scan.py`, and the `*_group2/group3` drivers | `data/train_loop/eta_*.json`, `deff*.json`, `nu_scan.json` |
| RANS and k-omega SST follow-on studies (flat plate, LS-59 RANS, y+ pilot) | `code/rans/*.py` | `data/rans/pilot`, `data/rans/smooth`, `data/rans/vanleer`, `data/rans/yplus` |

The table is a map, not a claim that a single script regenerates a whole
study: the census, identity and sensitivity stages are separate drivers, and
the report builders (`*_md.py`) only restate their JSON in Markdown.

## Random seeds

* One-dimensional training loop: `20261215`, `20261216`, `20261217`. The
  finite-difference certification reuses `20261215`.
* Two-dimensional `64^2` training: the three initialisations are unit random
  directions scaled to 12%, 18% and 24%. Their seeds are generated as
  `20261215 + round(100 * fraction)`, i.e. `20261227`, `20261233` and
  `20261239`.
* Pinning study: seed `20261215`.
* The solver-driven censuses (E1, E2, E3, one-dimensional census) are
  deterministic; the only randomness is the initialisation of the iterative
  solves and the mesh jitter, whose seeds are explicit arguments of the
  drivers (`code/2d/e2.py --seed`, etc.).
* The 4x3 constructed census uses 120 random fields; the generator is seeded
  inside `code/1d/verify_2d_kinks.py`.

## Reproduction commands

Run from the repository root. Each driver writes next to itself: `code/1d`
drivers write into `code/data/`, the training scripts into
`code/train_loop/results/`, and E1 into the directory given by `--out`.
Compare the fresh output with the archived copies under `data/`.

```bash
# one-dimensional event census (writes events.csv and the audit JSONs)
cd code/1d && python3 run_all.py

# constructed-kink isolation census
cd code/1d && python3 verify_2d_kinks.py

# structured channel: solve, snapshot, census and rank identity
cd code/2d && python3 e1.py --nx 64 --lim minmod --stage all --out ../../data/e1

# triangular annulus (orthogonal mesh, Barth-Jespersen)
cd code/2d && python3 e2.py --mesh orth --lim bj --stage all

# LS-59 cascade, main mesh
cd code/2d && python3 e3.py --mesh good --stage all

# one-dimensional training loop
cd code/train_loop && python3 closure_train.py run --N 64 --pe 3.0 --steps 15

# pinning sweep across viscosity
cd code/train_loop && python3 fd_pinned_only.py

# overview figures (requires the full analysis bundle; see below)
cd code/figures && python3 make_figures.py --data <analysis-bundle> --rans <rans-bundle>
```

The two-dimensional training and sensitivity drivers are run directly from
`code/train_loop/`; each module is self-contained and documents its own
arguments. `code/figures/make_figures.py` rebuilds the overview figures from an
analysis bundle; its default `--data` and `--rans` arguments point at an
internal bundle and must be supplied explicitly.

## Data inventory

| Path | Content |
|---|---|
| `data/1d/events.csv` | 730 switching events with per-event algebra (residuals, rank-one deviation, one-sided quantities) |
| `data/1d/*.json` | census distributions, tolerance ladder, pole scans, classification, audits, eta matrices summary |
| `data/2d_pilot/` | structured-channel pilot states, censuses and event lists on the 64^2 and 128^2 meshes |
| `data/e1/` | E1 states (`*.npz`), solve records and analyses (`*_solve.json`, `*_analysis.json`) |
| `data/e2/` | E2 annulus states and analyses (orthogonal, skewed, gradient-limited variants) |
| `data/e3/` | E3 cascade states and analyses (main, skewed, refined meshes) |
| `data/geometry/ls59_coords.csv` | corrected Kiock et al. (1985) LS-59 coordinates, 71 points, `x/c, s, p` |
| `data/train_loop/` | training-loop JSONs, pinning and sensitivity results, protocol records |
| `data/rans/` | RANS pilot, smooth/van Leer continuation and y+ study states |

## Integrity

`SHA256SUMS.txt` lists every tracked file except itself:

```bash
sha256sum -c SHA256SUMS.txt
```

All entries must report `OK`. The checksum file is regenerated whenever code or
data change; a mismatch means the working tree diverged from the archived
state.

## Scope and caveats

* The data are the inputs and outputs of the numerical experiments only. No
  experimental measurements, no third-party datasets and no personal data are
  included.
* Several archived states are limit-cycle or homotopy snapshots rather than
  converged steady solutions; the corresponding JSON records carry the
  residual levels. Do not read them as converged flow fields.
* The one-dimensional event table mixes computed steady states and constructed
  device events; the `limiter` column distinguishes them (`minmod`, `vanleer`
  versus `thr_r0.*`).
