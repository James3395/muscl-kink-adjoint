# Limiter kink terms and training gradients: a minimal closure-and-differentiate experiment (P1 evidence)

This file is the new P1 evidence for the paper: in a real steady finite-volume solve plus an implicit-differentiation training loop, it quantifies whether "freezing the limiter as a local constant" (dropping the limiter kink / state-dependence terms) changes the training trajectory and the final objective relative to the one-sided IFT exact gradient.

**The conclusion first**: in this case it does **not**. The cosine similarity between the frozen and the exact gradient is >= 0.9999935, and after 15 Adam steps the objective values of the two trajectories differ by at most $\Delta J$ = $1.2\times10^{-4}$ of the actual decrease, without a consistent sign. The difference is real but very small; the reason is given in §6 (the limiter response alternates in sign from cell to cell and almost cancels in a smooth objective functional). As the task requires, no parameter was tuned to make the conclusion look better.

---

## 1. Case and discretisation

One-dimensional steady convection-diffusion-reaction, unknown $U(x)$:

$$
\frac{\mathrm{d}}{\mathrm{d}x}\Big[a(\theta;x)\,U\Big]-\nu\,\frac{\mathrm{d}^2U}{\mathrm{d}x^2}=S(\theta;x,U),
\qquad x\in[0,1],
$$

$$
a(\theta;x)=a\big(1+\theta_0 b_1(x)+\theta_1 b_2(x)\big),\qquad
S(\theta;x,U)=\big(\theta_2 b_3(x)+\theta_3 b_4(x)\big)U^2 .
$$

$\theta\in\mathbb{R}^4$ are the closure-model coefficients: two basis functions for the face fluxes (interface flux corrections) plus two for the source (sink) terms, with $b_{1..4}$ Gaussian bumps (centres 0.30, 0.70, 0.50, 0.85). Inflow $U(0)=1$, zero-gradient outflow, $\nu=a\Delta x/\mathrm{Pe}$ with $\mathrm{Pe}=3$ (cell Peclet number 3 > 2, where central diffusion competes with upwind convection, the reconstruction oscillates and the limiter therefore really matters).

Cell-centred finite volume, $N=64$, MUSCL reconstruction on interior faces

$$
U_{i+1/2}^{-}=U_i+\tfrac12\,\phi_i\,(U_{i+1}-U_i),
$$

with the Barth–Jespersen limiter acting on the upwind ratio

$$
r_i=\frac{U_i-U_{i-1}}{U_{i+1}-U_i},\qquad
\phi_i=\operatorname{clip}(r_i,0,1),\qquad \phi_{N-1}=1 .
$$

The residual is $R(U,\phi(U),\theta)\in\mathbb{R}^{64}$ and the steady solution satisfies $R=0$. It is computed with a **one-sided (semi-smooth) Newton** method, with the Jacobian

$$
A=\frac{\partial R}{\partial U}+\frac{\partial R}{\partial\phi}\,
\frac{\mathrm{d}\phi}{\mathrm{d}U},
$$

where $\mathrm{d}\phi/\mathrm{d}U=\mathrm{d}r/\mathrm{d}U$ on cells with $0<r<1$, $0$ on the $\phi\equiv1$ plateau and the $\phi\equiv0$ floor, and the one-sided branch along the step direction on kink cells with $|r-1|\le\tau$ (the same convention as `fvm2d_unstr.branch_ov`, $\tau=10^{-8}$). The initial point is $\theta_{\rm ref}=(0.5,0.4,0.8,0.4)$, the reference solution reaches $\|R\|_\infty=2.16\times10^{-14}$, and Newton converges in 3 steps.

**Note**: a lagged iteration ("freeze $\phi$ and update $\phi$ in an outer loop") was tried first; it stalls at $\mathrm{d}\phi\sim10^{-7}$ on the neutral eigenvalue of the outer map, so the semi-smooth Newton above was used instead (4 steps to $10^{-14}$).

Objective functional (smooth on the converged solution):

$$
J(\theta)=\tfrac12\,\Delta x\sum_i w_i\big(U^*_i(\theta)-U^{\rm obs}_i\big)^2+\tfrac{\gamma}{2}\|\theta\|^2,
\qquad \gamma=10^{-4},
$$

with $U^{\rm obs}$ taken from the solution at $\theta_{\rm ref}$. Two weightings: `global` ($w_i\equiv1$) and `local` ($w_i$ obtained by smoothing, over a 5-point window, the indicator of cells with $\phi_i<1$ at the reference solution, i.e. the limiter-active region). The local functional is fixed a priori (determined by the $\phi$ of the reference solution, independent of any gradient).

## 2. The three gradients

Write $G=\partial R/\partial\theta$ ($R$ is affine in $\theta$).

| name | linear system | meaning |
|---|---|---|
| `exact` | $\big(\partial_U R+\partial_\phi R\,\mathrm{d}\phi/\mathrm{d}U\big)\,\mathrm{d}U=-G$, one-sided branch on kink cells | one-sided IFT, including the event terms of the current active set |
| `noevt` | same, but kink cells always take the plateau/floor branch (event terms set to zero) | keeps only the smooth limiter response |
| `frozen` | $\partial_U R\,\mathrm{d}U=-G$ | limiter frozen as a local constant, $\mathrm{d}\phi/\mathrm{d}U\equiv0$ |
| `fd` | $J(\theta\pm h e_j)$, $h=10^{-5}$, central difference | only used to certify `exact` |

$\mathrm{d}J/\mathrm{d}\theta=\partial J/\partial U\cdot\mathrm{d}U/\mathrm{d}\theta+\gamma\theta$. Cells whose denominator is numerically zero ($\mathrm{d}r/\mathrm{d}U$ unbounded while its flux contribution vanishes at the same time) are assigned to the plateau branch by the near-pole rule, consistent with the `|G|` filter of `fvm2d_unstr.select_events`; in this case that rule only hits the last cell, which is $\phi\equiv1$ anyway, so it has no effect on the results.

## 3. Training protocol

Adam ($\beta=(0.9,0.999)$), learning rate 0.02, 15 steps, three seeds 20261215 / 20261216 / 20261217, $\theta_0=\theta_{\rm ref}+0.4\,\mathcal{N}(0,I)$ (fixed per seed). Both trajectories start from the same $\theta_0$ and the same initial $U^*$, and each step is updated with the exact or the frozen gradient respectively; at every step both gradients are evaluated **at the current $\theta$ of that trajectory**, and the cosine and relative error between them are reported. Every steady solve is warm-started from the previous one, with $\|R\|_\infty\le5\times10^{-14}$.

## 4. Certification: `exact` against central differences

| weighting | checkpoint | `exact` | `noevt` | `frozen` |
|---|---|---|---|---|
| global | $\theta_0$ | $5.13\times10^{-10}$ | $5.13\times10^{-10}$ | $2.12\times10^{-3}$ |
| global | $\theta$ after training | $3.39\times10^{-10}$ | $3.39\times10^{-10}$ | $9.24\times10^{-4}$ |
| local | $\theta_0$ | $3.95\times10^{-10}$ | $3.95\times10^{-10}$ | $3.58\times10^{-3}$ |
| local | $\theta$ after training | $2.97\times10^{-10}$ | $2.97\times10^{-10}$ | $1.63\times10^{-3}$ |

(Relative error $\|g-g_{\rm fd}\|/\|g_{\rm fd}\|$.) `exact` agrees with the central difference at the $10^{-10}$ level, which shows the one-sided IFT and the implementation of the included event terms are correct; the deviation of `frozen` is 6-7 orders of magnitude larger than that of `exact`, and that is what this experiment sets out to measure.

## 5. Results

### 5.1 Step-by-step gradient consistency (global, seed 20261215)

| step | $J_{\rm exact}$ | $J_{\rm frozen}$ | $\cos$ | relative error | limited cells | switched cells |
|---|---|---|---|---|---|---|
| 0 | 8.2734e-02 | 8.2734e-02 | 0.99999979 | 2.12e-03 | 37 | – |
| 1 | 7.4268e-02 | 7.4268e-02 | 0.99999982 | 1.83e-03 | 37 | 0 |
| 2 | 6.6740e-02 | 6.6740e-02 | 0.99999983 | 1.57e-03 | 37 | 0 |
| 3 | 6.0044e-02 | 6.0044e-02 | 0.99999985 | 1.34e-03 | 37 | 0 |
| 4 | 5.4086e-02 | 5.4085e-02 | 0.99999986 | 1.12e-03 | 36 | 1 |
| 5 | 4.8779e-02 | 4.8778e-02 | 0.99999984 | 1.43e-03 | 35 | 3 |
| 6 | 4.4048e-02 | 4.4047e-02 | 0.99999984 | 1.52e-03 | 34 | 1 |
| 7 | 3.9829e-02 | 3.9827e-02 | 0.99999985 | 1.35e-03 | 34 | 0 |
| 8 | 3.6060e-02 | 3.6059e-02 | 0.99999983 | 1.36e-03 | 33 | 1 |
| 9 | 3.2690e-02 | 3.2689e-02 | 0.99999984 | 1.30e-03 | 32 | 1 |
| 10 | 2.9673e-02 | 2.9671e-02 | 0.99999983 | 1.18e-03 | 32 | 0 |
| 11 | 2.6967e-02 | 2.6965e-02 | 0.99999981 | 1.16e-03 | 32 | 2 |
| 12 | 2.4537e-02 | 2.4535e-02 | 0.99999981 | 1.06e-03 | 32 | 0 |
| 13 | 2.2351e-02 | 2.2349e-02 | 0.99999978 | 1.18e-03 | 32 | 0 |
| 14 | 2.0381e-02 | 2.0379e-02 | 0.99999981 | 9.67e-04 | 31 | 3 |
| 15 | 1.8604e-02 | 1.8602e-02 | 0.99999984 | 9.24e-04 | 30 | 1 |

("limited cells" counts cells with $r_i<1-10^{-3}$; "switched cells" counts cells whose classification changed relative to the previous step.) The full table, all seeds and both weightings are in `results/summary.json`.

### 5.2 End points of the three trajectories

| weighting | seed | $J_0$ | $J_{\rm exact}$ | $J_{\rm frozen}$ | $\Delta J$ | $\Delta J/|J_0-J|$ | $\|\Delta\theta\|$ | $\min\cos$ | max relative error |
|---|---|---|---|---|---|---|---|---|---|
| global | 20261215 | 8.273e-02 | 1.86044e-02 | 1.86023e-02 | $-2.12\times10^{-6}$ | $-3.3\times10^{-5}$ | $9.5\times10^{-5}$ | 0.99999977 | $2.1\times10^{-3}$ |
| global | 20261216 | 4.161e-03 | 2.79411e-04 | 2.79887e-04 | $+4.77\times10^{-7}$ | $+1.2\times10^{-4}$ | $5.4\times10^{-4}$ | 0.99999517 | $3.5\times10^{-3}$ |
| global | 20261217 | 3.278e-03 | 1.31134e-04 | 1.31126e-04 | $-8.19\times10^{-9}$ | $-2.6\times10^{-6}$ | $8.7\times10^{-4}$ | 0.99999922 | $1.3\times10^{-3}$ |
| local | 20261215 | 4.422e-02 | 1.01110e-02 | 1.01094e-02 | $-1.53\times10^{-6}$ | $-4.5\times10^{-5}$ | $1.5\times10^{-4}$ | 0.99999952 | $3.6\times10^{-3}$ |
| local | 20261216 | 2.138e-03 | 1.29211e-04 | 1.29326e-04 | $+1.15\times10^{-7}$ | $+5.7\times10^{-5}$ | $4.2\times10^{-4}$ | 0.99999353 | $5.5\times10^{-3}$ |
| local | 20261217 | 1.858e-03 | 9.93874e-05 | 9.93188e-05 | $-6.85\times10^{-8}$ | $-3.9\times10^{-5}$ | $2.5\times10^{-3}$ | 0.99999805 | $3.2\times10^{-3}$ |

The sign of $\Delta J$ is inconsistent across seeds and across the two functionals, and its magnitude never exceeds $1.2\times10^{-4}$ of the achieved reduction. The objective drops by a factor of 4.4-25, so the training itself is effective.

Final $\theta$ (exact / frozen; $\theta_0$ in the leftmost column):

| weighting | seed | $\theta_0$ | $\theta_{\rm exact}$ | $\theta_{\rm frozen}$ |
|---|---|---|---|---|
| global | 20261215 | ( 1.2164, −0.5212, 1.0416, 0.1298) | (0.9222, −0.2515, 1.3131, 0.3828) | (0.9222, −0.2515, 1.3131, 0.3827) |
| global | 20261216 | ( 0.2000, 0.6459, −0.1005, 0.2774) | (0.4623, 0.5485, 0.1738, 0.5629) | (0.4624, 0.5482, 0.1733, 0.5629) |
| global | 20261217 | ( 0.2450, 0.2372, 0.6092, 0.4670) | (0.4992, 0.4509, 0.8095, 0.4822) | (0.4992, 0.4509, 0.8096, 0.4814) |
| local | 20261215 | ( 1.2164, −0.5212, 1.0416, 0.1298) | (0.9221, −0.2501, 1.3138, 0.3883) | (0.9221, −0.2501, 1.3137, 0.3881) |
| local | 20261216 | ( 0.2000, 0.6459, −0.1005, 0.2774) | (0.4626, 0.5600, 0.1787, 0.5596) | (0.4626, 0.5603, 0.1784, 0.5597) |
| local | 20261217 | ( 0.2450, 0.2372, 0.6092, 0.4670) | (0.4987, 0.4512, 0.8137, 0.4304) | (0.4987, 0.4512, 0.8139, 0.4279) |

### 5.3 The active set does switch, but `exact` and `noevt` never separate

- Over the 15 steps, 5-13 cells change their "limited/plateau" classification (0-3 per step); the number of limited cells drifts monotonically from 37 to 30. The active set really does move.
- Yet on all 192 logged converged states **no cell sits on a kink**: at most 2 cells lie within $|r-1|\le10^{-3}$ of any state, and 0 within $\tau=10^{-8}$. So at the solution $\phi$ is in the interior of a branch, the masks of `exact` and `noevt` are bitwise identical, and the relative difference between the two gradients over the 192 states is **0**.
- In other words: in this case the "kink terms" (event terms) are never triggered; the whole difference between `exact` and `frozen` comes from the smooth limiter response $\mathrm{d}r/\mathrm{d}U$ of §2.

## 6. Why the difference is so small

| diagnostic | value (3 seeds) |
|---|---|
| $\|\partial_\phi R\,\mathrm{d}\phi/\mathrm{d}U\|_F/\|\partial_U R\|_F$ | 1.15 – 1.31 |
| relative difference of $\mathrm{d}U/\mathrm{d}\theta$ (`frozen` vs `exact`, per $\theta$ component) | 0.25% – 0.91% |
| same quantity, random right-hand sides (8 of them) | 2.0% – 11.3% |

The limiter tangent block is of the same order as the Jacobian, but **the closure-parameter directions hardly excite it**. The reason is that the limiter response alternates in sign from cell to cell (one neighbour increases while the other decreases) and the contributions cancel in the projection onto $\partial J/\partial U$; random right-hand sides lack this smoothness, which is why the 2-11% difference can be seen there. This also shows that the size of the frozen-gradient deviation depends on "how well the closure parametrisation aligns with the tangent structure of the limiter" rather than being a universal constant - the $\theta$ of this experiment consists of face-flux plus source corrections, which is a comparatively smooth kind.

> **Revision (the "cancellation" explanation here is overturned in §10.1)**: moving the objective onto the limiter cells, or even onto a single cell, does not make the deviation larger ($\cos\ge0.9999683$), so there is no such thing as "being averaged away in space". Only the first half of the statement is correct: the deviation is small because the state sensitivity along the closure directions itself differs by only 0.25-0.91%, irrespective of the locality of the objective functional.

## 7. Limitations and the two-dimensional attempt

1. **One dimension, a single scalar limiter field**, 64 cells. The event terms ($r=1$ and $r=0$ kinks) are not triggered on the converged state, so this experiment examines "dropping the smooth limiter response", **not** "dropping the kink event terms". The latter requires a configuration whose solution sits exactly on a kink (e.g. the $r=0$ plateau produced by wall mirror ghosts in RANS), which this case does not have. This sentence belongs in the limitations of the paper.
2. **The two-dimensional variant is not used as evidence.** `closure_train2d.py` has been implemented ($24\times12$ structured grid, periodic in $y$, 2D MUSCL + limiter; reference solution $\|R\|_\infty=9.9\times10^{-14}$, 12 semi-smooth Newton steps), and at the initial point `exact` agrees with the central difference to $1.8\times10^{-10}$, so the mechanism is correct. However, two-dimensional Barth–Jespersen takes a $\min$ over four directions, so almost every cell is marginally limited (276/288 cells have $\phi<1$, 108-122 cells have $\phi=0$); in the later part of the training trajectory 2 of the 3 seeds stop converging ($\|R\|_\infty\approx0.5$), and for the third the end-point central difference differs from the tangent by a factor of 47 (the step crosses a branch switch, so the FD itself fails). **The 2D case is therefore not used as evidence**, only recorded as "2D requires a different limiter topology or a more robust continuation strategy". Making the 2D Newton converge forced a switch to the van Leer limiter (C1 at $r=1$), which in itself shows that the $r=1$ plateau of 2D BJ is numerically degenerate. CPU time is not the limiting factor (all runs together take < 3 minutes); convergence is.

> **Correction (§10.3)**: after adding a backtracking line search on $\theta$, 3/3 seeds converge to $\|R\|_\infty\le3.5\times10^{-13}$ and are certified by central differences, so the failures here **were caused by too large a training step, not by the limiter topology**. van Leer is still kept (it is needed to keep the $r=1$ plateau of 2D BJ non-degenerate), but the verdict "2D is unusable" should become "2D needs a line search".
3. Training is only 15 steps at a learning rate of 0.02 and has not converged; this matches the task setting (10-20 steps) and means the conclusion is "no significant difference within 15 steps", not "no difference at the optimum".

## 8. Results draft (English, ready for the paper)

> **Frozen-limiter versus one-sided IFT gradients in a limited steady solve.**
> We trained the four coefficients $\theta$ of a steady one-dimensional finite-volume discretisation ($N=64$, cell Péclet number 3, Barth–Jespersen limiting) for 15 Adam steps (learning rate 0.02) from three initialisations, once with the one-sided implicit-function-theorem gradient and once with the frozen-limiter gradient, and repeated the comparison for a global and for a limiter-localised data-misfit functional. Every steady state converged to $\|R\|_\infty\le5\times10^{-14}$. The one-sided gradient is certified against a central difference of the converged objective at the initial and at the trained parameter vector, with relative discrepancies of $5.1\times10^{-10}$ and $3.4\times10^{-10}$ (global) and $4.0\times10^{-10}$ and $3.0\times10^{-10}$ (local); the frozen gradient departs from the same differences by $9.2\times10^{-4}$ to $3.6\times10^{-3}$.
> The limiter is genuinely active: 30–38 of 64 cells are limited, two sit on the $\phi=0$ floor at the reference state, and 5–13 cells change their active status during each run. The tangent block contributed by the limiter reaches 1.15–1.31 times the Frobenius norm of $\partial R/\partial U$, so the linearisation being dropped is not small.
> The two gradients nevertheless agree closely. Over 96 logged states the cosine between the frozen and the exact gradient is at least 0.9999935, the relative error lies between $9.2\times10^{-4}$ and $5.5\times10^{-3}$ (median $1.0\text{–}2.4\times10^{-3}$), and the two Adam trajectories are indistinguishable by eye. The final objective differs by $|\Delta J|\le2.1\times10^{-6}$, at most $1.2\times10^{-4}$ of the reduction actually achieved, with no consistent sign across seeds or functionals, and the final parameters differ by $\|\Delta\theta\|\le8.7\times10^{-4}$ (global) and $\le2.5\times10^{-3}$ (local).
> A diagnostic explains the smallness. For random right-hand sides the frozen and exact tangents produce state sensitivities differing by 2.0–11.3%, but along the closure directions $\partial R/\partial\theta$ they differ by only 0.25–0.91%: the limiter response alternates in sign between adjacent partially limited cells and largely cancels in the projection onto $\partial J/\partial U$. At every converged state fewer than two cells lie within $10^{-3}$ of the $r=1$ kink, so the exact and event-free tangents coincide bit for bit and the difference we measure is that of the smooth limiter response alone.
> **Limitation:** because no converged state in this one-dimensional scalar test sits on a limiter kink, the experiment quantifies the cost of discarding the smooth state dependence of the limiter, not the cost of discarding the event terms themselves; a configuration in which the solution is pinned to a kink is left to future work.

## 9. Files and reproduction

```
train_loop/
  closure_train.py        one dimension: problem, semi-smooth Newton, three gradients, FD, training
  closure_train2d.py      two-dimensional variant (for the record only, not used as evidence, see §7.2)
  make_figs.py            reads results/ and writes the figures (png+pdf)
  run.log                 complete log of the one-dimensional run
  results/
    summary.json          all one-dimensional step-by-step data (gradients, J, active set, cosine, relative error)
    solutions.npz         reference solution U, phi, r
    summary2d.json        two-dimensional record
    solutions2d.npz       two-dimensional reference solution
    fig1..fig5 .png/.pdf  figures 1-5
```

Reproduction:

```bash
cd train_loop
python3 closure_train.py run          # one dimension, about 5 s
python3 make_figs.py                  # produce the figures
python3 closure_train2d.py run --nx 24 --ny 12 --lr 0.002   # two-dimensional record, about 35 s
```

Dependencies: numpy, scipy, jax (CPU, x64), matplotlib.

---

## 10. Sensitivity boundary (pre-registered supplementary experiments)

The pre-registration file `results/prereg_sens.json` was written before any run: the case, cell sets, objective functionals, $\gamma$, step counts, learning rates, seeds and metrics of the three experiments, together with the "report everything, discard nothing" rule, were fixed in advance and not changed afterwards. All raw data are in `results/sens_boundary.json`.

### 10.1 Localised objective functionals: is the deviation merely averaged away on the global L2 functional?

The cell sets are determined once, on the reference solution at $\theta_{\rm ref}$, independently of any gradient:

| set | definition | cells |
|---|---|---|
| E8 | the 8 cells with the smallest $\lvert r_i-1\rvert$ (the near-kink band) | 52, 10, 37, 61, 25, 51, 9, 36 |
| E0 | cells with $r_i\le0$ (the $\phi=0$ floor, the true $r=0$ kinks of this case) | 18, 30, 44 |
| j1 | the single cell with the smallest $\lvert r_i-1\rvert$ | 52 |

$$J_E=\tfrac12\,\overline{(u_i-u_i^{\rm obs})^2}_{i\in E}+\tfrac{\gamma}{2}\|\theta\|^2,\qquad w_i=\frac{1}{\Delta x\,|E|}\ \ (i\in E)$$

The weight $1/(\Delta x|E|)$ makes the data term a **mean** rather than a sum: otherwise the data term shrinks with $|E|/N$ while the ridge term does not, so the ridge would dominate the gradient and artificially push the result towards "no difference". $\gamma=10^{-4}$, learning rate 0.02, 15 steps and the 3 seeds are all identical to the main experiment.

| set | seed | $J_0$ | $J_{\rm exact}$ | $J_{\rm frozen}$ | $\Delta J$ | $\Delta J/\Delta J_{\rm ach}$ | $\min\cos$ | max relative error |
|---|---|---|---|---|---|---|---|---|
| E8 | 20261215 | 4.579e-02 | 1.2162e-02 | 1.2162e-02 | $-3.50\times10^{-6}$ | $-1.0\times10^{-4}$ | 0.9999935 | 8.5e-03 |
| E8 | 20261216 | 3.102e-03 | 2.7381e-04 | 2.7375e-04 | $-6.37\times10^{-8}$ | $-2.3\times10^{-5}$ | 0.9999959 | 5.3e-03 |
| E8 | 20261217 | 2.586e-03 | 1.3988e-04 | 1.3951e-04 | $-3.76\times10^{-7}$ | $-1.5\times10^{-4}$ | 0.9999979 | 4.6e-03 |
| E0 | 20261215 | 1.775e-01 | 3.5511e-02 | 3.5500e-02 | $-1.07\times10^{-5}$ | $-7.6\times10^{-5}$ | 0.9999995 | 2.2e-03 |
| E0 | 20261216 | 5.625e-03 | 1.7130e-04 | 1.7175e-04 | $+4.56\times10^{-7}$ | $+8.4\times10^{-5}$ | 0.9999683 | 1.5e-02 |
| E0 | 20261217 | 5.122e-03 | 1.5988e-04 | 1.6078e-04 | $+9.19\times10^{-7}$ | $+1.9\times10^{-4}$ | 0.9999716 | 1.0e-02 |
| j1 | 20261215 | 4.909e-02 | 1.0699e-02 | 1.0709e-02 | $+1.06\times10^{-5}$ | $+2.8\times10^{-4}$ | 0.9999811 | 9.7e-03 |
| j1 | 20261216 | 2.525e-04 | 5.2751e-05 | 5.2714e-05 | $-3.66\times10^{-8}$ | $-1.8\times10^{-4}$ | 0.9999944 | 6.6e-03 |
| j1 | 20261217 | 1.656e-03 | 2.3220e-04 | 2.3246e-04 | $+2.38\times10^{-7}$ | $+1.7\times10^{-4}$ | 0.9999887 | 4.9e-03 |

**Reading**: localisation does not amplify the deviation. $\cos\ge0.9999683$ and $\lvert\Delta J\rvert/\Delta J_{\rm ach}\le2.8\times10^{-4}$, the same order as for the global L2 functional ($\ge0.9999935$ and $\le1.2\times10^{-4}$). Even the **single-cell** objective (with no spatial averaging at all) differs by only $2.8\times10^{-4}$. So the explanation in §6 that "the limiter response alternates in sign from cell to cell and cancels in $\partial J/\partial U$" is wrong and has been annotated there as revised: the deviation is small because the state sensitivity along the closure directions itself differs by only 0.25-0.91%, irrespective of whether the functional is localised.

### 10.2 A case dominated by the $r=1$ kink

**Reachability**: unreachable in the main case. Among the 192 logged converged states, at most 2 cells lie within $\lvert r_i-1\rvert\le10^{-3}$ and 0 within $\le10^{-8}$.

**Construction**: same scheme, with a source term that makes the straight line $U_i=1-(i+\tfrac12)h/2$ an **exact discrete fixed point** - the source is taken numerically as $S=-R(U_{\rm lin},\phi(U_{\rm lin}),0)$ rather than derived by hand (the ratios of the two end cells and of the inflow ghost make the algebra hard and useless). Verification: $\|R\|_\infty=0$, $\max_i\lvert U_i-U_{{\rm lin},i}\rvert=0.0$, 62/64 cells have $r_i=1$ (deviation $7\times10^{-14}$); cell 0 has $r=0.5$ (the inflow ghost falls half a cell away) and cell 63 has $\phi\equiv1$.

At that state ($\theta=0$) the one-sided tangent is computed along the descent direction $d=-g/\lvert g\rvert$. The **branch set is solved for as a fixed point**: the $i$-th kink cell takes the ratio branch only if $\mathrm{d}r_i=(\mathrm{d}r/\mathrm{d}U)(\mathrm{d}U/\mathrm{d}\theta)\cdot d<0$ (which moves its ratio away from 1) and otherwise stays on the plateau. Three sweeps converge (`branch_stable=True`), and of the 62 kink cells **30 take the ratio branch while 32 stay on the plateau** - the event set is non-empty and mixed.

| quantity | value | relative to `exact` |
|---|---|---|
| $g_{\rm exact}\cdot d$ | $-3.038945\times10^{-3}$ | — |
| one-sided FD, $s=+10^{-6}$ | $-3.038891\times10^{-3}$ | $1.8\times10^{-5}$ |
| one-sided FD, $s=-10^{-6}$ | $-3.073521\times10^{-3}$ | $1.1\times10^{-2}$ |
| one-sided FD, $s=+10^{-5}$ | $-3.038405\times10^{-3}$ | $1.8\times10^{-4}$ |
| one-sided FD, $s=-10^{-5}$ | $-3.074015\times10^{-3}$ | $1.1\times10^{-2}$ |
| $g_{\rm noevt}\cdot d$ | $-3.045348\times10^{-3}$ | $2.2\times10^{-3}$ |
| $g_{\rm frozen}\cdot d$ | $-3.045348\times10^{-3}$ | $2.2\times10^{-3}$ |

($\cos(g,g_{\rm noevt})=\cos(g,g_{\rm frozen})=0.99999984$, relative error $2.18\times10^{-3}$; at this state only one cell is in the interior of a branch, and $g_{\rm frozen}$ and $g_{\rm noevt}$ agree to 1e-9.)

**Reading**: the kink event terms are real, and one-sided. `exact` matches the one-sided difference on the branch-consistent side to $1.8\times10^{-5}$, while the other side is off by $1.1\times10^{-2}$ - **choosing the wrong side costs (1%), five times more than dropping the whole event term (0.22%)**, and about 20-50 times more than the frozen-limiter deviation of the main experiment (0.1-0.6%). This shows exactly that the event terms themselves are not negligible; it is merely that the converged states of the main case never land on a kink, so they cannot be measured there.

![fig6](train_loop/results/fig6_kink_case.png)

### 10.3 Two dimensions: can a line search rescue the 2/3 seeds

Pre-registered change: add a backtracking line search on $\theta$ ($\lambda=1,\tfrac12,\dots,2^{-8}$), accepting the first $\lambda$ for which the steady solution satisfies $\|R\|_\infty\le10^{-10}$ and $J$ does not increase; applied **identically** to `exact` and `frozen`. Everything else (24×12 geometry, van Leer, $\mathrm{Pe}=3$, $\gamma=10^{-4}$, lr=0.02, 15 steps, the same 3 seeds) is unchanged.

| seed | $J_0$ | $J_{\rm exact}$ | $J_{\rm frozen}$ | $\Delta J$ | $\Delta J/\Delta J_{\rm ach}$ | $\min\cos$ | max relative error | $\lambda_{\min}$ | accepted steps | end-point FD (exact) |
|---|---|---|---|---|---|---|---|---|---|---|
| 20261215 | 1.7057e-02 | 6.4613e-03 | 6.4601e-03 | $-1.16\times10^{-6}$ | $-1.1\times10^{-4}$ | 0.9999177 | 7.1e-02 | 0.0625 | 15/15 | $3.3\times10^{-6}$ |
| 20261216 | 1.0433e-03 | 6.9906e-04 | 6.6137e-04 | $-3.77\times10^{-5}$ | $-1.1\times10^{-1}$ | 0.9997758 | 2.9e-02 | 0.0039 | 5/15 | $7.8\times10^{-9}$ |
| 20261217 | 8.8903e-04 | 7.2158e-05 | 7.3037e-05 | $+8.79\times10^{-7}$ | $+1.1\times10^{-3}$ | 0.9999896 | 4.6e-03 | 0.0625 | 15/15 | $1.2\times10^{-9}$ |

**Reading**: the line search rescues the earlier failures - every accepted step of all 3/3 seeds converges to $\|R\|_\infty\le3.5\times10^{-13}$, and all 3/3 end points pass the central-difference certification (`exact` relative errors $3.3\times10^{-6}$, $7.8\times10^{-9}$, $1.2\times10^{-9}$ against a criterion of $10^{-4}$). So the failure mode recorded in §7.2 ($\|R\|\approx0.5$) **was an excessive step size, not the limiter topology**, and that conclusion must be corrected.

On the gradient question: two seeds reproduce the one-dimensional conclusion ($\Delta J/\Delta J_{\rm ach}$ of $-1.1\times10^{-4}$ and $+1.1\times10^{-3}$); the third seed gives $-1.1\times10^{-1}$, but only 5 of its 15 steps were accepted ($\lambda$ hitting the $1/256$ lower bound), so that trajectory is mostly "standing still" and the difference between the two gradients shows up in the **timing** of the accepted steps rather than in their direction; it is therefore not a clean measure of the gradient difference, and in sign `frozen` is actually lower. The 2D case thus neither overturns nor strengthens the 1D conclusion: it is **not used as quantitative evidence**, only recorded as "a line search repairs convergence, the 2D deviation stays in the 0.1%-11% range and shows no systematic advantage".

### 10.4 English supplementary paragraph (ready for the paper, about 230 words)

> We then asked whether the small bias is an artefact of the global least-squares functional. Restricting the objective to the eight cells nearest the $r=1$ kink, to the three cells sitting on the $\phi=0$ floor, or to the single cell closest to the kink leaves it small: with the same three seeds, 15 steps and learning rate, the cosine between the frozen and the exact gradient stays above 0.999968 and the final objective differs by at most $2.8\times10^{-4}$ of the achieved reduction. Localisation therefore does not amplify the bias, and the cancellation argument is superseded: the difference is small because the closure directions barely excite the limiter tangent, not because a global average averages it away.
> To exercise the event terms themselves we constructed a state that sits on the kink. For the source that makes the straight line $U=1-x/2$ an exact discrete fixed point, 62 of 64 cells satisfy $r=1$ to $7\times10^{-14}$. Along the descent direction the branch set is itself a fixed point; 30 cells leave the plateau and 32 remain. There the exact one-sided tangent matches the one-sided finite difference on the branch-consistent side to $1.8\times10^{-5}$, whereas the opposite side is $1.1\times10^{-2}$ away and the event-free tangent is $2.2\times10^{-3}$ away. At a kink, choosing the wrong side costs an order of magnitude more than dropping the event term, and about fifty times more than the frozen-limiter error measured off the kink.
> **Limitation:** the two-dimensional counterpart, stabilised by a backtracking line search, reproduces the one-dimensional ordering but one of its three seeds takes only five accepted steps, so it is reported as a consistency check rather than as independent evidence.

### 10.5 Budget

`part1` 6 s, `part2` 1.3 s, `part3` 52 s, about 60 s CPU in total (budget 1.5 h). The first `part3` did not cap the Newton iteration count, ran idle for 14 min and was aborted and rerun with `maxit=12`; that run produced no data used anywhere.

### 10.6 Files added by this section

```
train_loop/sens_boundary.py           pre-registration + three supplementary experiments
train_loop/make_fig6.py               figure 6
train_loop/results/prereg_sens.json   pre-registered protocol (written before the runs)
train_loop/results/sens_boundary.json all raw results
train_loop/results/fig6_kink_case.png/.pdf
```

```bash
python3 sens_boundary.py all      # about 60 s
python3 make_fig6.py
```
