"""
Rebuild the two m=2 double-kink events, export U, V, A- and M', and check eta (spectral norm) against max|d|.

U denotes the matrix U=[delta_1 Phi_1, delta_2 Phi_2] of the theory; V=[w_1, w_2]; M' = I + V^T A^-1 U.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d1p_fv import Problem, Limiter, solve_steady

OUT = os.path.normpath(os.path.join(HERE, "..", "data"))
EVENTS = json.load(open(os.path.join(OUT, "multi.json")))


def run(rec):
    N, st = rec["N"], rec["stretch"]
    th1, th2 = rec["theta"]
    c1, c2 = rec["cells"]
    prb = Problem(N, stretch=st)
    prb.stretch_tag = st
    lim = Limiter("thr", r0=0.6, delta=1.0)
    xc = 0.5 * (prb.x[c1] + prb.x[c2])
    bump = 0.35 * np.exp(-((prb.x - xc) ** 2) / (2 * 0.12 ** 2))
    U, ok, it, nres = solve_steady(prb, lim, th1, s_extra=th2 * bump)
    assert ok, (N, st, nres)
    r = prb.r_ratio(U)
    A = prb.assemble(U, th1, lim, tol=1e-7)   # s_extra does not enter assemble; only A-, Phi, w, b are used, which do not depend on s_extra
    # re-check: this state really is a double kink
    assert abs(r[c1] - 0.6) < 1e-9 and abs(r[c2] - 0.6) < 1e-9, (r[c1], r[c2])

    cells = [c1, c2]
    deltas = np.array([1.0, 1.0])                     # kink of thr(r0=0.6, delta=1)
    V = np.column_stack([prb.grad_r(U, c) for c in cells])          # N x m
    P = prb.dR_dphi(U)
    Phi = np.column_stack([P[:, c] for c in cells])                  # N x m
    Umat = Phi * deltas[None, :]                                     # N x m
    A_m = A["A_minus"]
    X = np.linalg.solve(A_m, Umat)                                   # A^-1 U
    VX = V.T @ X                                                     # m x m = VᵀA⁻¹U
    Mp = np.eye(len(cells)) + VX                                     # M'
    sv = np.linalg.svd(VX, compute_uv=False)
    eta = float(sv[0])
    diag = np.diag(VX)
    d_each = diag / deltas
    # independent formula for the per-face d (must agree exactly with diag)
    d_check = np.array([prb.grad_r(U, c) @ np.linalg.solve(A_m, P[:, c]) for c in cells])
    # Woodbury re-check
    b = -prb.s2(); gJ = prb.gradJ()
    A_p = A["A_plus"]
    gm = -gJ @ np.linalg.solve(A_m, b); gp = -gJ @ np.linalg.solve(A_p, b)
    a_f = np.array([gJ @ np.linalg.solve(A_m, Phi[:, j]) for j in range(len(cells))])
    rho = np.array([-prb.grad_r(U, c) @ np.linalg.solve(A_m, b) for c in cells])
    rhs = -(deltas * a_f) @ np.linalg.solve(Mp, rho)
    return dict(N=N, stretch=st, cells=cells, theta=[th1, th2], state=U,
                U=Umat, V=V, A_minus=A_m, Mprime=Mp, VX=VX,
                eta=eta, sv=[float(x) for x in sv], diag=[float(x) for x in diag],
                d_each=[float(x) for x in d_each], d_check=[float(x) for x in d_check],
                max_abs_d=float(np.max(np.abs(d_each))),
                eta_minus_maxd=float(eta - np.max(np.abs(d_each))),
                ratio=float(eta / np.max(np.abs(d_each))),
                offdiag=[float(VX[0, 1]), float(VX[1, 0])],
                cond_M=float(np.linalg.cond(Mp)),
                wood_err=float(abs((gp - gm) - rhs) / max(abs(gp - gm), abs(rhs), 1e-300)),
                lhs=float(gp - gm), rhs=float(rhs))


res = []
for rec in EVENTS:
    if rec.get("failed"):
        continue
    res.append(run(rec))

# ---- output ----
npz = {}
for k, x in enumerate(res):
    tag = f"ev{k}_N{x['N']}_s{x['stretch']:.1f}"
    npz[tag + "_Aminus"] = x["A_minus"]
    npz[tag + "_Umat"] = x["U"]
    npz[tag + "_V"] = x["V"]
    npz[tag + "_Mprime"] = x["Mprime"]
    npz[tag + "_VX"] = x["VX"]
    npz[tag + "_state"] = x["state"]
np.savez_compressed(os.path.join(OUT, "eta_matrices.npz"), **npz)

summary = []
print(f"{'event':>18s} {'eta=smax':>10s} {'max|d|':>9s} {'s2':>9s} {'eta-max|d|':>10s} {'eta/max|d|':>10s} "
      f"{'|G12|':>9s} {'|G21|':>9s} {'cond(M)':>8s} {'Woodby':>9s}")
for x in res:
    tag = f"N={x['N']} s={x['stretch']:.1f}"
    print(f"{tag:>18s} {x['eta']:>10.6f} {x['max_abs_d']:>9.6f} {x['sv'][1]:>9.6f} "
          f"{x['eta_minus_maxd']:>10.2e} {x['ratio']:>10.6f} "
          f"{abs(x['offdiag'][0]):>9.2e} {abs(x['offdiag'][1]):>9.2e} "
          f"{x['cond_M']:>8.4f} {x['wood_err']:>9.1e}")
    print(f"   VᵀA⁻¹U =\n{np.array2string(x['VX'], precision=8, suppress_small=False)}")
    print(f"   M' =\n{np.array2string(x['Mprime'], precision=8)}")
    print(f"   d_each={np.array2string(np.array(x['d_each']),precision=8)}  "
          f"(independent formula {np.array2string(np.array(x['d_check']),precision=8)})")
    print(f"   property: exactly equal? {abs(x['eta']-x['max_abs_d'])<1e-12}  "
          f"agree to three digits? {abs(x['eta']-x['max_abs_d'])/x['max_abs_d']<1e-3}")
    summary.append({k: (v if not isinstance(v, np.ndarray) else None) for k, v in x.items()})
json.dump(summary, open(os.path.join(OUT, "eta_check.json"), "w"), indent=1)
print("\nwrote data/eta_matrices.npz, data/eta_check.json")

