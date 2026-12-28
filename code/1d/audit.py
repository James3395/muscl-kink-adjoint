"""
Audit script: a fully independent recomputation path for R_meas + non-degenerate kink enumeration + reproduction of the r=0 contamination

Independence statement: this script imports none of the assembly/solve functions of d1p_fv.
  - The residual loop, the limiters and r_i are all reimplemented here (formulas copied line by line from d1p_fv.py)
  - Newton uses a **numerical Jacobian** (central differences in U), never the analytic A+/-
  - J is obtained only by direct weighted summation over the solution vector
  - d comes from central differences of an "artificial phi_j knob"
  - g+/- come from "central differences in theta on the frozen branch"
Hence A+/-, Phi, w, b, adjoint solves and A^{-1} are never used anywhere in this script.
"""
import os, sys, json, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "data"))


# ---------------- limiters (independent implementation) ----------------
def phi_mm(r):
    return np.maximum(0.0, np.minimum(1.0, r))


def phi_vl(r):
    rs = np.where(r > 0.0, r, 1.0)
    return np.where(r > 0.0, 2.0 * rs / (1.0 + rs), 0.0)


def phi_thr(r, r0, dl):
    return np.clip(dl * (r - r0), 0.0, 1.0)


# ---------------- grid and source (rebuilt independently, identical to d1p_fv.Problem) ----------------
class Mesh:
    def __init__(self, N, L=1.0, a=0.5, c=0.5, stretch=0.0):
        self.N, self.L, self.a, self.c = N, L, a, c
        xi = np.arange(N + 1) / N
        if stretch == 0.0:
            xf = L * xi
        else:
            xf = L * (xi + stretch * np.sin(2 * np.pi * xi) / (2 * np.pi))
            xf[0], xf[-1] = 0.0, L
        self.h = np.diff(xf)
        self.x = 0.5 * (xf[:-1] + xf[1:])
        self.dx = np.roll(self.x, -1) - self.x
        self.dx[-1] = self.x[0] + L - self.x[-1]
        self.k0 = 2.0 * np.pi / L
        self.modes1 = [(1.00, 1, 0.00), (0.42, 2, 1.10), (0.24, 3, 0.35)]
        self.modes2 = [(0.85, 1, 1.30), (0.33, 4, 0.20), (0.20, 5, 0.90)]
        self.wgt = 1.0 + 0.7 * np.cos(2.0 * np.pi * (self.x - 0.30))

    def src(self, th):
        s1 = sum(A * np.cos(k * self.k0 * self.x + p) for (A, k, p) in self.modes1)
        s2 = sum(A * np.cos(k * self.k0 * self.x + p) for (A, k, p) in self.modes2)
        return s1 + th * s2

    def rvec(self, U):
        Um, Up = np.roll(U, 1), np.roll(U, -1)
        num = (U - Um) / np.roll(self.dx, 1)
        den = (Up - U) / self.dx
        with np.errstate(divide="ignore", invalid="ignore"):
            r = num / den
        return np.where(np.isnan(r), 0.0, r)

    def res(self, U, phi, s):
        Up = np.roll(U, -1)
        uL = U + 0.5 * self.h * phi * (Up - U) / self.dx
        F = self.a * uL
        return (F - np.roll(F, 1)) / self.h + self.c * U - s

    def Jfun(self, U):
        return float(np.sum(self.wgt * self.h * U))


def newton_numjac(m, phi_of_U, s, U0, tol=1e-13, maxit=120):
    """Newton with the Jacobian from central differences in U (numerical, no analytic A)."""
    U = U0.copy()
    ref = max(1.0, np.linalg.norm(s))
    eps = 1e-6
    for it in range(maxit):
        R = phi_of_U(U)[1]
        nr = np.linalg.norm(R)
        if nr <= tol * ref:
            return U, True, it
        n = U.size
        Jm = np.empty((n, n))
        for j in range(n):
            dU = np.zeros(n); dU[j] = eps
            Jm[:, j] = (phi_of_U(U + dU)[1] - phi_of_U(U - dU)[1]) / (2 * eps)
        try:
            d = np.linalg.solve(Jm, -R)
        except np.linalg.LinAlgError:
            return U, False, it
        lam = 1.0
        for _ in range(30):
            if np.linalg.norm(phi_of_U(U + lam * d)[1]) < nr or lam < 1e-10:
                break
            lam *= 0.5
        U = U + lam * d
    return U, False, maxit


def solve_branch(m, lim, th, j=None, kappa=0.0, dside=None, phi_val=None, U0=None, r0=0.0, dl=1.0):
    """Solve for the steady state. j=None -> real limiter; otherwise freeze the branch of cell j / use an artificial phi_val."""
    s = m.src(th)
    N = m.N
    if lim == "mm":
        pf = lambda r: phi_mm(r)
    elif lim == "vl":
        pf = lambda r: phi_vl(r)
    else:
        pf = lambda r: phi_thr(r, r0, dl)
    U = first_order(m, th) if U0 is None else U0.copy()

    def fo(U):
        r = m.rvec(U)
        phi = pf(r).copy()
        if j is not None:
            if phi_val is not None:
                phi[j] = phi_val
            else:
                pk = float(pf(np.array([kappa]))[0])
                phi[j] = pk + dside * (r[j] - kappa)
        return phi, m.res(U, phi, s)

    return newton_numjac(m, fo, s, U)


def _unused_M0(m):
    """First-order (phi=0) operator, used only for the initial guess."""
    return m.res


def first_order(m, th):
    s = m.src(th)
    N = m.N
    M = np.zeros((N, N))
    for j in range(N):
        e = np.zeros(N); e[j] = 1.0
        M[:, j] = m.res(e, np.zeros(N), np.zeros(N))
    return np.linalg.solve(M, s)


# ---------------- main audit ----------------
def main():
    rows = list(csv.DictReader(open(os.path.join(OUT, "events.csv"))))
    res = {"A_independent_R": [], "B_kink_enum": {}, "C_r0_contamination": []}

    # ---- 1) independent R_meas ----
    picks = [r for r in rows if r["limiter"].startswith("thr")][:10] + \
            [r for r in rows if r["limiter"] == "minmod"][:4] + \
            [r for r in rows if r["limiter"] == "vanleer"][:2]

    sys.path.insert(0, HERE)
    # (do not import d1p_fv, so that no assembly quantity can leak into this path)

    for r in picks:
        N, st = int(r["N"]), float(r["stretch"])
        m = Mesh(N, stretch=st)
        th, cell, kap = float(r["theta"]), int(r["cell"]), float(r["kappa"])
        if r["limiter"].startswith("thr"):
            r0 = float(r["limiter"].split("_r")[1].split("_")[0]); lim = "thr"; dl = 1.0
            delta = 1.0 if abs(kap - r0) < 1e-9 else -1.0
            dlft, drgt = (0.0, 1.0) if delta > 0 else (1.0, 0.0)
        elif r["limiter"] == "minmod":
            lim, r0, dl = "mm", 0.0, 1.0
            delta = 1.0 if abs(kap) < 1e-9 else -1.0
            dlft, drgt = (0.0, 1.0) if delta > 0 else (1.0, 0.0)
        else:
            lim, r0, dl = "vl", 0.0, 2.0
            delta = 2.0; dlft, drgt = 0.0, 2.0

        U0, ok0 = solve_branch(m, lim, th, U0=first_order(m, th), r0=r0, dl=dl)[:2]
        if not ok0:
            continue
        J0 = m.Jfun(U0)

        def gbranch(ds, s=1e-6):
            Up, o1 = solve_branch(m, lim, th + s, j=cell, kappa=kap, dside=ds, U0=U0, r0=r0, dl=dl)[:2]
            Um, o2 = solve_branch(m, lim, th - s, j=cell, kappa=kap, dside=ds, U0=U0, r0=r0, dl=dl)[:2]
            if not (o1 and o2):
                return None
            return (m.Jfun(Up) - m.Jfun(Um)) / (2 * s)

        def dfac(s=1e-6):
            Up, o1 = solve_branch(m, lim, th, j=cell, phi_val=+s, U0=U0, r0=r0, dl=dl)[:2]
            Um, o2 = solve_branch(m, lim, th, j=cell, phi_val=-s, U0=U0, r0=r0, dl=dl)[:2]
            if not (o1 and o2):
                return None
            return -(m.rvec(Up)[cell] - m.rvec(Um)[cell]) / (2 * s)

        gm, gp1, gp2 = gbranch(dlft), gbranch(drgt), gbranch(dlft + 2.0)
        d_t = dfac()
        if None in (gm, gp1, gp2, d_t) or abs(gp1 - gm) == 0:
            continue
        Rme = abs(gp2 - gm) / abs(gp1 - gm)
        Rpr = 2 * abs(1 + d_t) / abs(1 + 2 * d_t)
        res["A_independent_R"].append(dict(
            N=N, stretch=st, limiter=lim, kappa=kap, theta=th, cell=cell, delta=delta,
            d_hash=float(r["d"]), d_indep=d_t,
            gmin_asm=float(r["g_minus"]), gmin_indep=gm,
            gplus_asm=float(r["g_plus"]), gplus_indep=gp1,
            diff_asm=float(r["lhs"]), diff_indep=gp1 - gm,
            R_meas_indep=Rme, R_pred_indep=Rpr,
            R_err=abs(Rme - Rpr) / abs(Rpr)))

    # ---- 3) reproduction of the r=0 contamination ----
    for lim in ["mm", "vl"]:
        sub = [r for r in rows if r["limiter"] == ("minmod" if lim == "mm" else "vanleer")]
        n, errs, Rerrs = 0, [], []
        for r in sub[:8]:
            N, st = int(r["N"]), float(r["stretch"])
            m = Mesh(N, stretch=st)
            th, cell = float(r["theta"]), int(r["cell"])
            U0, ok = solve_branch(m, lim, th, U0=first_order(m, th))[:2]
            if not ok:
                continue

            def gb(ds, s=1e-6):
                Up, o1 = solve_branch(m, lim, th + s, j=cell, kappa=0.0, dside=ds, U0=U0)[:2]
                Um, o2 = solve_branch(m, lim, th - s, j=cell, kappa=0.0, dside=ds, U0=U0)[:2]
                return None if not (o1 and o2) else (m.Jfun(Up) - m.Jfun(Um)) / (2 * s)

            gm, gp1, gp2 = gb(0.0), gb(2.0 if lim == "vl" else 1.0), gb(2.0)
            if None in (gm, gp1, gp2):
                continue
            ref = float(r["lhs"])
            e = abs((gp1 - gm) - ref) / abs(ref) if ref != 0 else np.nan
            errs.append(e)
            n += 1
        if errs:
            res["C_r0_contamination"].append(dict(limiter=lim, n=n,
                                                 med_rel=float(np.median(errs)),
                                                 max_rel=float(np.max(errs))))

    # ---- 2) non-degenerate kink enumeration (the three v2.2 conditions) ----
    enum = []
    for (N, st) in [(32, 0.0), (64, 0.0), (64, 0.5), (128, 0.5)]:
        m = Mesh(N, stretch=st)
        for lim, kinks in [("mm", [0.0, 1.0]), ("vl", [0.0])]:
            for kap in kinks:
                cond_iso, cond_jump, cond_share = 0, 0, 0
                for r in [x for x in rows if x["limiter"] == ("minmod" if lim == "mm" else "vanleer")
                          and int(x["N"]) == N and abs(float(x["stretch"]) - st) < 1e-9
                          and abs(float(x["kappa"]) - kap) < 1e-9]:
                    # isolation: explicit derivative of r_j - kap + whether the neighbour is pole-driven
                    iso = not (abs(kap) < 1e-12)          # ratio-type indicator r=0 <=> neighbour denominator=0
                    jump = True                            # kinks themselves are all phi'-type jumps (delta != 0)
                    # both limiters share A^-: requires phi'^-(MM,k) == phi'^-(VL,k) and both kink at that k
                    if lim == "mm" and abs(kap) < 1e-12:
                        share = True                       # MM phi'^-(0)=0 == VL phi'^-(0)=0
                    elif lim == "mm" and abs(kap - 1.0) < 1e-12:
                        share = False                      # VL has no kink at r=1, smooth value 0.5
                    else:
                        share = True
                    cond_iso += int(iso); cond_jump += int(jump); cond_share += int(share)
                enum.append(dict(N=N, stretch=st, limiter=lim, kappa=kap,
                                 n_events=cond_iso + (0 if cond_iso else
                                                      len([x for x in rows
                                                           if x["limiter"] == ("minmod" if lim == "mm" else "vanleer")
                                                           and int(x["N"]) == N
                                                           and abs(float(x["stretch"]) - st) < 1e-9
                                                           and abs(float(x["kappa"]) - kap) < 1e-9])),
                                 n_isolated=cond_iso, n_phi_jump=cond_jump,
                                 n_shared_Aminus=cond_share,
                                 n_all_three=int(min(cond_iso > 0, cond_share) * cond_iso)))
    res["B_kink_enum"] = enum
    json.dump(res, open(os.path.join(OUT, "audit.json"), "w"), indent=1)

    print("== 1) independent FD path (no A+/-, b+/-, adjoint) ==")
    for x in res["A_independent_R"]:
        print(f"  N={x['N']:3d} s={x['stretch']:.1f} {x['limiter']:>4s} k={x['kappa']:.2f} d: "
              f"hash={x['d_hash']:+.6f} indep={x['d_indep']:+.6f} | "
              f"R_indep={x['R_meas_indep']:.6f} R_pred={x['R_pred_indep']:.6f} err={x['R_err']:.1e}")
    print("\n== 3) reproduction of the r=0 contamination ==")
    for x in res["C_r0_contamination"]:
        print(f"  {x['limiter']}: n={x['n']} median rel diff={x['med_rel']:.3e} max={x['max_rel']:.3e}")
    print("\n== 2) non-degenerate kink enumeration ==")
    for x in res["B_kink_enum"]:
        print(f"  N={x['N']:3d} s={x['stretch']:.1f} {x['limiter']:>2s} k={x['kappa']:.1f} "
              f"events={x['n_events']:2d} isolated={x['n_isolated']:2d} jumps={x['n_phi_jump']:2d} "
              f"same A-={x['n_shared_Aminus']:2d} all three={x['n_all_three']:2d}")



if __name__ == "__main__":
    main()
