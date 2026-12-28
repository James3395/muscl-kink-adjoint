"""D1' main numerical-validation driver v2. Results are written to ../data/."""
import os, sys, json, csv, warnings
import numpy as np
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d1p_fv import Problem, Limiter, solve_steady, solve_frozen, solve_artificial, first_order_state, _newton

OUT = os.path.normpath(os.path.join(HERE, "..", "data"))
os.makedirs(OUT, exist_ok=True)
TS = np.linspace(-2.0, 2.0, 601)


def sweep_states(prb, lim, ts):
    U = first_order_state(prb, ts[0])
    out = []
    for t in ts:
        U, ok, _, _ = solve_steady(prb, lim, t, U0=U)
        out.append(U.copy())
    return np.array(out)


def find_events(prb, lim, ts, states, kappa):
    R = np.array([prb.r_ratio(u) for u in states])
    ev = []
    for i in range(prb.N):
        f = R[:, i] - kappa
        ok = np.isfinite(f)
        for k in range(len(ts) - 1):
            if not (ok[k] and ok[k + 1]) or f[k] * f[k + 1] >= 0:
                continue
            a, b = ts[k], ts[k + 1]

            def g(t, i=i):
                U0 = states[int(np.argmin(np.abs(ts - t)))]
                U, okk, _, _ = solve_steady(prb, lim, t, U0=U0)
                return prb.r_ratio(U)[i] - kappa if okk else np.nan

            ga, gb = g(a), g(b)
            if not (np.isfinite(ga) and np.isfinite(gb)) or ga * gb >= 0:
                continue
            try:
                root = brentq(g, a, b, xtol=1e-15, rtol=1e-15, maxiter=200)
            except Exception:
                continue
            U0 = states[int(np.argmin(np.abs(ts - root)))]
            U, okk, _, _ = solve_steady(prb, lim, root, U0=U0)
            if not okk:
                continue
            rr = prb.r_ratio(U)
            if not np.isfinite(rr[i]) or abs(rr[i] - kappa) > 1e-11:
                continue
            ev.append((float(root), int(i), U.copy()))
    ev.sort(key=lambda z: z[0])
    return ev


def kink_of(lim, kappa):
    for (k, dl, dr) in lim.kinks:
        if abs(k - kappa) < 1e-13:
            return dl, dr, dr - dl
    raise KeyError(kappa)


def analyse(prb, lim, theta, cell, U, kappa):
    dl, dr, delta = kink_of(lim, kappa)
    A = prb.assemble(U, theta, lim, tol=1e-7)
    if len(A["S"]) != 1 or A["S"][0] != cell:
        return None
    a, d, rho = A["a"][cell], A["d"][cell], A["rho"][cell]
    lhs = A["g_plus"] - A["g_minus"]
    rhs = -delta * a * rho / (1.0 + delta * d)
    den = max(abs(lhs), abs(rhs))
    err = abs(lhs - rhs) / den if den > 1e-300 else 0.0
    dA = A["A_plus"] - A["A_minus"]
    r1 = np.max(np.abs(dA - delta * np.outer(A["Phi"][cell], A["w"][cell]))) / max(np.max(np.abs(dA)), 1e-300)
    return dict(N=prb.N, stretch=float(prb.stretch_tag), limiter=lim.tag, kappa=kappa,
                theta=theta, cell=int(cell), delta=delta, d=d, a=a, rho=rho,
                g_minus=A["g_minus"], g_plus=A["g_plus"], lhs=lhs, rhs=rhs,
                err_rel=err, rank1_rel=r1, one_plus=1.0 + delta * d,
                cond_plus=float(np.linalg.cond(A["A_plus"])),
                dJ=0.5 * abs(lhs), dJ_pred=0.5 * abs(delta * a * rho) / abs(1 + delta * d))


def fd_g(prb, lim, theta, cell, kappa, dside, s, Ubase):
    Up, o1, _, _ = solve_frozen(prb, lim, theta + s, cell, kappa, dside, U0=Ubase)
    Um, o2, _, _ = solve_frozen(prb, lim, theta - s, cell, kappa, dside, U0=Ubase)
    if not (o1 and o2):
        return None
    return (np.sum(prb.wgt * prb.h * Up) - np.sum(prb.wgt * prb.h * Um)) / (2 * s)


def fd_factors(prb, lim, theta, cell, kappa, s, Ubase):
    Up, o1, _, _ = solve_artificial(prb, lim, theta, cell, +s, U0=Ubase)
    Um, o2, _, _ = solve_artificial(prb, lim, theta, cell, -s, U0=Ubase)
    if not (o1 and o2):
        return None
    d = -(prb.r_ratio(Up)[cell] - prb.r_ratio(Um)[cell]) / (2 * s)
    a = -(np.sum(prb.wgt * prb.h * Up) - np.sum(prb.wgt * prb.h * Um)) / (2 * s)
    Tp, o3, _, _ = solve_frozen(prb, lim, theta + s, cell, kappa, 0.0, U0=Ubase)
    Tm, o4, _, _ = solve_frozen(prb, lim, theta - s, cell, kappa, 0.0, U0=Ubase)
    if not (o3 and o4):
        return None
    rho = (prb.r_ratio(Tp)[cell] - prb.r_ratio(Tm)[cell]) / (2 * s)
    return dict(d=d, a=a, rho=rho)


CONFIGS = [("minmod", dict()), ("vanleer", dict())] + \
          [("thr", dict(r0=r0, delta=1.0)) for r0 in [0.0, 0.3, 0.6, 0.9, 1.2]]
GRIDS = [(32, 0.0), (64, 0.0), (128, 0.0), (64, 0.5), (128, 0.5)]


def main():
    rows, fdrows, dist = [], [], {}
    ladder = {}
    for (N, st) in GRIDS:
        prb = Problem(N, stretch=st); prb.stretch_tag = st
        for (name, kw) in CONFIGS:
            lim = Limiter(name, **kw)
            states = sweep_states(prb, lim, TS)
            for (kappa, dl, dr) in lim.kinks:
                ev = find_events(prb, lim, TS, states, kappa)
                ds, nfd = [], 0
                stride = max(1, len(ev) // 10)
                for (t, cell, U) in ev[::stride]:
                    r = analyse(prb, lim, t, cell, U, kappa)
                    if r is None:
                        continue
                    rows.append(r); ds.append(r["d"])
                    if N >= 128 or nfd >= 10 or not (0.02 < abs(r["one_plus"]) < 30) or abs(r["d"]) > 20:
                        continue
                    f = fd_factors(prb, lim, t, cell, kappa, 1e-6, U)
                    if f is None:
                        continue
                    gm = fd_g(prb, lim, t, cell, kappa, dl, 1e-6, U)
                    gp1 = fd_g(prb, lim, t, cell, kappa, dr, 1e-6, U)
                    if gm is None or gp1 is None:
                        continue
                    d1 = gp1 - gm
                    # replace delta by 2 at the same state (artificial slope knob) and measure the ratio
                    gp2 = fd_g(prb, lim, t, cell, kappa, dl + 2.0, 1e-6, U)
                    Rm, Rp = None, None
                    if gp2 is not None and abs(d1) > 0:
                        Rm = abs(gp2 - gm) / abs(d1)
                        Rp = 2 * abs(1 + r["d"]) / abs(1 + 2 * r["d"])
                    fdrows.append(dict(N=N, stretch=st, limiter=lim.tag, kappa=kappa,
                                       theta=t, cell=int(cell), delta=r["delta"],
                                       d_fd=f["d"], d_asm=r["d"], a_fd=f["a"], a_asm=r["a"],
                                       rho_fd=f["rho"], rho_asm=r["rho"],
                                       gmin_fd=gm, gmin_asm=r["g_minus"],
                                       gplus1_fd=gp1, gplus1_asm=r["g_plus"],
                                       diff1_fd=d1, diff1_asm=r["lhs"],
                                       R_meas=Rm, R_pred=Rp))
                    nfd += 1
                if ds:
                    ds = np.array(ds)
                    key = f"N{N}_s{st}_{lim.tag}_k{kappa}"
                    dist[key] = dict(N=N, stretch=st, limiter=lim.tag, kappa=float(kappa),
                                     delta=float(kink_of(lim, kappa)[2]), count=int(len(ds)),
                                     med_abs=float(np.median(np.abs(ds))),
                                     q10=float(np.percentile(np.abs(ds), 10)),
                                     q90=float(np.percentile(np.abs(ds), 90)),
                                     dmin=float(ds.min()), dmax=float(ds.max()),
                                     frac_lt_005=float(np.mean(np.abs(ds) < 0.05)),
                                     frac_lt_01=float(np.mean(np.abs(ds) < 0.1)))
        print(f"  grid N={N} stretch={st} done, cumulative events {len(rows)}", flush=True)

    # ---- step-size ladder (N=64 stretch=0.5, thr r0=0.6, delta=1)
    prb = Problem(64, stretch=0.5); prb.stretch_tag = 0.5
    lim = Limiter("thr", r0=0.6, delta=1.0)
    states = sweep_states(prb, lim, TS)
    ev = find_events(prb, lim, TS, states, 0.6)
    if ev:
        t, cell, U = ev[len(ev) // 2]
        ref = analyse(prb, lim, t, cell, U, 0.6)
        lst = []
        for s in [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7]:
            gm = fd_g(prb, lim, t, cell, 0.6, 0.0, s, U)
            gp = fd_g(prb, lim, t, cell, 0.6, 1.0, s, U)
            if gm is None or gp is None:
                continue
            lst.append(dict(s=s, g_minus=gm, g_plus=gp, diff=gp - gm,
                            err_vs_asm=abs((gp - gm) - ref["lhs"]) / max(abs(ref["lhs"]), 1e-300)))
        ladder = dict(theta=t, cell=int(cell), d=ref["d"], asm_diff=ref["lhs"], rows=lst)

    return rows, fdrows, dist, ladder


def pole_scan():
    """Sweep r0 so that d -> -1/delta, approaching the 1+delta*d=0 pole."""
    out = []
    for r0 in np.linspace(1.05, 1.60, 12):
        prb = Problem(64, stretch=0.5); prb.stretch_tag = 0.5
        lim = Limiter("thr", r0=float(r0), delta=1.0)
        states = sweep_states(prb, lim, TS)
        ev = find_events(prb, lim, TS, states, float(r0))
        recs = []
        for (t, cell, U) in ev:
            r = analyse(prb, lim, t, cell, U, float(r0))
            if r is None:
                continue
            recs.append(dict(theta=t, cell=int(cell), d=r["d"], one_plus=r["one_plus"],
                             cond_plus=r["cond_plus"], diff=abs(r["lhs"]),
                             dJ=abs(r["dJ"])))
        if recs:
            recs.sort(key=lambda z: abs(z["one_plus"]))
            out.append(dict(r0=float(r0), n=len(recs), closest=recs[0],
                            d_median=float(np.median([z["d"] for z in recs]))))
        print(f"  r0={r0:.3f}: {len(recs)} events", flush=True)
    return out


def multi_scan():
    """Multi-kink (B.2): use two parameters to push two cells onto r=r0 simultaneously and check the Woodbury identity."""
    out = []
    for (N, st) in [(32, 0.0), (32, 0.5), (64, 0.0)]:
        prb = Problem(N, stretch=st); prb.stretch_tag = st
        lim = Limiter("thr", r0=0.6, delta=1.0)
        states = sweep_states(prb, lim, TS)
        ev = find_events(prb, lim, TS, states, 0.6)
        if len(ev) < 4:
            continue
        e1, e2 = ev[1], ev[-2]
        c1, c2 = e1[1], e2[1]
        xc = 0.5 * (prb.x[c1] + prb.x[c2])
        bump = 0.35 * np.exp(-((prb.x - xc) ** 2) / (2 * 0.12 ** 2))
        th = np.array([e1[0], 0.0])
        U = e1[2].copy()

        def st_of(thv, U0):
            return solve_steady(prb, lim, thv[0], U0=U0, s_extra=thv[1] * bump)

        for _ in range(40):
            U, ok, _, _ = st_of(th, U)
            r = prb.r_ratio(U)
            F = np.array([r[c1] - 0.6, r[c2] - 0.6])
            if np.max(np.abs(F)) < 1e-12:
                break
            Jm = np.zeros((2, 2))
            for j in range(2):
                tp = th.copy(); tp[j] += 1e-6
                tm = th.copy(); tm[j] -= 1e-6
                Up, _, _, _ = st_of(tp, U); Um, _, _, _ = st_of(tm, U)
                rp, rm = prb.r_ratio(Up), prb.r_ratio(Um)
                Jm[0, j] = (rp[c1] - rm[c1]) / 2e-6
                Jm[1, j] = (rp[c2] - rm[c2]) / 2e-6
            try:
                dth = np.linalg.solve(Jm, -F)
            except np.linalg.LinAlgError:
                break
            lam = 1.0
            for _ in range(15):
                Un, _, _, _ = st_of(th + lam * dth, U)
                rn = prb.r_ratio(Un)
                if np.max(np.abs([rn[c1] - 0.6, rn[c2] - 0.6])) < np.max(np.abs(F)) or lam < 1e-6:
                    break
                lam *= 0.5
            th = th + lam * dth
        U, ok, _, _ = st_of(th, U)
        r = prb.r_ratio(U)
        resid = max(abs(r[c1] - 0.6), abs(r[c2] - 0.6))
        if resid > 1e-7:
            out.append(dict(N=N, stretch=st, m=2, failed=True, resid=float(resid)))
            continue
        phi = lim.phi(r)
        A_m = prb.full_jac(U, phi, "-"); A_p = prb.full_jac(U, phi, "+")
        b = -prb.s2(); gJ = prb.gradJ(); P = prb.dR_dphi(U)
        cells = [c1, c2]; deltas = np.array([1.0, 1.0])
        W = np.column_stack([prb.grad_r(U, c) for c in cells])
        Phi = np.column_stack([P[:, c] for c in cells])
        Umat = Phi * deltas[None, :]
        Ainv_U = np.linalg.solve(A_m, Umat)
        a_f = np.array([gJ @ np.linalg.solve(A_m, Phi[:, j]) for j in range(2)])
        rho_f = np.array([-prb.grad_r(U, c) @ np.linalg.solve(A_m, b) for c in cells])
        Mmat = np.eye(2) + W.T @ Ainv_U
        gp = -gJ @ np.linalg.solve(A_p, b); gm = -gJ @ np.linalg.solve(A_m, b)
        lhs = gp - gm
        rhs = -(deltas * a_f) @ np.linalg.solve(Mmat, rho_f)
        eta = float(np.linalg.norm(W.T @ Ainv_U, 2))
        lead = -float(np.sum(deltas * a_f * rho_f))
        bound = eta / max(1 - eta, 1e-12) * np.linalg.norm(deltas * a_f) * np.linalg.norm(rho_f)
        # compare with the m=1 single-face approximation (to show that multiple faces are necessary)
        single = 0.0
        for j in range(2):
            single += -deltas[j] * a_f[j] * rho_f[j] / (1 + deltas[j] * np.array(
                [prb.grad_r(U, c) @ np.linalg.solve(A_m, P[:, c]) for c in cells])[j])
        out.append(dict(N=N, stretch=st, m=2, failed=False, resid=float(resid),
                        theta=[float(th[0]), float(th[1])], cells=[int(c1), int(c2)],
                        lhs=float(lhs), rhs=float(rhs),
                        err_rel=float(abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)),
                        eta=eta, eta_lt_1=bool(eta < 1), lead=float(lead),
                        wood_minus_lead=float(rhs - lead), bound=float(bound),
                        bound_ok=bool(abs(rhs - lead) <= bound + 1e-14),
                        kappa_nc=float(abs(np.sum(deltas * a_f * rho_f)) / max(
                            np.sum(np.abs(deltas * a_f * rho_f)), 1e-300)),
                        sum_single=float(single),
                        d_each=[float(x) for x in [prb.grad_r(U, c) @ np.linalg.solve(A_m, P[:, c]) for c in cells]]))
        print(f"  N={N} s={st} m=2 res={resid:.1e} err={out[-1]['err_rel']:.2e}", flush=True)
    return out


def wendel(N, m):
    from math import comb
    if m <= N:
        return 1.0
    return 2.0 ** (-(m - 1)) * sum(comb(m - 1, k) for k in range(min(N, m)))


def classify(S):
    from scipy.optimize import minimize, linprog
    N, m = S.shape
    obj = lambda l: float(np.sum((S @ l) ** 2))
    jac = lambda l: 2 * S.T @ (S @ l)
    cons = [{"type": "eq", "fun": lambda l: np.sum(l) - 1.0, "jac": lambda l: np.ones(m)}]
    r = minimize(obj, np.ones(m) / m, jac=jac, bounds=[(0, 1)] * m, constraints=cons,
                 method="SLSQP", options=dict(ftol=1e-14, maxiter=500))
    nu = float(np.linalg.norm(S @ np.clip(r.x, 0, None)))
    Aeq = np.zeros((N + 1, m + 1)); Aeq[:N, :m] = S; Aeq[N, :m] = 1.0
    beq = np.zeros(N + 1); beq[N] = 1.0
    Aub = np.zeros((m, m + 1)); Aub[:, :m] = -np.eye(m); Aub[:, m] = 1.0
    c = np.zeros(m + 1); c[m] = -1.0
    lp = linprog(c, A_ub=Aub, b_ub=np.zeros(m), A_eq=Aeq, b_eq=beq,
                 bounds=[(0, 1)] * m + [(0, 1)], method="highs")
    tst = -lp.fun if lp.status == 0 else 0.0
    diffs = S[:, 1:] - S[:, :1]
    sv = np.linalg.svd(diffs, compute_uv=False) if diffs.size else np.array([0.0])
    deff = int(np.sum(sv > 1e-9 * max(sv[0], 1e-300)))
    if nu > 1e-7:
        cls = "B1"
    elif tst > 1e-8:
        cls = "B2" if deff == N else "B3a"
    else:
        cls = "B3b"
    return cls, nu, float(tst), deff


def classification_scan():
    rng = np.random.default_rng(2026)
    out = {"random": [], "structured": [], "deff_ok": True, "b2_needs_m_gt_N": []}
    for N in [2, 3, 4, 5, 6]:
        for m in [2, 3, 4, 6, 8, 12]:
            cnt = {"B1": 0, "B2": 0, "B3a": 0, "B3b": 0}
            nus = []
            rep = 200
            for _ in range(rep):
                V = rng.normal(size=(N, m)); V /= np.linalg.norm(V, axis=0, keepdims=True)
                V *= rng.choice([-1.0, 1.0], size=m)[None, :]
                cls, nu, t, deff = classify(V)
                cnt[cls] += 1; nus.append(nu)
                if deff > m - 1:
                    out["deff_ok"] = False
                if cls == "B2" and m <= N:
                    out["b2_needs_m_gt_N"].append((N, m))
            out["random"].append(dict(N=N, m=m, rep=rep, counts=cnt,
                                      freq_B1=cnt["B1"] / rep, wendel=wendel(N, m),
                                      nu_median=float(np.median(nus)),
                                      nu_min=float(np.min(nus))))
        # subspace construction -> B3a
        for dsub in [1, 2]:
            if dsub >= N:
                continue
            for m in [3, 4, 5, 6]:
                cnt = {"B1": 0, "B2": 0, "B3a": 0, "B3b": 0}
                for _ in range(100):
                    Q, _ = np.linalg.qr(rng.normal(size=(N, dsub)))
                    V = Q @ rng.normal(size=(dsub, m))
                    V /= np.maximum(np.linalg.norm(V, axis=0, keepdims=True), 1e-300)
                    cls, nu, t, deff = classify(V)
                    cnt[cls] += 1
                out["structured"].append(dict(kind="subspace", N=N, m=m, dsub=dsub, counts=cnt))
        # edge-pair construction -> B3b
        for m in [3, 4, 5]:
            cnt = {"B1": 0, "B2": 0, "B3a": 0, "B3b": 0}
            for _ in range(60):
                V = rng.normal(size=(N, m)); V /= np.linalg.norm(V, axis=0, keepdims=True)
                V[:, 1] = -V[:, 0]
                cls, nu, t, deff = classify(V)
                cnt[cls] += 1
            out["structured"].append(dict(kind="edge_pair", N=N, m=m, counts=cnt))
        if N <= 5:
            V = np.concatenate([np.eye(N), -np.eye(N)], axis=1)
            cls, nu, t, deff = classify(V)
            out["structured"].append(dict(kind="plusminus_basis", N=N, m=2 * N,
                                          counts={cls: 1}, nu=nu, tstar=t, deff=deff))
    return out


if __name__ == "__main__":
    print("== events and identity ==", flush=True)
    rows, fdrows, dist, ladder = main()
    if rows:
        with open(os.path.join(OUT, "events.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    if fdrows:
        with open(os.path.join(OUT, "fd.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(fdrows[0].keys())); w.writeheader(); w.writerows(fdrows)
    json.dump(dist, open(os.path.join(OUT, "dist.json"), "w"), indent=1)
    json.dump(ladder, open(os.path.join(OUT, "ladder.json"), "w"), indent=1)
    print(f"events {len(rows)} / FD {len(fdrows)}", flush=True)

    print("== pole sweep ==", flush=True)
    json.dump(pole_scan(), open(os.path.join(OUT, "pole.json"), "w"), indent=1)

    print("== multi-kink (B.2) ==", flush=True)

    json.dump(multi_scan(), open(os.path.join(OUT, "multi.json"), "w"), indent=1)
    print("== classification sweep ==", flush=True)
    json.dump(classification_scan(), open(os.path.join(OUT, "classify.json"), "w"), indent=1)
    print("done", flush=True)

