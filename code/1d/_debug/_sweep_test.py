import numpy as np
import sys
sys.path.insert(0, "/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady

for N in [32, 64]:
    prb = Problem(N)
    print(f"--- N={N} ---")
    for name in ["minmod", "vanleer"]:
        lim = Limiter(name)
        U, ok, it, nr = solve_steady(prb, lim, 0.0)
        Uu = np.abs(U).max()
        D = np.roll(U, -1) - U
        r = prb.r_ratio(U)
        print(f"  {name}: conv={ok} it={it} |R|={nr:.2e} max|U|={Uu:.3f} min|D|={np.abs(D).min():.2e} r:[{r.min():.2f},{r.max():.2f}]")
        # sweep theta and count how often each r_i crosses a kink
        ts = np.linspace(-2.0, 2.0, 401)
        sols = []
        Ucur = Uu * 0 + U
        for t in ts:
            Ucur, ok, _, _ = solve_steady(prb, lim, t, U0=Ucur)
            if not ok:
                print(f"     theta={t:.3f} not converged")
            sols.append(Ucur)
        R = np.array([prb.r_ratio(u) for u in sols])  # (nt, N)
        for (kap, dl, dr) in lim.kinks:
            cnt = 0
            for i in range(N):
                s = np.sign(R[:, i] - kap)
                cnt += int(np.sum(np.abs(np.diff(s)) > 0))
            print(f"     kappa={kap}: number of r_i crossings = {cnt}")

