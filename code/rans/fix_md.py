import io

p = "2d_pilot_template.md"
s = io.open(p, encoding="utf-8").read()

R = []
R.append((
 '4. **eta is O(0.1) in 2D (not above O(1)) and grows slowly with m** (T5). That is, the Woodbury factor M=I+V^T A^-1 U of (B.2) is still well conditioned on the 2D polyhedral set, so the low-rank update path is **numerically feasible**.',
 '4. **eta is O(0.1) in 2D and grows slowly with m** (table in §6). **But this conclusion only holds for the resolvent**: switching to the unit-damped operator A+I raises eta for the same events to 0.5-4.2e3 (last two columns of the §6 table), because near-uniform regions still carry near-null modes. The premise of "low-rank update is feasible" is therefore to build the Woodbury factor from the operator the solver actually uses, not from the bare steady-state operator.'))
R.append(('The event count grows linearly with the window tau (see T2)', 'The event count grows linearly with the window tau (see the §4 table)'))
R.append((
 '- The identity **holds**: best case @@idn_64vanleer@@ (machine precision), worst case @@idn_64minmod@@ (limited by snap quality; the same-state error @@samestate_64minmod@@ is of the same order, so the whole residual comes from "the state has not yet landed exactly on the kink", not from a defect of the identity itself).',
 '- The identity **holds to machine precision**: the four cases are @@idn_64minmod@@ / @@idn_64vanleer@@ / @@idn_128minmod@@ / @@idn_128vanleer@@, all at the 1e-16 level (the double-precision rounding limit). The same-state error (the difference of R between the two one-sided branches at the same state) is also 1e-17, so the snapping really placed the state on the kink and the residual is not caused by the kink being off target.'))
R.append((
 '- **numerical rank = m** (@@rank_64vanleer@@ = @@m_64vanleer@@ etc.), and the difference matrix of every single event has rank exactly 1 (self-check + per-event recheck).',
 '- **numerical rank = m** (identical in all four cases: @@rank_64minmod@@=@@m_64minmod@@, @@rank_64vanleer@@=@@m_64vanleer@@, @@rank_128minmod@@=@@m_128minmod@@, @@rank_128vanleer@@=@@m_128vanleer@@), and the difference matrix of every single event has rank exactly 1 (self-check + per-event recheck).'))
R.append((
 '- **eta is O(0.1)** and grows very slowly with m (from m=1 to 96 it grows by only @@eta_growth@@). That is, M=I+V^T A^-1 U in (B.2) is **far from singular** on the 2D polyhedral set, and the Woodbury/low-rank path is numerically safe: this supports the feasibility of replacing the global LU with local low-rank updates.',
 '- **eta is O(0.1)** and grows very slowly with m (from m=1 to 96 it grows by only @@eta_growth@@). On the resolvent M=I+V^T A^-1 U is **far from singular**, so the Woodbury/low-rank path is numerically feasible.\n- **But eta depends strongly on the operator**: with A+I (sigma=1) the same events give @@eta1_64minmod@@ / @@eta1_64vanleer@@ / @@eta1_128minmod@@ / @@eta1_128vanleer@@. This has the same origin as the blow-up of cond(A): rows in near-uniform regions are almost zero, A+I keeps those near-null modes, and A^-1 amplifies along them. **Conclusion: eta is not a purely geometric quantity but a function of (operator, event set); a low-rank approximation must be built on the operator the solver actually uses (here the BDF1 resolvent)**.'))
R.append(('(this pilot drops @@drop_128minmod@@)',
          '(128² minmod drops @@drop_128minmod@@, 64² minmod drops @@drop_64minmod@@)'))
R.append(('At 128² the LU fill is the dominant consumer (nnz(J)~@@nnz_128minmod@@, fill ~ @@fill128@@).',
          'At 128² the LU fill is the dominant consumer (nnz(J)~@@nnz_128minmod@@, fill~@@fill128@@ entries ~ 0.8 GB); the measured 256² peak is 6.6 GB (fill 2.9e8 entries), which saturates a 10 GB machine.'))
R.append(('256² has a **real data point** (T11: Jacobian + one LU only, no full time march), used to constrain the extrapolation.',
          '256² has a **real data point** (last table of §8.2: Jacobian + one LU only, no time march), so the t_jac/t_lu values in the two 256² rows are measured rather than fitted.'))
R.append((
 '256² is only trustworthy for "kernel cost" (T11); a full LU needs >=2 GB and ~@@t_splu_256@@ s per solve, so a time march on this machine is not recommended.',
 'The kernel cost at 256² is trustworthy (4.11 s per solve on one core), but one full LU takes @@t_splu_256@@ s with a 6.6 GB peak, so **a 256² time march on this machine is not recommended**; the fill for van Leer at 256² extrapolates to ~4.4e8 entries (>8 GB), which this machine cannot run (aborted; that row in the E1 table is extrapolated).'))
R.append(('and the LU memory (>=@@fill128@@ fill x 128² extrapolation) becomes a hard constraint',
          'and the LU memory becomes a hard constraint (measured fill at 128² is ~@@fill128@@ entries; extrapolating as N^1.5 to 1e5 cells gives about 5e8 entries ~ 6 GB, right at the edge of a 10 GB machine)'))
R.append(('T8 shows the per-cell cost on a single core', 'The §8.2 table shows the per-cell cost on a single core'))
R.append(('(column T3)', '(column of the §5 table)'))
R.append(('3. **d is one to two orders of magnitude smaller in 2D than in 1D**', '3. **d is somewhat more than one order of magnitude smaller in 2D than in 1D**'))

n = 0
for a, b in R:
    if a in s:
        s = s.replace(a, b)
        n += 1
    else:
        print("MISS:", a[:50])
io.open(p, "w", encoding="utf-8").write(s)
print("applied", n, "of", len(R))
