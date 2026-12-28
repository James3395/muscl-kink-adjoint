"""Where the "wrong-side cost" numbers live, and what each one actually is.

Everything here is read from results/fd_pinned.json (no re-solve): the four
one-sided finite differences along d, the three tangent projections, and the
eight (step, side) branch-set tangents.

Definitions used
----------------
FD_c            the reference finite difference, fd["+1e-06"]
eps_fd(s)       |FD(+s) - FD(-s)| / |FD_c|
                the two-sided asymmetry of the directional derivative:
                how much the derivative differs between the two sides.
eps_tan(s,sg)   |g_set(sg*s).d - FD_c| / |FD_c|
                the accuracy of the one-sided tangent whose branch set was
                determined by a real step sg*s along d.  This is what the
                `spread[*].rel` fields in fd_pinned.json store.
eps_cross(s,sg) |g_set(sg*s).d - FD(-sg*s)| / |FD_c|
                the apples-to-apples analogue of the 1.1e-2 reported for the
                constructed kink state in training_experiment.md 10.2: the
                tangent built for one side against the other side's FD.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "results", "fd_pinned.json")))
fd = {float(k): v for k, v in D["fd"].items()}
vref = D["v_fd"]                      # fd["+1e-06"], the stored reference
drop = D["proj"]["noevt"]["rel"]      # 1.24e-4, the "drop the event term" cost
frzn = D["proj"]["frozen"]["rel"]
exact = D["proj"]["exact"]["rel"]
print(f"reference FD_c={vref:.8e}  noevt rel={drop:.3e}  frozen rel={frzn:.3e} "
      f"  one-sided(s=1e-6) rel={exact:.3e}")

steps = sorted({abs(s) for s in fd})
rows = []
for s in steps:
    fp, fm = fd[+s], fd[-s]
    eps_fd = abs(fp - fm) / abs(vref)
    g = {e["s"]: e["gd"] for e in D["spread"] if abs(e["s"]) == s}
    row = dict(s=s, FD_plus=fp, FD_minus=fm, eps_fd=eps_fd,
               ratio_fd=eps_fd / drop)
    for sg, key in ((+1, "plus"), (-1, "minus")):
        gg = g.get(sg * s)
        if gg is None:
            continue
        row[f"g_{key}"] = gg
        row[f"eps_tan_{key}"] = abs(gg - vref) / abs(vref)
        row[f"eps_cross_{key}"] = abs(gg - fd[-sg * s]) / abs(vref)
        row[f"ratio_tan_{key}"] = row[f"eps_tan_{key}"] / drop
        row[f"ratio_cross_{key}"] = row[f"eps_cross_{key}"] / drop
    rows.append(row)

hdr = ("s", "eps_fd", "ratio_fd", "eps_tan_plus", "eps_tan_minus",
       "eps_cross_plus", "eps_cross_minus")
print("\n" + " ".join(f"{h:>16s}" for h in hdr))
for r in rows:
    print(" ".join(f"{r.get(h, float('nan')):16.4e}" for h in hdr))

out = dict(
    source="results/fd_pinned.json",
    reference=dict(v_fd=vref, note="= fd['+1e-06'], the stored reference"),
    costs=dict(drop_event=drop, frozen=frzn, one_sided_tangent_s1e6=exact),
    definitions=dict(
        eps_fd="|FD(+s)-FD(-s)|/|FD_c|  (two-sided asymmetry = wrong-side cost)",
        eps_tan="|g_set(sg*s).d - FD_c|/|FD_c|  (= the stored spread[*].rel)",
        eps_cross="|g_set(sg*s).d - FD(-sg*s)|/|FD_c|  (10.2-style wrong-side)"),
    rows=rows,
    answer=dict(
        stored_7e5="eps_tan_plus at s=1e-5: the +d-side tangent is within "
                   "7.07e-5 of FD_c; it is an accuracy, not a wrong-side cost",
        stored_1p9e4="eps_tan_minus at s=1e-5: the -d-side tangent, 1.94e-4",
        four_e5="eps_fd at s=1e-7: 4.0e-5, derived from fd['+1e-07'] and "
                "fd['-1e-07'] (not stored as a field)",
        stable="eps_fd is 2.5e-4 / 4.0e-5 / 6.6e-5 at s=1e-6/1e-7/1e-8, i.e. "
               "not stable in s; the O(1e-5) values are at the difference-"
               "quotient noise level and no two-digit value is defensible"))
p = os.path.join(HERE, "results", "wrong_side.json")
json.dump(out, open(p, "w"), indent=1)
print("\nwrote", p)
