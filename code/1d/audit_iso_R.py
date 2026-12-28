import sys,csv,json,numpy as np
sys.path.insert(0,"/workspace/d1p/code")
import audit as A
rows=list(csv.DictReader(open("/workspace/d1p/data/events.csv")))
iso=[r for r in rows if r["limiter"].startswith("thr") and float(r["kappa"])>0.01 and r["limiter"]!="thr_r0.00_d1"]
iso=[r for r in iso if abs(float(r["kappa"])-float(r["limiter"].split("_r")[1].split("_")[0]))<1e-9]
print("isolated candidate events:",len(iso))
out=[]
rng=np.random.default_rng(7)
sel=list(rng.choice(len(iso),size=min(18,len(iso)),replace=False))
for idx in sel:
    r=iso[idx]; N,st=int(r["N"]),float(r["stretch"]); th,cell,kap=float(r["theta"]),int(r["cell"]),float(r["kappa"])
    r0=float(r["limiter"].split("_r")[1].split("_")[0])
    m=A.Mesh(N,stretch=st)
    U0,ok=A.solve_branch(m,"thr",th,r0=r0,dl=1.0)[:2]
    if not ok: continue
    def gb(ds,s=1e-6):
        Up,o1=A.solve_branch(m,"thr",th+s,j=cell,kappa=kap,dside=ds,U0=U0,r0=r0,dl=1.0)[:2]
        Um,o2=A.solve_branch(m,"thr",th-s,j=cell,kappa=kap,dside=ds,U0=U0,r0=r0,dl=1.0)[:2]
        return None if not(o1 and o2) else (m.Jfun(Up)-m.Jfun(Um))/(2*s)
    def df(s=1e-6):
        Up,o1=A.solve_branch(m,"thr",th,j=cell,phi_val=+s,U0=U0,r0=r0,dl=1.0)[:2]
        Um,o2=A.solve_branch(m,"thr",th,j=cell,phi_val=-s,U0=U0,r0=r0,dl=1.0)[:2]
        return None if not(o1 and o2) else -(m.rvec(Up)[cell]-m.rvec(Um)[cell])/(2*s)
    gm,gp1,gp2,d=gb(0.0),gb(1.0),gb(2.0),df()
    if None in (gm,gp1,gp2,d) or abs(gp1-gm)==0: continue
    Rm=abs(gp2-gm)/abs(gp1-gm); Rp=2*abs(1+d)/abs(1+2*d)
    out.append(dict(N=N,stretch=st,theta=th,cell=cell,kappa=kap,d_indep=d,d_asm=float(r["d"]),
                    d_reldiff=abs(d-float(r["d"]))/abs(float(r["d"])),
                    diff_indep=gp1-gm,diff_asm=float(r["lhs"]),
                    gdiff_reldiff=abs((gp1-gm)-float(r["lhs"]))/abs(float(r["lhs"])),
                    R_meas=Rm,R_pred=Rp,R_err=abs(Rm-Rp)/abs(Rp)))
print(f"{'N':>4s} {'s':>4s} {'kap':>5s} {'d_indep':>9s} {'d_asm':>9s} {'|Δd|/d':>9s} {'|Δ(Δg)|/Δg':>11s} {'R_meas':>8s} {'R_pred':>8s} {'R err':>9s}")
for x in out:
    print(f"{x['N']:>4d} {x['stretch']:>4.1f} {x['kappa']:>5.2f} {x['d_indep']:>9.6f} {x['d_asm']:>9.6f} "
          f"{x['d_reldiff']:>9.1e} {x['gdiff_reldiff']:>11.1e} {x['R_meas']:>8.5f} {x['R_pred']:>8.5f} {x['R_err']:>9.1e}")
import numpy as np
if out:
    e=np.array([x["R_err"] for x in out])
    print(f"\nR relative error: med={np.median(e):.2e} max={e.max():.2e}   n={len(out)}")
    dd=np.array([x["d_reldiff"] for x in out]); gg=np.array([x["gdiff_reldiff"] for x in out])
    print(f"d relative difference med={np.median(dd):.2e} max={dd.max():.2e} ;  dg relative difference med={np.median(gg):.2e} max={gg.max():.2e}")
json.dump(out,open("/workspace/d1p/data/audit_indep_R.json","w"),indent=1)
# step-size ladder (first successful event)
x=out[0]; r=[z for z in iso if int(z["N"])==x["N"] and abs(float(z["theta"])-x["theta"])<1e-12][0]
N,st,th,cell,kap=int(r["N"]),float(r["stretch"]),float(r["theta"]),int(r["cell"]),float(r["kappa"])
r0=float(r["limiter"].split("_r")[1].split("_")[0]); m=A.Mesh(N,stretch=st)
U0,ok=A.solve_branch(m,"thr",th,r0=r0,dl=1.0)[:2]
lad=[]
for s in [3e-3,1e-3,3e-4,1e-4,3e-5,1e-5,3e-6,1e-6]:
    gp,o1=A.solve_branch(m,"thr",th+s,j=cell,kappa=kap,dside=1.0,U0=U0,r0=r0,dl=1.0)[:2]
    gm,o2=A.solve_branch(m,"thr",th-s,j=cell,kappa=kap,dside=1.0,U0=U0,r0=r0,dl=1.0)[:2]
    d1=1e-6
    a1,_=A.solve_branch(m,"thr",th+d1,j=cell,kappa=kap,dside=0.0,U0=U0,r0=r0,dl=1.0)[:2]
    b1,_=A.solve_branch(m,"thr",th-d1,j=cell,kappa=kap,dside=0.0,U0=U0,r0=r0,dl=1.0)[:2]
    if not(o1 and o2): continue
    g=(m.Jfun(gp)-m.Jfun(gm))/(2*s); g0=(m.Jfun(a1)-m.Jfun(b1))/(2*d1)
    lad.append(dict(s=s,g_plus=g,g_minus=g0,diff=g-g0,
                    err=abs((g-g0)-x["diff_asm"])/abs(x["diff_asm"])))
print("\nstep-size ladder (independent path, theta-FD):")
for z in lad: print(f"  s={z['s']:.0e} g+={z['g_plus']:+.10e} g-={z['g_minus']:+.10e} dg={z['diff']:+.10e} rel diff={z['err']:.2e}")

json.dump(lad,open("/workspace/d1p/data/audit_ladder.json","w"),indent=1)
