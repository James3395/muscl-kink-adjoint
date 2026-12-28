import sys,numpy as np
sys.path.insert(0,"/workspace/d1p/code"); import audit as A
N,st,th,cell,kap=128,0.5,-0.18372664585050727,110,0.6
m=A.Mesh(N,stretch=st)
def gb(ds,s,U0start):
    Up,o1=A.solve_branch(m,"thr",th+s,j=cell,kappa=kap,dside=ds,U0=U0start,r0=0.6,dl=1.0)[:2]
    Um,o2=A.solve_branch(m,"thr",th-s,j=cell,kappa=kap,dside=ds,U0=U0start,r0=0.6,dl=1.0)[:2]
    return (None if not(o1 and o2) else (m.Jfun(Up)-m.Jfun(Um))/(2*s)),o1,o2,Up,Um
Ubase,ok=A.solve_branch(m,"thr",th,r0=0.6,dl=1.0)[:2]
print("base ok",ok,"J=",m.Jfun(Ubase))
Ufo=A.first_order(m,th)
for tag,start in [("from base",Ubase),("from the first-order solution",Ufo)]:
    g,o1,o2,_,_=gb(1.0,1e-6,start); h1,_,_,_,_=gb(0.0,1e-6,start)
    print(f"  {tag}: g+={g:+.8e} g-={h1:+.8e} Δg={g-h1:+.8e} ok={o1},{o2}")
# continue with the + branch solution and then substitute back
gp,_,_,Up,_=gb(1.0,1e-6,Ubase)
gp2,o1,o2,_,_=gb(1.0,1e-6,Up)
print("  re-solving from the + branch solution: g+=",f"{gp2:+.8e}","ok",o1,o2)

