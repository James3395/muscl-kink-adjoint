import numpy as np, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0,"/workspace/d1p/code")
from d1p_fv import Problem, Limiter, solve_steady
prb=Problem(64,stretch=0.5); lim=Limiter("thr",r0=0.6,delta=1.0)
U,ok,_,_=solve_steady(prb,lim,0.0)
r=prb.r_ratio(U); phi=lim.phi(r); dphi=lim.dphi(r)
rng=np.random.default_rng(1); v=rng.normal(size=prb.N)
w0,w1,w2,c=prb.grad_r_all(U)
idx=np.arange(prb.N); im=(idx-1)%prb.N; ip=(idx+1)%prb.N
# w_i . v
wv = w0*v[im] + w1*v[idx] + w2*v[ip]
t=1e-7
rt=prb.r_ratio(U+t*v)
fd_phi=(lim.phi(rt)-phi)/t
pred=dphi*wv
err=np.abs(fd_phi-pred)
print("max|fd-dphi*wv|", err.max(), " at", err.argmax())
print("r[argmax]", r[err.argmax()], "dphi", dphi[err.argmax()], "fd", fd_phi[err.argmax()], "pred", pred[err.argmax()])
print("active cells:", np.sum(dphi!=0), " r band:", r.min(), r.max())
# per-cell comparison (12 largest errors)

o=np.argsort(-err)[:8]
for i in o:
    print(f"  i={i} r={r[i]:.6f} phi={phi[i]:.4f} dphi={dphi[i]:.1f} wv={wv[i]:+.5f} fd={fd_phi[i]:+.5f} pred={pred[i]:+.5f}")
