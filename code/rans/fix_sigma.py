import json, numpy as np, jax, jax.numpy as jnp, scipy.sparse as sp, scipy.sparse.linalg as spla
import fvm2d as F, e1
jax.config.update("jax_enable_x64", True)
nx=ny=256; lim="minmod"
d=json.load(open("e1out/e1_256_minmod_analysis.json"))
U=np.load("e1out/e1_256_minmod_state.npz")["U"]
bc=dict(left=jnp.asarray(e1.inlet_state(nx,d0=0.45)), right=None)
lam=d["solve"]["lam"]
A=F.blocks_to_csr_np(F.jac_blocks_np(jnp.asarray(U),1.0/nx,1.0/nx,lam,lim,bc),nx,ny).tocsr()
print("nnz",A.nnz,"mem MB",A.data.nbytes/1e6)
lu=spla.splu(A.tocsc()); luT=spla.splu(A.T.tocsc())
n=A.shape[0]; rng=np.random.default_rng(0); y=rng.standard_normal(n); y/=np.linalg.norm(y)
ny_=1.0
for k in range(40):
    z=luT.solve(lu.solve(y)); ny_=np.linalg.norm(z)
    if not np.isfinite(ny_) or ny_==0: break
    y=z/ny_
smin=1.0/np.sqrt(ny_)
d["A"].update(smin=float(smin), cond2=float(d["A"]["smax"]/smin), method="ATA inverse iteration (2 LU)")
json.dump(d, open("e1out/e1_256_minmod_analysis.json","w"), indent=1, default=float)
print("smin",smin,"cond",d["A"]["smax"]/smin)
