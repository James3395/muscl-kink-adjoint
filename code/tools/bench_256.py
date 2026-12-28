"""One real 256^2 data point: Jacobian assembly + sparse LU + one Newton solve."""
import json
import os
import resource
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fvm2d as F
import run_pilot as RP


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


out = {}
for lim in ("minmod", "vanleer"):
    nx = 256
    dx = 1.0 / nx
    U0 = RP.ic_riemann3(nx, nx)
    lam = 1.2 * RP.max_speed(U0)
    U = jnp.asarray(U0)
    Rf = jax.jit(lambda q, lm: F.residual(q, dx, dx, lm, lim))
    Rf(U, lam).block_until_ready()
    dt_exp = 0.25 * (1.0 / nx) / (2.0 * lam)
    t0 = time.perf_counter()
    for _ in range(int(0.02 / dt_exp)):
        k1 = Rf(U, lam)
        k2 = Rf(U + dt_exp * k1, lam)
        k3 = Rf(U + 0.25 * dt_exp * (k1 + k2), lam)
        U = U + dt_exp / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3)
    jax.block_until_ready(U)
    t_exp = time.perf_counter() - t0
    dt = 0.3 * (1.0 / nx) / (2.0 * 1.98)
    t = time.perf_counter()
    blk = F.jac_blocks(U, dx, dx, lam, lim)
    t_jac = time.perf_counter() - t
    t = time.perf_counter()
    A = F.blocks_to_csr(blk, nx, nx)
    t_csr = time.perf_counter() - t
    M = (A + sp.identity(A.shape[0], format="csr") / dt).tocsc()
    t = time.perf_counter()
    lu = spla.splu(M)
    t_lu = time.perf_counter() - t
    Fv = np.asarray(Rf(U, lam)).reshape(-1)
    t = time.perf_counter()
    x = lu.solve(-Fv)
    t_solve = time.perf_counter() - t
    out[lim] = dict(nx=nx, cells=nx * nx, nnz=int(A.nnz), fill=int(lu.nnz),
                    t_exp=t_exp, t_jac=t_jac, t_csr=t_csr, t_lu=t_lu, t_solve=t_solve,
                    mem_mb=peak_mb())
    print(lim, out[lim], flush=True)
    del blk, A, M, lu

json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "2d_256.json"), "w"), indent=1)
