"""Single-core kernel benchmark (run as a separate process with 1 thread)."""
import json
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fvm2d as F
import run_pilot as RP

out = {}
for nx in (64, 128, 256):
    dx = 1.0 / nx
    U0 = RP.ic_riemann3(nx, nx)
    lam = 1.5 * RP.max_speed(U0)
    U = jnp.asarray(U0)
    Rf = jax.jit(lambda q: F.residual(q, dx, dx, lam, "minmod"))
    Rf(U).block_until_ready()
    t = time.perf_counter()
    for _ in range(10):
        Rf(U).block_until_ready()
    t_res = (time.perf_counter() - t) / 10
    F.jac_blocks(U, dx, dx, lam, "minmod")
    F.jac_blocks(U, dx, dx, lam, "vanleer")   # warm up both JIT variants
    t = time.perf_counter()
    F.jac_blocks(U, dx, dx, lam, "minmod")
    t_jac = time.perf_counter() - t
    t = time.perf_counter()
    blk = F.jac_blocks(U, dx, dx, lam, "vanleer")
    t_jac_v = time.perf_counter() - t
    out[nx] = dict(t_res=t_res, t_jac_minmod=t_jac, t_jac_vanleer=t_jac_v,
                   cells=nx * nx)
    print(nx, out[nx], flush=True)
out["nproc_env"] = os.environ.get("OMP_NUM_THREADS", "unset")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "2d_single_core.json"), "w") as fh:
    json.dump(out, fh, indent=1)
