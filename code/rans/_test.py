"""Self-checks for fvm2d.py (run before any pilot measurement)."""
import numpy as np
import jax
import jax.numpy as jnp

import fvm2d as F

rng = np.random.default_rng(0)
nx = ny = 24
dx = dy = 1.0 / nx
lim = "minmod"


def smooth_state(amp=0.1):
    x = (np.arange(nx)[:, None] + 0.5) / nx
    y = (np.arange(ny)[None, :] + 0.5) / ny
    rho = 1.0 + amp * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
    u = amp * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y)
    v = -amp * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    p = 1.0 + amp * np.cos(2 * np.pi * x) * np.sin(2 * np.pi * y)
    U = np.stack([rho, rho * u, rho * v, p / (F.GAMMA - 1) + 0.5 * rho * (u**2 + v**2)], -1)
    return U


# 1. uniform state -> R == 0
U0 = np.tile(np.array([1.0, 0.3, -0.2, 0.6 / (F.GAMMA - 1) + 0.5 * (0.3**2 + 0.2**2)]), (nx, ny, 1))
R0 = F.residual(jnp.asarray(U0), dx, dy, 2.0, lim)
print("[1] uniform residual max =", float(jnp.abs(R0).max()))

# 2. conservation (periodic): sum R == 0 per component
U = smooth_state(0.15)
R = F.residual(jnp.asarray(U), dx, dy, 2.0, lim)
print("[2] sum R =", np.array(jnp.sum(R, axis=(0, 1))))

# 3. colouring Jacobian vs direct jvp
f = lambda u: F.residual(u, dx, dy, 2.0, lim)
blocks = F.jac_blocks(jnp.asarray(U), dx, dy, 2.0, lim)
J = F.blocks_to_csr(blocks, nx, ny)
print("[3] csr shape/nnz =", J.shape, J.nnz, " per row =", J.nnz / (4 * nx * ny))

v = rng.standard_normal((nx, ny, 4))
jv_direct = np.asarray(jax.jvp(f, (jnp.asarray(U),), (jnp.asarray(v),))[1])
jv_csr = (J @ v.reshape(-1, order="C")).reshape(nx, ny, 4)
err = np.abs(jv_direct - jv_csr).max() / np.abs(jv_direct).max()
print("[3] |Jv (colour) - Jv (AD)| / |.| =", err)

# 4. finite-difference directional derivative vs AD  (C^1 region, no kink)
h = 1e-6
Rp = np.asarray(f(jnp.asarray(U + h * v)))
Rm = np.asarray(f(jnp.asarray(U - h * v)))
fd = (Rp - Rm) / (2 * h)
e_fd = np.linalg.norm(fd - jv_direct) / np.linalg.norm(jv_direct)
print("[4] rel err AD vs central FD (h=1e-6) =", e_fd)

# 5. exact r=1 kink state (linear ramp -> a=b): override must not change R,
#    and A+ - A- must be exactly rank one
i = np.arange(nx)[:, None] * np.ones((1, ny))
rho = 1.0 + 0.01 * i
u = np.full((nx, ny), 0.2)
vv = np.full((nx, ny), -0.1)
p = np.full((nx, ny), 1.0)
Uk = np.stack([rho, rho * u, rho * vv, p / (F.GAMMA - 1) + 0.5 * rho * (u**2 + vv**2)], -1)
ae = Uk - np.roll(Uk, 1, axis=0)
be = np.roll(Uk, -1, axis=0) - Uk
print("[5] r range at ramp (comp0):", np.nanmin(ae[..., 0] / be[..., 0]), np.nanmax(ae[..., 0] / be[..., 0]))
mx = np.zeros((nx, ny, 4), bool)
mx[5, 5, 0] = True
ovp = (jnp.asarray(mx), jnp.asarray(mx.astype(float) * 1.0), jnp.zeros((nx, ny, 4)))
ovm = (jnp.asarray(mx), jnp.zeros((nx, ny, 4)), jnp.asarray(mx.astype(float) * 1.0))
rc = F.residual(jnp.asarray(Uk), dx, dy, 2.0, lim)
rp = F.residual(jnp.asarray(Uk), dx, dy, 2.0, lim, ovx=ovp)
rm = F.residual(jnp.asarray(Uk), dx, dy, 2.0, lim, ovx=ovm)
print("[5] |R+ - R| =", float(jnp.abs(rp - rc).max()), " |R- - R| =", float(jnp.abs(rm - rc).max()))

# 6. rank of the kink contribution for one event
Jp = F.blocks_to_csr(F.jac_blocks(jnp.asarray(Uk), dx, dy, 2.0, lim, ovx=ovp), nx, ny)
Jm = F.blocks_to_csr(F.jac_blocks(jnp.asarray(Uk), dx, dy, 2.0, lim, ovx=ovm), nx, ny)
dA = (Jp - Jm).toarray()
s = np.linalg.svd(dA, compute_uv=False)
print("[6] singular values of A+ - A- (one event) > 1e-10*max :",
      int((s > 1e-10 * s[0]).sum()), " top:", s[:4])
Phi = np.asarray(jax.jvp(lambda q: F.residual(q, dx, dy, 2.0, lim),
                         (jnp.asarray(Uk),), (jnp.asarray(mx.astype(float)),))[1])
print("[6] Phi (dR/ds at the event) norm =", np.linalg.norm(Phi))
