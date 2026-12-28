"""Check B: is the unstructured Jacobian wrong, or is the two-sided FD test
invalid on a non-smooth residual?

Three probes on the annulus (orth_bj) at the archived state:

  (1) phi == 1 everywhere (limiter off): the residual is smooth, so a central
      difference must match A v.  If this fails, the assembly is buggy.
  (2) phi = BJ, one-sided differences separately: A v is a *generalised*
      derivative, so it can match the forward or the backward difference but not
      necessarily their average.
  (3) single-cell perturbation: column-by-column comparison on a few cells.

Run: python3 checkB_jac.py
"""
import os
import sys

import numpy as np
import scipy.sparse as sp

import jax
import jax.numpy as jnp

D2 = "/workspace/d1p_2d"
sys.path.insert(0, D2)
sys.path.insert(0, "/workspace/train_loop")
import fvm2d_unstr as F                                        # noqa: E402
import eta_sensitivity as ES                                   # noqa: E402

F.ghosts = ES._GHOSTS0
_ORIG = F._pick_phi


def set_limiter(mode):
    if mode == "none":
        F._pick_phi = lambda lim, bj, g, sm, vl, n: jnp.ones_like(bj)
    else:
        F._pick_phi = _ORIG


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


M, J, U, lam, an = ES.load_e2("orth_bj")[:5]
U = jnp.asarray(U, dtype=jnp.float64)
rng = np.random.default_rng(0)
v = rng.standard_normal(U.size)
v /= np.linalg.norm(v)


def probe(tag, eps=1e-7):
    A = F.jacobian(U, J, lam, "bj")
    A = sp.csr_matrix(A) if not sp.issparse(A) else A.tocsr()
    Av = A @ v
    Rp = np.asarray(F.residual(U + jnp.asarray((eps * v).reshape(U.shape)), J, lam, "bj")).ravel()
    Rm = np.asarray(F.residual(U - jnp.asarray((eps * v).reshape(U.shape)), J, lam, "bj")).ravel()
    R0 = np.asarray(F.residual(U, J, lam, "bj")).ravel()
    fd_c = (Rp - Rm) / (2 * eps)
    fd_f = (Rp - R0) / eps
    fd_b = (R0 - Rm) / eps
    print(f"[{tag}] |Av|={np.linalg.norm(Av):.4e}")
    print(f"   central : rel={rel(Av, fd_c):.3e}  cos={float(Av @ fd_c / np.linalg.norm(Av) / np.linalg.norm(fd_c)):+.6f}")
    print(f"   forward : rel={rel(Av, fd_f):.3e}  cos={float(Av @ fd_f / np.linalg.norm(Av) / np.linalg.norm(fd_f)):+.6f}")
    print(f"   backward: rel={rel(Av, fd_b):.3e}  cos={float(Av @ fd_b / np.linalg.norm(Av) / np.linalg.norm(fd_b)):+.6f}")


set_limiter("none")
probe("phi=1, smooth")
set_limiter("bj")
probe("phi=BJ, archived state")

# (3) single-cell columns
A = F.jacobian(U, J, lam, "bj")
A = sp.csr_matrix(A) if not sp.issparse(A) else A.tocsr()
phi = np.asarray(F.phi_field(U, J, lam, "bj"))
flat = phi.reshape(-1)
n = U.size
order = np.argsort(flat)
cells = {"phi_min": int(order[0]), "phi_med": int(order[n // 2]), "phi_max": int(order[-1])}
eps = 1e-7
print("\n[columns] single-cell perturbation vs Jacobian column (BJ)")
for name, idx in cells.items():
    e = np.zeros(n)
    e[idx] = eps
    Rp = np.asarray(F.residual(U + jnp.asarray(e.reshape(U.shape)), J, lam, "bj")).ravel()
    Rm = np.asarray(F.residual(U - jnp.asarray(e.reshape(U.shape)), J, lam, "bj")).ravel()
    col_fd = (Rp - Rm) / (2 * eps)
    col_A = np.asarray(A[:, idx].todense()).ravel()
    i, c = divmod(idx, 4)
    print(f"  {name:8s} cell {i} comp {c} phi={flat[idx]:.4f} "
          f"|col_A|={np.linalg.norm(col_A):.3e} |col_fd|={np.linalg.norm(col_fd):.3e} "
          f"rel={rel(col_A, col_fd):.3e}")
    nz = np.argsort(-np.abs(col_fd))[:4]
    for q in nz:
        print(f"      row {q // 4:5d} ({q % 4})  A={col_A[q]:+.4e}  fd={col_fd[q]:+.4e}")
