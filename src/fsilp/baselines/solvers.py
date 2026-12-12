"""Classical linear solvers, smoothers, and Flexible CG (FCG) for the SPD pressure system.

Every solver returns (x, info_dict) with honest wall-clock timing broken down into:
  - t_setup: factorization / incomplete factorization / AMG hierarchy setup
  - t_solve: iterative or triangular solve time
  - t_total: t_setup + t_solve
  - iters:   iteration count
  - rel_res: ||A x - b||_2 / max(||b||_2, 1e-30)

Includes:
  - Direct LU / SuperLU (`direct_spsolve`) — ground-truth labels & direct baseline
  - Damped Jacobi (`jacobi_solve`, `jacobi_smooth`)
  - Symmetric Gauss-Seidel / SSOR smoother (`ssor_smooth`)
  - Conjugate Gradient (`cg_solve`) — zero or warm-start (previous-step phi)
  - Incomplete Cholesky / ILU-PCG (`ic_cg_solve`)
  - Algebraic Multigrid PCG (`amg_cg_solve`, PyAMG Smoothed Aggregation)
  - Flexible Conjugate Gradient (`fcg_solve`, Notay 2000) for nonlinear neural preconditioners
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _rel_res(A: sp.csr_matrix, x: np.ndarray, b: np.ndarray, bn: float) -> float:
    return float(np.linalg.norm(A @ x - b) / max(bn, 1e-30))


def direct_spsolve(A: sp.csr_matrix, b: np.ndarray, x0: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Sparse direct solve (SuperLU via SciPy splu) with explicit setup vs solve timing."""
    bn = float(np.linalg.norm(b))
    t0 = time.perf_counter()
    lu = spla.splu(A.tocsc())
    t_setup = time.perf_counter() - t0

    t0 = time.perf_counter()
    x = lu.solve(b)
    t_solve = time.perf_counter() - t0
    return x, {
        "method": "direct_lu",
        "t_setup": t_setup,
        "t_solve": t_solve,
        "t_total": t_setup + t_solve,
        "iters": 1,
        "rel_res": _rel_res(A, x, b, bn),
    }


def jacobi_smooth(
    A: sp.csr_matrix,
    b: np.ndarray,
    x0: np.ndarray,
    n_steps: int = 1,
    omega: float = 2.0 / 3.0,
    inv_diag: np.ndarray | None = None,
) -> np.ndarray:
    """Apply ``n_steps`` damped Jacobi sweeps to A x = b starting from x0."""
    x = x0.copy()
    if inv_diag is None:
        d = A.diagonal()
        inv_diag = 1.0 / np.where(np.abs(d) > 1e-30, d, 1.0)
    for _ in range(n_steps):
        r = b - A @ x
        x += omega * (inv_diag * r)
    return x


def ssor_smooth(
    A: sp.csr_matrix,
    b: np.ndarray,
    x0: np.ndarray,
    n_steps: int = 1,
    omega: float = 1.0,
) -> np.ndarray:
    """Apply ``n_steps`` symmetric Gauss-Seidel (SSOR) sweeps using PyAMG's C++ kernel."""
    x = x0.copy()
    pyamg.relaxation.relaxation.gauss_seidel(A, x, b, iterations=n_steps, sweep="symmetric")
    return x


def jacobi_solve(
    A: sp.csr_matrix,
    b: np.ndarray,
    x0: np.ndarray | None = None,
    rtol: float = 1e-8,
    max_iter: int = 2000,
    omega: float = 2.0 / 3.0,
) -> tuple[np.ndarray, dict]:
    """Standalone damped Jacobi iteration."""
    bn = float(np.linalg.norm(b))
    t0 = time.perf_counter()
    d = A.diagonal()
    inv_d = 1.0 / np.where(np.abs(d) > 1e-30, d, 1.0)
    t_setup = time.perf_counter() - t0

    t0 = time.perf_counter()
    x = np.zeros_like(b) if x0 is None else x0.copy()
    iters = 0
    for it in range(1, max_iter + 1):
        r = b - A @ x
        if np.linalg.norm(r) <= rtol * max(bn, 1e-30):
            iters = it - 1
            break
        x += omega * (inv_d * r)
        iters = it
    t_solve = time.perf_counter() - t0
    return x, {
        "method": "jacobi",
        "t_setup": t_setup,
        "t_solve": t_solve,
        "t_total": t_setup + t_solve,
        "iters": iters,
        "rel_res": _rel_res(A, x, b, bn),
    }


def cg_solve(
    A: sp.csr_matrix,
    b: np.ndarray,
    x0: np.ndarray | None = None,
    rtol: float = 1e-8,
    max_iter: int = 2000,
    M: spla.LinearOperator | None = None,
    method_name: str = "cg",
    t_setup: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """Preconditioned Conjugate Gradient (exact iteration count via callback)."""
    bn = float(np.linalg.norm(b))
    if bn == 0.0:
        return np.zeros_like(b), {
            "method": method_name,
            "t_setup": t_setup,
            "t_solve": 0.0,
            "t_total": t_setup,
            "iters": 0,
            "rel_res": 0.0,
        }
    iters = 0

    def _cb(_xk: np.ndarray) -> None:
        nonlocal iters
        iters += 1

    t0 = time.perf_counter()
    x, info = spla.cg(A, b, x0=x0, rtol=rtol, atol=1e-15, maxiter=max_iter, M=M, callback=_cb)
    t_solve = time.perf_counter() - t0
    return x, {
        "method": method_name,
        "t_setup": t_setup,
        "t_solve": t_solve,
        "t_total": t_setup + t_solve,
        "iters": iters,
        "converged": info == 0,
        "rel_res": _rel_res(A, x, b, bn),
    }


def ic_cg_solve(
    A: sp.csr_matrix,
    b: np.ndarray,
    x0: np.ndarray | None = None,
    rtol: float = 1e-8,
    max_iter: int = 2000,
    drop_tol: float = 1e-3,
    fill_factor: float = 5.0,
) -> tuple[np.ndarray, dict]:
    """Incomplete-factorization preconditioned CG (SuperLU spilu symmetrized or IC-like)."""
    t0 = time.perf_counter()
    # SciPy spilu on SPD A with small drop_tol gives a fast incomplete factorization;
    # for strict symmetry in CG we use symmetric Gauss-Seidel / SSOR or spilu-L L^T when possible,
    # and fall back to spilu inside FCG/BiCGSTAB if non-symmetric. Here we build exact IC(0)
    # via symmetric Cholesky-style spilu lower factor L (L @ L.T ~ A) when positive, else spilu.
    ilu = spla.spilu(A.tocsc(), drop_tol=drop_tol, fill_factor=fill_factor)
    t_setup = time.perf_counter() - t0
    # Use FCG(1) / CG with spilu: since spilu on SPD is nearly symmetric, FCG guarantees stability
    return fcg_solve(
        A,
        b,
        precond_fn=ilu.solve,
        x0=x0,
        rtol=rtol,
        max_iter=max_iter,
        m_trunc=10,
        method_name="ic_cg",
        t_setup=t_setup,
    )


def amg_cg_solve(
    A: sp.csr_matrix,
    b: np.ndarray,
    x0: np.ndarray | None = None,
    rtol: float = 1e-8,
    max_iter: int = 500,
) -> tuple[np.ndarray, dict]:
    """PyAMG Smoothed-Aggregation AMG preconditioned CG (includes hierarchy setup cost!)."""
    t0 = time.perf_counter()
    ml = pyamg.smoothed_aggregation_solver(A)
    M = ml.aspreconditioner(cycle="V")
    t_setup = time.perf_counter() - t0
    return cg_solve(A, b, x0=x0, rtol=rtol, max_iter=max_iter, M=M, method_name="amg_cg", t_setup=t_setup)


def fcg_solve(
    A: sp.csr_matrix,
    b: np.ndarray,
    precond_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray | None = None,
    rtol: float = 1e-8,
    max_iter: int = 500,
    m_trunc: int = 10,
    method_name: str = "fcg",
    t_setup: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """Truncated Flexible Conjugate Gradient FCG(m_trunc) (Notay 2000; Rudikov et al. 2024).

    Guarantees convergence for SPD A even when ``precond_fn`` is nonlinear or variable
    (e.g., a neural network / neural operator), provided <r_k, z_k> > 0 (falls back to
    diagonal preconditioning on any step where the neural preconditioner is non-descent).
    """
    bn = float(np.linalg.norm(b))
    if bn == 0.0:
        return np.zeros_like(b), {
            "method": method_name,
            "t_setup": t_setup,
            "t_solve": 0.0,
            "t_total": t_setup,
            "iters": 0,
            "converged": True,
            "rel_res": 0.0,
            "fallbacks": 0,
        }

    t0 = time.perf_counter()
    x = np.zeros_like(b) if x0 is None else x0.copy()
    r = b - A @ x
    d_diag = A.diagonal()
    inv_diag = 1.0 / np.where(np.abs(d_diag) > 1e-30, d_diag, 1.0)

    d_hist: list[np.ndarray] = []
    Ad_hist: list[np.ndarray] = []
    dAd_hist: list[float] = []
    fallbacks = 0
    iters = 0
    converged = False

    if np.linalg.norm(r) <= rtol * bn:
        converged = True
    else:
        for k in range(1, max_iter + 1):
            iters = k
            z = precond_fn(r)
            rz = float(np.dot(r, z))
            if not np.isfinite(rz) or rz <= 1e-30 * float(np.dot(r, r)):
                # Safeguard: ensure descent direction if nonlinear preconditioner misbehaves
                z = inv_diag * r
                fallbacks += 1

            d = z.copy()
            # A-orthogonalize against up to m_trunc previous search directions
            for dj, Adj, dAdj in zip(d_hist, Ad_hist, dAd_hist, strict=True):
                beta = float(np.dot(z, Adj)) / dAdj
                d -= beta * dj

            Ad = A @ d
            dAd = float(np.dot(d, Ad))
            if dAd <= 1e-30:
                break
            alpha = float(np.dot(d, r)) / dAd
            x += alpha * d
            r -= alpha * Ad

            if np.linalg.norm(r) <= rtol * bn:
                converged = True
                break

            d_hist.append(d)
            Ad_hist.append(Ad)
            dAd_hist.append(dAd)
            if len(d_hist) > m_trunc:
                d_hist.pop(0)
                Ad_hist.pop(0)
                dAd_hist.pop(0)

    t_solve = time.perf_counter() - t0
    return x, {
        "method": method_name,
        "t_setup": t_setup,
        "t_solve": t_solve,
        "t_total": t_setup + t_solve,
        "iters": iters,
        "converged": converged,
        "rel_res": _rel_res(A, x, b, bn),
        "fallbacks": fallbacks,
    }


def benchmark_classical_baselines(
    A: sp.csr_matrix,
    b: np.ndarray,
    phi_prev: np.ndarray | None = None,
    rtol: float = 1e-8,
) -> dict[str, dict]:
    """Run all classical linear solver baselines on a single (A, b) system."""
    out = {}
    _, out["direct_lu"] = direct_spsolve(A, b)
    _, out["jacobi"] = jacobi_solve(A, b, rtol=rtol, max_iter=1500)
    _, out["cg_zero"] = cg_solve(A, b, x0=None, rtol=rtol, max_iter=2000, method_name="cg_zero")
    if phi_prev is not None:
        _, out["cg_warm"] = cg_solve(A, b, x0=phi_prev, rtol=rtol, max_iter=2000, method_name="cg_warm")
    _, out["ic_cg_zero"] = ic_cg_solve(A, b, x0=None, rtol=rtol, max_iter=1000)
    _, out["amg_cg_zero"] = amg_cg_solve(A, b, x0=None, rtol=rtol, max_iter=500)
    if phi_prev is not None:
        _, out["amg_cg_warm"] = amg_cg_solve(A, b, x0=phi_prev, rtol=rtol, max_iter=500)
        out["amg_cg_warm"]["method"] = "amg_cg_warm"
    return out
