"""A-priori evaluation suite for classical and learned pressure solvers.

Computes:
  - Relative residual, energy-norm error, volume-weighted L2 error
  - Error per eigenmode band (low / mid / high) via dense eigendecomposition on small meshes (H1, H2)
  - Near-wall vs bulk error split by wall distance (H2)
  - Depth vs graph diameter sweep (H1)
  - Transfer evaluation on held-out parameters and held-out mesh resolution
  - Honest end-to-end cost (graph/hierarchy setup + inference + smoothing/Krylov) vs best classical baseline
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from fsilp.baselines.solvers import benchmark_classical_baselines
from fsilp.data.dataset import PressureSnapshot
from fsilp.graphs.features import compute_wall_distance
from fsilp.models.guarantee import LearnedPressureSolver


def error_metrics(
    A: sp.csr_matrix,
    b: np.ndarray,
    phi_pred: np.ndarray,
    phi_ref: np.ndarray,
    volumes: np.ndarray,
    coords: np.ndarray,
    bc_tags: np.ndarray,
    wall_thresh: float = 0.03,
) -> dict[str, float]:
    """Compute residual, energy-norm, L2, and near-wall vs bulk relative errors."""
    bn = max(float(np.linalg.norm(b)), 1e-30)
    rel_res = float(np.linalg.norm(A @ phi_pred - b) / bn)
    diff = phi_pred - phi_ref
    v = np.maximum(volumes, 1e-18)

    l2_err = float(np.sqrt(np.sum(v * diff**2) / max(float(np.sum(v * phi_ref**2)), 1e-30)))
    en_err = float(np.sqrt(max(float(diff @ (A @ diff)), 0.0) / max(float(phi_ref @ (A @ phi_ref)), 1e-30)))

    wd = compute_wall_distance(coords, bc_tags)
    near = wd <= wall_thresh
    bulk = ~near

    def _sub_l2(mask: np.ndarray) -> float:
        if not np.any(mask):
            return 0.0
        return float(
            np.sqrt(
                np.sum(v[mask] * diff[mask] ** 2) / max(float(np.sum(v[mask] * phi_ref[mask] ** 2)), 1e-30)
            )
        )

    return {
        "rel_res": rel_res,
        "energy_err": en_err,
        "l2_err": l2_err,
        "near_wall_l2_err": _sub_l2(near),
        "bulk_l2_err": _sub_l2(bulk),
        "near_to_bulk_ratio": _sub_l2(near) / max(_sub_l2(bulk), 1e-30),
    }


def spectral_band_errors(
    A: sp.csr_matrix,
    phi_pred: np.ndarray,
    phi_ref: np.ndarray,
    dirichlet_dofs: np.ndarray,
) -> dict[str, float]:
    """Decompose error e = phi_pred - phi_ref into low / mid / high eigenmodes of A.

    Uses dense eigendecomposition on active (non-Dirichlet) DOFs; intended for small meshes
    (N <= 1500) to directly test H1 (GNN receptive field) and H2 (GINO low-pass behavior).
    """
    n = A.shape[0]
    active = np.ones(n, dtype=bool)
    if dirichlet_dofs is not None and len(dirichlet_dofs) > 0:
        active[dirichlet_dofs] = False
    idx = np.where(active)[0]
    A_int = A[idx][:, idx].toarray()
    eigvals, Q = sla.eigh(A_int)

    e_int = (phi_pred - phi_ref)[idx]
    ref_int = phi_ref[idx]
    c_err = Q.T @ e_int
    c_ref = Q.T @ ref_int

    m = eigvals.size
    # Split spectrum into lowest 10% (low-freq global modes), 10-50% (mid), top 50% (high-freq)
    k_lo = max(1, int(0.10 * m))
    k_mid = max(k_lo + 1, int(0.50 * m))

    def _band_rel(sl: slice) -> float:
        num = float(np.sum(c_err[sl] ** 2))
        den = max(float(np.sum(c_ref[sl] ** 2)), 1e-30)
        return float(np.sqrt(num / den))

    def _band_energy_share(sl: slice) -> float:
        total = max(float(np.sum(eigvals * c_err**2)), 1e-30)
        return float(np.sum(eigvals[sl] * c_err[sl] ** 2) / total)

    return {
        "n_active": int(m),
        "cond_number": float(eigvals[-1] / max(eigvals[0], 1e-30)),
        "low_freq_rel_err": _band_rel(slice(0, k_lo)),
        "mid_freq_rel_err": _band_rel(slice(k_lo, k_mid)),
        "high_freq_rel_err": _band_rel(slice(k_mid, m)),
        "low_freq_err_energy_share": _band_energy_share(slice(0, k_lo)),
        "high_freq_err_energy_share": _band_energy_share(slice(k_mid, m)),
    }


def evaluate_solver_on_snapshots(
    solver: LearnedPressureSolver,
    snaps: list[PressureSnapshot],
    compute_spectra: bool = False,
) -> dict:
    """Evaluate a learned solver (at any guarantee level) across a list of snapshots."""
    metrics_list, times_setup, times_solve, times_total, iters_list = [], [], [], [], []
    spec_list = []

    for i, sn in enumerate(snaps):
        meta = {
            "coords": sn.coords,
            "volumes": sn.volumes,
            "bc_tags": sn.bc_tags,
            "dirichlet_dofs": sn.dirichlet_dofs,
            "phi_prev": sn.phi_prev,
        }
        phi_pred, info = solver(sn.A, sn.b, meta)
        m = error_metrics(sn.A, sn.b, phi_pred, sn.phi, sn.volumes, sn.coords, sn.bc_tags)
        metrics_list.append(m)
        times_setup.append(info["t_setup"])
        times_solve.append(info["t_solve"])
        times_total.append(info["t_total"])
        iters_list.append(info["iters"])
        if compute_spectra and sn.A.shape[0] <= 1500 and i < 5:
            spec_list.append(spectral_band_errors(sn.A, phi_pred, sn.phi, sn.dirichlet_dofs))

    def _agg(key: str) -> float:
        return float(np.median([m[key] for m in metrics_list]))

    out = {
        "n_snaps": len(snaps),
        "median_rel_res": _agg("rel_res"),
        "median_energy_err": _agg("energy_err"),
        "median_l2_err": _agg("l2_err"),
        "median_near_wall_l2_err": _agg("near_wall_l2_err"),
        "median_bulk_l2_err": _agg("bulk_l2_err"),
        "median_near_to_bulk_ratio": _agg("near_to_bulk_ratio"),
        "median_iters": float(np.median(iters_list)),
        "median_t_setup_ms": 1e3 * float(np.median(times_setup)),
        "median_t_solve_ms": 1e3 * float(np.median(times_solve)),
        "median_t_total_ms": 1e3 * float(np.median(times_total)),
    }
    if spec_list:
        out["spectral"] = {k: float(np.mean([s[k] for s in spec_list])) for k in spec_list[0].keys()}
    return out


def evaluate_baselines_on_snapshots(snaps: list[PressureSnapshot], rtol: float = 1e-8) -> dict[str, dict]:
    """Aggregate classical baseline timings and iterations across snapshots."""
    per_method: dict[str, list[dict]] = {}
    for sn in snaps:
        res = benchmark_classical_baselines(sn.A, sn.b, phi_prev=sn.phi_prev, rtol=rtol)
        for name, info in res.items():
            per_method.setdefault(name, []).append(info)

    summary = {}
    for name, rows in per_method.items():
        summary[name] = {
            "median_iters": float(np.median([r["iters"] for r in rows])),
            "median_rel_res": float(np.median([r["rel_res"] for r in rows])),
            "median_t_setup_ms": 1e3 * float(np.median([r["t_setup"] for r in rows])),
            "median_t_solve_ms": 1e3 * float(np.median([r["t_solve"] for r in rows])),
            "median_t_total_ms": 1e3 * float(np.median([r["t_total"] for r in rows])),
        }
    return summary
