"""In-loop FSI2 evaluation across guarantee levels and controlled error-injection study.

Tests:
  1. Guarantee ladder in-loop inside the partitioned ALE FSI2 solver:
     - Reference direct solve
     - Level 1: standalone neural prediction
     - Level 2: neural + k SSOR/Jacobi sweeps
     - Level 3: neural-preconditioned Flexible CG (to reference tolerance)
  2. Hypothesis H4 explicit test: inject controlled relative pressure errors epsilon into the
     exact pressure correction phi* (both low-frequency interface-coherent bias and high-frequency
     unbiased perturbations) and quantify amplification/drift in tip displacement amplitude,
     frequency, drag/lift, divergence norm, and coupling sub-iterations.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from fsilp.baselines.solvers import direct_spsolve
from fsilp.common.benchmark import periodic_stats
from fsilp.fsi_solver.fluid import PressureSolverFn
from fsilp.fsi_solver.fsi import PartitionedFSISolver
from fsilp.fsi_solver.meshes import CoupledMeshes


def make_controlled_error_solver(
    epsilon: float,
    mode: str = "interface_biased",
    seed: int = 0,
) -> PressureSolverFn:
    """Exact direct pressure solver + controlled relative perturbation epsilon (tests H4).

    Modes:
      - ``interface_biased``: smooth low-frequency perturbation aligned with y-gradient near
        the elastic beam (simulates systematic spectral/near-wall pressure bias).
      - ``random_hf``: zero-mean i.i.d. nodal noise (high-frequency unbiased error).
    """
    rng = np.random.default_rng(seed)

    def _solver(A: sp.csr_matrix, b: np.ndarray, meta: dict) -> tuple[np.ndarray, dict]:
        phi_exact, info = direct_spsolve(A, b)
        if epsilon == 0.0:
            return phi_exact, info

        coords = meta["coords"]
        dir_dofs = meta.get("dirichlet_dofs", np.array([], dtype=np.int32))
        if mode == "interface_biased":
            # Smooth asymmetric pressure bias localized around the beam x in [0.2, 0.7]
            x, y = coords[:, 0], coords[:, 1]
            env = np.exp(-(((x - 0.45) / 0.25) ** 2)) * np.sin(np.pi * y / 0.41)
            # Sign correlated with instantaneous beam velocity / pressure sign
            sgn = 1.0 if np.dot(env, phi_exact) >= 0.0 else -1.0
            eta = sgn * env
        elif mode == "random_hf":
            eta = rng.standard_normal(phi_exact.shape[0])
        else:
            raise ValueError(f"Unknown perturbation mode: {mode!r}")

        if len(dir_dofs) > 0:
            eta[dir_dofs] = 0.0
        eta_norm = max(float(np.linalg.norm(eta)), 1e-30)
        phi_norm = float(np.linalg.norm(phi_exact))
        phi_pert = phi_exact + epsilon * phi_norm * (eta / eta_norm)
        info["method"] = f"direct_plus_{mode}_eps{epsilon:.0e}"
        return phi_pert, info

    return _solver


def summarize_inloop_run(
    hist_arr: dict[str, np.ndarray],
    ref_arr: dict[str, np.ndarray] | None = None,
    t_stats_start: float = 6.0,
) -> dict:
    """Compute coupled FSI2 quantities, phase drift, energy balance, and divergence metrics."""
    out: dict = {
        "t_final": float(hist_arr["t"][-1]) if hist_arr["t"].size else 0.0,
        "stable": bool(np.all(np.isfinite(hist_arr["uy"])) and np.max(np.abs(hist_arr["uy"])) < 0.25),
        "max_uy": float(np.max(np.abs(hist_arr["uy"]))) if hist_arr["uy"].size else 0.0,
        "mean_subiters": float(np.mean(hist_arr["subiters"])) if hist_arr["subiters"].size else 0.0,
        "max_div_l2": float(np.max(hist_arr["div_l2"])) if hist_arr["div_l2"].size else 0.0,
        "mean_div_l2": float(np.mean(hist_arr["div_l2"])) if hist_arr["div_l2"].size else 0.0,
        "mean_ke_fluid": float(np.mean(hist_arr["ke_fluid"])) if hist_arr["ke_fluid"].size else 0.0,
        "mean_e_solid": float(np.mean(hist_arr["ke_solid"] + hist_arr["se_solid"]))
        if hist_arr["se_solid"].size
        else 0.0,
    }

    q_stats = {}
    for q in ("ux", "uy", "drag", "lift"):
        try:
            st = periodic_stats(hist_arr["t"], hist_arr[q], t_start=t_stats_start)
            q_stats[q] = {
                "mean": st.mean,
                "amplitude": st.amplitude,
                "freq_period": st.freq_period,
                "freq_fft": st.freq_fft,
                "n_periods": st.n_periods,
            }
        except ValueError as exc:
            q_stats[q] = {"error": str(exc)}
    out["periodic"] = q_stats

    if ref_arr is not None and hist_arr["t"].size == ref_arr["t"].size:
        m = hist_arr["t"] >= t_stats_start
        if np.any(m):
            uy_ref = ref_arr["uy"][m]
            uy_run = hist_arr["uy"][m]
            out["uy_traj_rel_l2"] = float(
                np.linalg.norm(uy_run - uy_ref) / max(float(np.linalg.norm(uy_ref)), 1e-30)
            )
            # Cross-correlation lag -> phase drift in radians (using uy frequency)
            u0 = uy_ref - np.mean(uy_ref)
            u1 = uy_run - np.mean(uy_run)
            corr = np.correlate(u1, u0, mode="full")
            lag_steps = int(np.argmax(corr) - (u0.size - 1))
            dt = float(hist_arr["t"][1] - hist_arr["t"][0]) if hist_arr["t"].size > 1 else 0.0
            out["phase_lag_s"] = lag_steps * dt
    return out


def run_inloop_case(
    meshes: CoupledMeshes,
    case_params: dict,
    dt: float,
    t_end: float,
    t_stats_start: float,
    pressure_solver_fn: PressureSolverFn | None,
    ref_arr: dict[str, np.ndarray] | None = None,
    label: str = "run",
    resume_ckpt: str | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Run one coupled FSI simulation with a supplied pressure solver, catching blow-ups."""
    # Reset fluid mesh to reference coordinates before starting!
    t0 = time.perf_counter()
    fsi = PartitionedFSISolver(
        meshes,
        rho_f=case_params["rho_f"],
        nu_f=case_params["nu_f"],
        rho_s=case_params["rho_s"],
        mu_s=case_params["mu_s"],
        nu_s=case_params["nu_s"],
        Ubar=case_params["Ubar"],
        dt=dt,
        ramp_time=2.0,
        coupling_method="iqn_ils",
        omega_init=0.25,
        q_reuse=2,
        coupling_rtol=1e-5,
        coupling_atol=1e-8,
        pressure_solver_fn=pressure_solver_fn,
    )
    fsi.mover.reset_mesh()
    t_start = 0.0
    if resume_ckpt is not None:
        t_start = fsi.load_state(resume_ckpt)
    crashed = False
    crash_reason = ""
    try:
        hist = fsi.run(t_end=t_end, t_start=t_start, log_every=0, diag_every=20)
    except Exception as exc:
        crashed = True
        crash_reason = str(exc)
        fsi.mover.reset_mesh()
        return {
            "label": label,
            "crashed": True,
            "crash_reason": crash_reason,
            "wall_s": time.perf_counter() - t0,
        }, {}

    elapsed = time.perf_counter() - t0
    fsi.mover.reset_mesh()
    arr = hist.to_arrays()
    summary = summarize_inloop_run(arr, ref_arr=ref_arr, t_stats_start=t_stats_start)
    summary["label"] = label
    summary["crashed"] = crashed
    summary["t_start"] = t_start
    summary["wall_s"] = elapsed
    summary["timing"] = hist.timing_summary()
    return summary, arr
