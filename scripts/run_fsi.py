"""Single-entry CLI to run Turek–Hron FSI simulations with classical or learned pressure solvers.

Examples
--------
1. Run FSI2 with PETSc direct LU (reference):
   python scripts/run_fsi.py --case FSI2 --solver petsc_lu --mesh coarse --t-end 2.0

2. Run FSI2 with classical PyAMG-preconditioned CG (warm-started):
   python scripts/run_fsi.py --case FSI2 --solver amg_cg --mesh coarse --t-end 2.0 --rtol 1e-7

3. Run FSI2 with our trained Hierarchical GNN (M1) accelerating Flexible CG (Level 3):
   python scripts/run_fsi.py --case FSI2 --solver m1_fcg --mesh coarse \\
       --resume-ckpt results/fsi2_coarse_t12p5_state.npz --t-end 13.0 --rtol 1e-6

4. Run FSI2 with trained GINO + mesh refinement (M2) as a one-shot warm start to CG:
   python scripts/run_fsi.py --case FSI2 --solver m2_warmstart_cg --mesh coarse \\
       --resume-ckpt results/fsi2_coarse_t12p5_state.npz --t-end 13.0 --rtol 1e-7
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fsilp.baselines.solvers import amg_cg_solve, cg_solve, ic_cg_solve
from fsilp.common.benchmark import load_benchmark, periodic_stats
from fsilp.common.config import load_config
from fsilp.fsi_solver.fsi import PartitionedFSISolver
from fsilp.fsi_solver.meshes import build_turek_hron_meshes
from fsilp.models.guarantee import LearnedPressureSolver
from fsilp.train.trainer import build_model

MESH_PRESETS = {
    "coarse": (0.011, 0.018, 0.075),
    "medium": (0.0085, 0.014, 0.060),
    "fine": (0.0055, 0.009, 0.038),
}

SOLVER_CHOICES = [
    # Classical PETSc backends
    "petsc_lu",
    "petsc_hypre",
    "petsc_gamg",
    "petsc_icc",
    # Classical Python/SciPy/PyAMG iterative baselines
    "cg",
    "cg_warm",
    "ic_cg",
    "amg_cg",
    # Learned-accelerated iterative solvers (Guarantee Level 3 & Warm-Start CG)
    "m0_fcg",
    "m1_fcg",
    "m2_fcg",
    "m1_warmstart_cg",
    "m2_warmstart_cg",
    # Learned standalone / smoothed (Guarantee Levels 1 & 2, experimental)
    "m0_ssor",
    "m1_ssor",
    "m2_ssor",
    "m1_standalone",
    "m2_standalone",
]

DEFAULT_CKPTS = {
    "m0": "results/checkpoints/m0_ff_best.pt",
    "m1": "results/checkpoints/m1_hier_best.pt",
    "m2": "results/checkpoints/m2_gino_rf_best.pt",
}


def build_pressure_solver(
    solver_name: str,
    rtol: float,
    checkpoint: str | None,
    hybrid_smooth: int,
    k_smooth: int,
    gino_grid: tuple[int, int],
    device: str,
) -> tuple[str, object | None]:
    """Return (petsc_backend, pressure_solver_fn) for the requested CLI solver."""
    petsc_map = {
        "petsc_lu": "petsc_lu",
        "petsc_hypre": "petsc_cg_hypre",
        "petsc_gamg": "petsc_cg_gamg",
        "petsc_icc": "petsc_cg_icc",
    }
    if solver_name in petsc_map:
        return petsc_map[solver_name], None

    if solver_name == "cg":
        return "petsc_lu", (lambda A, b, _m: cg_solve(A, b, x0=None, rtol=rtol))
    if solver_name == "cg_warm":
        return "petsc_lu", (lambda A, b, m: cg_solve(A, b, x0=m.get("phi_prev"), rtol=rtol))
    if solver_name == "ic_cg":
        return "petsc_lu", (lambda A, b, _m: ic_cg_solve(A, b, x0=None, rtol=rtol))
    if solver_name == "amg_cg":
        return "petsc_lu", (lambda A, b, m: amg_cg_solve(A, b, x0=m.get("phi_prev"), rtol=rtol))

    # Learned solver modes
    prefix = solver_name.split("_", 1)[0]
    ckpt_path = Path(checkpoint if checkpoint else DEFAULT_CKPTS[prefix])
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. Pass --checkpoint <path> or run scripts/train.py first."
        )
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model, mtype = build_model(payload["model_cfg"])
    model.load_state_dict(payload["state_dict"])
    model.eval()

    if solver_name.endswith("_fcg"):
        lsolver = LearnedPressureSolver(
            model,
            mtype,
            level="fcg_precond",
            fcg_rtol=rtol,
            fcg_max_iter=80,
            fcg_hybrid_smooth=hybrid_smooth,
            use_warm_start=True,
            gino_grid=gino_grid,
            device=device,
        )
    elif solver_name.endswith("_warmstart_cg"):
        lsolver = LearnedPressureSolver(
            model,
            mtype,
            level="warmstart_cg",
            fcg_rtol=rtol,
            fcg_max_iter=1500,
            gino_grid=gino_grid,
            device=device,
        )
    elif solver_name.endswith("_ssor"):
        lsolver = LearnedPressureSolver(
            model,
            mtype,
            level="smoother_k",
            smoother="ssor",
            k_smooth=k_smooth,
            gino_grid=gino_grid,
            device=device,
        )
    elif solver_name.endswith("_standalone"):
        lsolver = LearnedPressureSolver(
            model,
            mtype,
            level="standalone",
            gino_grid=gino_grid,
            device=device,
        )
    else:
        raise ValueError(f"Unsupported solver: {solver_name!r}")

    return "petsc_lu", lsolver


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run 2D Turek–Hron FSI simulation with a classical or learned pressure solver."
    )
    ap.add_argument("--case", choices=["FSI1", "FSI2", "FSI3"], default="FSI2")
    ap.add_argument("--solver", choices=SOLVER_CHOICES, default="petsc_lu")
    ap.add_argument("--mesh", choices=list(MESH_PRESETS.keys()), default="coarse")
    ap.add_argument("--h-flag", type=float, default=None)
    ap.add_argument("--h-cyl", type=float, default=None)
    ap.add_argument("--h-far", type=float, default=None)
    ap.add_argument("--dt", type=float, default=None, help="Time step (default: 0.02 FSI1, 0.004 FSI2)")
    ap.add_argument("--t-end", type=float, default=2.0)
    ap.add_argument("--t-stats-start", type=float, default=None)
    ap.add_argument("--rtol", type=float, default=1e-7, help="Relative residual tolerance for iterative/FCG")
    ap.add_argument("--checkpoint", type=str, default=None, help="Path to trained model .pt checkpoint")
    ap.add_argument("--hybrid-smooth", type=int, default=5, help="SSOR sweeps per FCG iteration (HINTS)")
    ap.add_argument("--k-smooth", type=int, default=3, help="SSOR sweeps for Level 2 (*_ssor) modes")
    ap.add_argument("--resume-ckpt", type=str, default=None, help="Optional FSI state .npz checkpoint")
    ap.add_argument("--save-state", type=str, default=None, help="Optional output path for final FSI state")
    ap.add_argument("--save-history", type=str, default=None, help="Optional .npz path for time series")
    ap.add_argument("--out-json", type=str, default=None, help="Optional .json summary output path")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    torch.set_num_threads(1)
    bench = load_benchmark()
    case_p = bench["cases"][args.case]
    exp_cfg = load_config("configs/experiments.yaml")
    gino_grid = tuple(exp_cfg["training"]["gino_grid"])

    hf, hc, hfar = MESH_PRESETS[args.mesh]
    hf = args.h_flag if args.h_flag is not None else hf
    hc = args.h_cyl if args.h_cyl is not None else hc
    hfar = args.h_far if args.h_far is not None else hfar
    dt = args.dt if args.dt is not None else (0.02 if args.case == "FSI1" else 0.004)

    backend, psolver_fn = build_pressure_solver(
        solver_name=args.solver,
        rtol=args.rtol,
        checkpoint=args.checkpoint,
        hybrid_smooth=args.hybrid_smooth,
        k_smooth=args.k_smooth,
        gino_grid=gino_grid,
        device=args.device,
    )

    coupled = build_turek_hron_meshes(h_flag=hf, h_cyl=hc, h_far=hfar)
    fsi = PartitionedFSISolver(
        coupled,
        rho_f=case_p["rho_f"],
        nu_f=case_p["nu_f"],
        rho_s=case_p["rho_s"],
        mu_s=case_p["mu_s"],
        nu_s=case_p["nu_s"],
        Ubar=case_p["Ubar"],
        dt=dt,
        ramp_time=2.0,
        coupling_method="iqn_ils",
        omega_init=0.25,
        q_reuse=2,
        coupling_rtol=1e-5,
        coupling_atol=1e-8,
        pressure_backend=backend,
        pressure_rtol=args.rtol,
        pressure_solver_fn=psolver_fn,
    )

    t_start = 0.0
    if args.resume_ckpt:
        t_start = fsi.load_state(args.resume_ckpt)
        print(f"Resumed {args.case} from {args.resume_ckpt} at t={t_start:.3f}s", flush=True)

    print(
        f"Running {args.case} | solver={args.solver} | mesh={args.mesh} "
        f"(Np={fsi.fluid.Q.dofmap.index_map.size_local}) | dt={dt} | t=[{t_start:.3f}, {args.t_end:.3f}]",
        flush=True,
    )

    t0 = time.perf_counter()
    hist = fsi.run(t_end=args.t_end, t_start=t_start, log_every=args.log_every, diag_every=25)
    wall = time.perf_counter() - t0

    if args.save_state:
        Path(args.save_state).parent.mkdir(parents=True, exist_ok=True)
        fsi.save_state(args.save_state, args.t_end)

    arr = hist.to_arrays()
    if args.save_history:
        Path(args.save_history).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_history, **arr)

    ts = hist.timing_summary()
    summary: dict = {
        "case": args.case,
        "solver": args.solver,
        "mesh": args.mesh,
        "n_p_dofs": fsi.fluid.Q.dofmap.index_map.size_local,
        "dt": dt,
        "t_start": t_start,
        "t_end": float(arr["t"][-1]) if arr["t"].size else t_start,
        "wall_s": wall,
        "final_ux_mm": float(arr["ux"][-1] * 1e3) if arr["ux"].size else 0.0,
        "final_uy_mm": float(arr["uy"][-1] * 1e3) if arr["uy"].size else 0.0,
        "final_drag": float(arr["drag"][-1]) if arr["drag"].size else 0.0,
        "final_lift": float(arr["lift"][-1]) if arr["lift"].size else 0.0,
        "max_abs_uy_mm": float(np.max(np.abs(arr["uy"])) * 1e3) if arr["uy"].size else 0.0,
        "mean_div_l2": float(np.mean(arr["div_l2"])) if arr["div_l2"].size else 0.0,
        "timing": ts,
    }

    if args.t_stats_start is not None:
        per = {}
        for q in ("ux", "uy", "drag", "lift"):
            try:
                st = periodic_stats(arr["t"], arr[q], t_start=args.t_stats_start)
                per[q] = {
                    "mean": st.mean,
                    "amplitude": st.amplitude,
                    "freq_period": st.freq_period,
                    "n_periods": st.n_periods,
                }
            except ValueError as exc:
                per[q] = {"error": str(exc)}
        summary["periodic"] = per

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))

    print(
        f"DONE | wall={wall:.2f}s | avg_sub={ts['avg_subiters']:.2f} | "
        f"avg_p_it={ts['avg_pressure_iters']:.1f} | max_p_res={ts['max_pressure_rel_res']:.2e} | "
        f"p_share={ts['pressure_fraction_of_total'] * 100:.1f}% | max|uy|={summary['max_abs_uy_mm']:.2f}mm",
        flush=True,
    )


if __name__ == "__main__":
    main()
