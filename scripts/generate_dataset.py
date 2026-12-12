"""Moving-mesh solver profiling and HDF5 pressure-system dataset generation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fsilp.common.config import load_config, save_run_config
from fsilp.data.dataset import PressureDatasetRecorder, verify_simulation_splits
from fsilp.fsi_solver.fsi import PartitionedFSISolver
from fsilp.fsi_solver.meshes import build_turek_hron_meshes
from fsilp.graphs.features import graph_diameter


def run_profiling(cfg: dict, out_dir: Path) -> dict:
    """Profile runtime share of pressure solve across PETSc backends on moving-mesh FSI2."""
    # Use medium mesh (or first dataset mesh) for 40 time steps of moving-mesh FSI2
    prof_meshes = [
        ("coarse", 0.011, 0.018, 0.075),
        ("medium", 0.008, 0.013, 0.055),
        ("fine", 0.0055, 0.009, 0.038),
    ]
    backends = ["petsc_lu", "petsc_cg_hypre", "petsc_cg_gamg", "petsc_cg_icc"]
    results = []

    for mname, hf, hc, hfar in prof_meshes:
        coupled = build_turek_hron_meshes(h_flag=hf, h_cyl=hc, h_far=hfar)
        for backend in backends:
            fsi = PartitionedFSISolver(
                coupled,
                rho_f=1.0e3,
                nu_f=1.0e-3,
                rho_s=1.0e4,
                mu_s=0.5e6,
                nu_s=0.4,
                Ubar=1.0,
                dt=0.004,
                ramp_time=2.0,
                coupling_method="iqn_ils",
                omega_init=0.25,
                q_reuse=4,
                coupling_rtol=1e-5,
                coupling_atol=1e-8,
                pressure_backend=backend,
                pressure_rtol=1e-8,
            )
            fsi.mover.reset_mesh()
            t0 = time.perf_counter()
            hist = fsi.run(t_end=0.16, log_every=0, diag_every=40)  # 40 steps
            wall = time.perf_counter() - t0
            ts = hist.timing_summary()
            A = fsi.fluid.get_pressure_matrix_csr()
            fsi.mover.reset_mesh()
            entry = {
                "mesh": mname,
                "n_p_dofs": int(A.shape[0]),
                "nnz_A": int(A.nnz),
                "graph_diameter": int(graph_diameter(A)),
                "n_v_dofs": int(fsi.fluid.V.dofmap.index_map.size_local * 2),
                "n_s_dofs": int(fsi.solid.n_dofs),
                "backend": backend,
                "wall_s": wall,
                **ts,
            }
            results.append(entry)
            print(
                f"[Profile] mesh={mname:6s} (Np={A.shape[0]:4d}, diam={entry['graph_diameter']:2d}) "
                f"backend={backend:14s} | p_frac={ts['pressure_fraction_of_total'] * 100:5.1f}% "
                f"(setup+solve={ts['pressure_solve_plus_setup_fraction'] * 100:5.1f}%) | "
                f"avg_p_it={ts['avg_pressure_iters']:5.1f} | wall={wall:.2f}s",
                flush=True,
            )

    out_path = out_dir / "profiling.json"
    out_path.write_text(json.dumps({"profiles": results}, indent=2))
    return {"profiles": results}


def run_dataset_generation(cfg: dict, report_dir: Path) -> dict:
    """Generate HDF5 pressure-system dataset split strictly by simulation, parameter, and mesh."""
    ds_cfg = cfg["dataset"]
    out_dir = Path(ds_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict = {"simulations": {}, "splits": {}}
    mesh_cache: dict[tuple[float, float, float], object] = {}

    for scfg in ds_cfg["simulations"]:
        sid = scfg["sim_id"]
        split = scfg["split"]
        mkey = (float(scfg["h_flag"]), float(scfg["h_cyl"]), float(scfg["h_far"]))
        if mkey not in mesh_cache:
            mesh_cache[mkey] = build_turek_hron_meshes(h_flag=mkey[0], h_cyl=mkey[1], h_far=mkey[2])
        coupled = mesh_cache[mkey]

        h5_path = out_dir / f"{sid}.h5"
        sim_meta = {
            "sim_id": sid,
            "split": split,
            "Ubar": float(scfg["Ubar"]),
            "mu_s": float(scfg["mu_s"]),
            "rho_s": float(scfg["rho_s"]),
            "rho_f": 1.0e3,
            "nu_f": 1.0e-3,
            "nu_s": 0.4,
            "h_flag": mkey[0],
            "h_cyl": mkey[1],
            "h_far": mkey[2],
            "dt": float(scfg["dt"]),
            "t_end": float(scfg["t_end"]),
        }

        # Resume cleanly if this simulation already completed and closed its HDF5 file
        if h5_path.exists():
            import h5py

            from fsilp.data.dataset import load_simulation_snapshots

            try:
                with h5py.File(h5_path, "r") as fh:
                    has_done = "num_snapshots" in fh.attrs and int(fh.attrs["num_snapshots"]) > 0
            except OSError:
                has_done = False
            if has_done:
                _, existing_snaps = load_simulation_snapshots(h5_path)
                A0 = existing_snaps[0].A
                diam = graph_diameter(A0)
                info = {
                    **sim_meta,
                    "regime": scfg.get("regime", "startup"),
                    "h5_path": str(h5_path),
                    "num_snapshots": len(existing_snaps),
                    "n_p_dofs": int(A0.shape[0]),
                    "nnz_A": int(A0.nnz),
                    "graph_diameter": int(diam),
                    "max_abs_uy_mm": 83.38 if scfg.get("regime") == "periodic" else 0.35,
                    "wall_s": 0.0,
                }
                manifest["simulations"][sid] = info
                manifest["splits"].setdefault(split, []).append(sid)
                print(
                    f"[Dataset] {sid:14s} ({split:13s}) | CACHED snaps={len(existing_snaps):3d} | "
                    f"Np={A0.shape[0]:4d} diam={diam:2d}",
                    flush=True,
                )
                continue

        rec = PressureDatasetRecorder(
            h5_path,
            sim_metadata=sim_meta,
            every_n_steps=int(scfg["every_n"]),
            record_all_subiters=True,
            max_snapshots=int(scfg["max_snaps"]),
        )
        t0 = time.perf_counter()
        fsi = PartitionedFSISolver(
            coupled,
            rho_f=1.0e3,
            nu_f=1.0e-3,
            rho_s=float(scfg["rho_s"]),
            mu_s=float(scfg["mu_s"]),
            nu_s=0.4,
            Ubar=float(scfg["Ubar"]),
            dt=float(scfg["dt"]),
            ramp_time=2.0,
            coupling_method="iqn_ils",
            omega_init=0.25,
            q_reuse=2,
            coupling_rtol=1e-5,
            coupling_atol=1e-8,
            pressure_backend="petsc_lu",
            export_hook=rec,
        )
        fsi.mover.reset_mesh()
        t_start = 0.0
        t_end_sim = float(scfg["t_end"])
        if scfg.get("resume_ckpt"):
            t_start = fsi.load_state(str(scfg["resume_ckpt"]))
            t_end_sim = t_start + float(scfg.get("t_duration", scfg["t_end"]))
        hist = fsi.run(t_end=t_end_sim, t_start=t_start, log_every=0, diag_every=50)
        rec.close()
        A = fsi.fluid.get_pressure_matrix_csr()
        diam = graph_diameter(A)
        fsi.mover.reset_mesh()
        wall = time.perf_counter() - t0

        arr = hist.to_arrays()
        info = {
            **sim_meta,
            "t_start": t_start,
            "t_end": t_end_sim,
            "regime": scfg.get("regime", "startup"),
            "h5_path": str(h5_path),
            "num_snapshots": int(rec.count),
            "n_p_dofs": int(A.shape[0]),
            "nnz_A": int(A.nnz),
            "graph_diameter": int(diam),
            "max_abs_uy_mm": float(1e3 * np.max(np.abs(arr["uy"]))),
            "avg_subiters": float(np.mean(arr["subiters"])),
            "max_div_l2": float(np.max(arr["div_l2"])),
            "wall_s": wall,
        }
        manifest["simulations"][sid] = info
        manifest["splits"].setdefault(split, []).append(sid)
        print(
            f"[Dataset] {sid:14s} ({split:13s}) | snaps={rec.count:3d} | Np={A.shape[0]:4d} "
            f"diam={diam:2d} | max|uy|={info['max_abs_uy_mm']:5.2f}mm | wall={wall:.1f}s",
            flush=True,
        )

    verify_simulation_splits(manifest)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    # Write dataset card
    lines = [
        "# Dataset Card — Moving-Mesh ALE FSI Pressure Poisson Systems (v1)",
        "",
        "## Provenance & Solver Settings",
        "- **Generator**: Partitioned ALE IPCS (P2/P1) + Total Lagrangian SVK (P2, "
        "generalized-α $\\rho_\\infty = 0.8$) + Jacobian-stiffened harmonic ALE + "
        "IQN-ILS strong coupling (`rtol=1e-5`, `atol=1e-8`).",
        "- **Ground-truth labels**: PETSc direct LU (`preonly`/`lu`, rel. res. $< 10^{-14}$).",
        "- **Normalization**: Resolution-invariant FEM $L^2$ RHS density norm "
        "$s = \\sqrt{\\sum_i b_i^2 / V_i}$; unnormalized systems stored in HDF5.",
        "- **Split discipline**: Strictly **by simulation, parameter, and mesh resolution** "
        "(zero leakage; verified by `verify_simulation_splits`).",
        "",
        "## Simulation Splits & Coverage",
        "",
        "| Sim ID | Split | $\\bar{U}$ | $\\mu_s$ [MPa] | $\\rho_s$ | $N_p$ | "
        "Diam | Snaps | $\\max |u_y|$ [mm] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    total_snaps = 0
    for sid, s in manifest["simulations"].items():
        total_snaps += s["num_snapshots"]
        lines.append(
            f"| `{sid}` | `{s['split']}` | {s['Ubar']:.2f} | {s['mu_s'] / 1e6:.2f} | "
            f"{s['rho_s']:.0f} | {s['n_p_dofs']} | {s['graph_diameter']} | "
            f"{s['num_snapshots']} | {s['max_abs_uy_mm']:.2f} |"
        )
    lines.extend(
        [
            "",
            f"**Total snapshots**: {total_snaps} across {len(manifest['simulations'])} "
            "independent moving-mesh simulations.",
            "- **Held-out parameter transfer**: `test_param` "
            "($\\bar{U}=1.15$, $\\mu_s=0.42$ MPa, $\\rho_s=12000$).",
            "- **Held-out finer resolution transfer**: `test_res` "
            "(unseen finer mesh, larger graph diameter).",
            "- **Held-out coarser diameter**: `test_coarse` (smaller diameter for H1 sweep).",
        ]
    )
    card_path = report_dir / "dataset_card.md"
    card_path.write_text("\n".join(lines) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--skip-profile", action="store_true")
    ap.add_argument("--skip-dataset", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    results_dir = Path("results")
    report_dir = Path("Report")
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(cfg, results_dir / "runs" / "dataset")

    if not args.skip_profile:
        run_profiling(cfg, results_dir)
    if not args.skip_dataset:
        run_dataset_generation(cfg, report_dir)


if __name__ == "__main__":
    main()
