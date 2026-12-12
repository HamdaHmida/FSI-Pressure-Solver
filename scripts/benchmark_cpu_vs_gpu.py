"""Comprehensive CPU vs. GPU benchmark of classical and learned pressure solvers.

Compares all available pressure-solver approaches in ``fsilp``:
  - Classical PETSc backends (direct LU, Hypre BoomerAMG-CG, GAMG-CG, ICC-CG)
  - Classical SciPy / PyAMG solvers (SuperLU, CG zero/warm, IC-CG, PyAMG-CG zero/warm)
  - All 5 learned architectures (m0_ff, m0_rec, m1_hier, m2_gino, m2_gino_rf)
    across CPU (1-thread), CPU (4-thread), and GPU (CUDA), and across all
    guarantee levels (pure NN forward, L1 standalone, L2 +3 SSOR, Warm-start CG, L3 FCG),
    plus mesh scaling from coarse (1.2k DOFs) to extra-fine (11.3k DOFs) and training throughput.

Outputs:
  - results/cpu_vs_gpu_benchmark.json
  - assets/cpu_vs_gpu_speedup.png
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from fsilp.baselines.solvers import (
    amg_cg_solve,
    cg_solve,
    direct_spsolve,
    ic_cg_solve,
)
from fsilp.common.config import load_config
from fsilp.data.dataset import PressureDatasetRecorder, load_simulation_snapshots
from fsilp.fsi_solver.fsi import PartitionedFSISolver
from fsilp.fsi_solver.meshes import build_turek_hron_meshes
from fsilp.graphs.features import graph_diameter
from fsilp.models.guarantee import LearnedPressureSolver, prepare_model_batch
from fsilp.models.losses import compute_loss
from fsilp.train.trainer import build_model, train_pressure_model

BENCH_MESHES = [
    ("coarse", 0.011, 0.018, 0.075),
    ("medium", 0.008, 0.013, 0.055),
    ("fine", 0.0055, 0.009, 0.038),
    ("xfine", 0.0033, 0.0055, 0.023),
]


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _energy_and_l2(A, phi_hat: np.ndarray, phi_ref: np.ndarray, volumes: np.ndarray) -> tuple[float, float]:
    err = phi_hat - phi_ref
    en_ref = max(float(np.dot(phi_ref, A @ phi_ref)), 1e-30)
    en_err = float(np.sqrt(max(float(np.dot(err, A @ err)), 0.0) / en_ref))
    l2_ref = max(float(np.sqrt(np.sum(volumes * phi_ref**2))), 1e-30)
    l2_err = float(np.sqrt(np.sum(volumes * err**2)) / l2_ref)
    return en_err, l2_err


def stage_extract(data_dir: Path, out: dict) -> None:
    """Extract real moving-mesh ALE FSI2 pressure snapshots & benchmark PETSc backends."""
    data_dir.mkdir(parents=True, exist_ok=True)
    petsc_results: dict = out.setdefault("petsc_backends", {})
    mesh_meta: dict = out.setdefault("meshes", {})

    # 1. Extract coarse training & held-out parameter validation snapshots
    coupled_c = build_turek_hron_meshes(h_flag=0.011, h_cyl=0.018, h_far=0.075)
    for sid, Ubar, mu_s, rho_s, t_end, every_n, max_snaps in [
        ("train_coarse", 1.0, 0.50e6, 1.0e4, 0.48, 4, 30),
        ("val_coarse", 0.85, 0.60e6, 0.9e4, 0.24, 5, 10),
        ("eval_coarse", 1.15, 0.42e6, 1.2e4, 0.24, 5, 10),
    ]:
        h5_path = data_dir / f"{sid}.h5"
        if h5_path.exists():
            print(f"[extract] CACHED {h5_path}", flush=True)
            continue
        rec = PressureDatasetRecorder(
            h5_path,
            sim_metadata={"sim_id": sid, "Ubar": Ubar, "mu_s": mu_s, "rho_s": rho_s},
            every_n_steps=every_n,
            record_all_subiters=False,
            max_snapshots=max_snaps,
        )
        fsi = PartitionedFSISolver(
            coupled_c,
            rho_f=1.0e3,
            nu_f=1.0e-3,
            rho_s=rho_s,
            mu_s=mu_s,
            nu_s=0.4,
            Ubar=Ubar,
            dt=0.004,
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
        fsi.run(t_end=t_end, log_every=0, diag_every=50)
        rec.close()
        fsi.mover.reset_mesh()
        print(f"[extract] Recorded {rec.count} snapshots -> {h5_path}", flush=True)

    # 2. Extract eval snapshots and benchmark PETSc backends across all 4 meshes
    for mname, hf, hc, hfar in BENCH_MESHES:
        coupled = coupled_c if mname == "coarse" else build_turek_hron_meshes(h_flag=hf, h_cyl=hc, h_far=hfar)
        h5_path = data_dir / f"eval_{mname}.h5"
        if not h5_path.exists():
            n_steps = 12 if mname != "xfine" else 6
            every_n = 2 if mname != "xfine" else 1
            rec = PressureDatasetRecorder(
                h5_path,
                sim_metadata={"sim_id": f"eval_{mname}", "mesh": mname},
                every_n_steps=every_n,
                record_all_subiters=False,
                max_snapshots=6 if mname != "xfine" else 4,
            )
            fsi = PartitionedFSISolver(
                coupled,
                rho_f=1.0e3,
                nu_f=1.0e-3,
                rho_s=1.0e4,
                mu_s=0.50e6,
                nu_s=0.4,
                Ubar=1.0,
                dt=0.004,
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
            fsi.run(t_end=n_steps * 0.004, log_every=0, diag_every=50)
            rec.close()
            fsi.mover.reset_mesh()
            print(f"[extract] Recorded {rec.count} snapshots -> {h5_path}", flush=True)

        # PETSc per-solve benchmark on this mesh
        n_petsc_steps = 12 if mname in ("coarse", "medium") else (8 if mname == "fine" else 4)
        petsc_results[mname] = {}
        for backend in ("petsc_lu", "petsc_cg_hypre", "petsc_cg_gamg", "petsc_cg_icc"):
            fsi = PartitionedFSISolver(
                coupled,
                rho_f=1.0e3,
                nu_f=1.0e-3,
                rho_s=1.0e4,
                mu_s=0.50e6,
                nu_s=0.4,
                Ubar=1.0,
                dt=0.004,
                ramp_time=2.0,
                coupling_method="iqn_ils",
                omega_init=0.25,
                q_reuse=2,
                coupling_rtol=1e-5,
                coupling_atol=1e-8,
                pressure_backend=backend,
                pressure_rtol=1e-7,
            )
            fsi.mover.reset_mesh()
            hist = fsi.run(t_end=n_petsc_steps * 0.004, log_every=0, diag_every=50)
            ts = hist.timing_summary()
            A = fsi.fluid.get_pressure_matrix_csr()
            if mname not in mesh_meta:
                mesh_meta[mname] = {
                    "n_p_dofs": int(A.shape[0]),
                    "nnz_A": int(A.nnz),
                    "n_v_dofs": int(fsi.fluid.V.dofmap.index_map.size_local * 2),
                    "n_s_dofs": int(fsi.solid.n_dofs),
                    "graph_diameter": int(graph_diameter(A)),
                }
            fsi.mover.reset_mesh()
            n_sol = max(float(ts["total_fluid_solves"]), 1.0)
            t_asm_ms = float(ts["t_pressure_assemble_s"]) / n_sol * 1e3
            t_set_ms = float(ts["t_pressure_setup_s"]) / n_sol * 1e3
            t_sol_ms = float(ts["t_pressure_solve_s"]) / n_sol * 1e3
            petsc_results[mname][backend] = {
                "n_solves": int(n_sol),
                "t_assemble_ms": t_asm_ms,
                "t_setup_ms": t_set_ms,
                "t_solve_ms": t_sol_ms,
                "t_setup_plus_solve_ms": t_set_ms + t_sol_ms,
                "t_total_with_asm_ms": t_asm_ms + t_set_ms + t_sol_ms,
                "avg_iters": float(ts["avg_pressure_iters"]),
                "max_rel_res": float(ts["max_pressure_rel_res"]),
                "pressure_share_pct": float(ts["pressure_fraction_of_total"]) * 100.0,
            }
            print(
                f"[PETSc] {mname:6s} (Np={A.shape[0]:5d}) {backend:14s} | "
                f"setup={t_set_ms:6.2f}ms solve={t_sol_ms:6.2f}ms "
                f"total={t_set_ms + t_sol_ms:6.2f}ms | iters={ts['avg_pressure_iters']:5.1f} | "
                f"p_share={ts['pressure_fraction_of_total'] * 100:4.1f}%",
                flush=True,
            )


def stage_train(cfg: dict, data_dir: Path, ckpt_dir: Path, out: dict) -> None:
    """Train all 5 models on GPU and benchmark per-epoch training speed (CPU 1t/4t vs GPU)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _, train_snaps = load_simulation_snapshots(data_dir / "train_coarse.h5")
    _, val_snaps = load_simulation_snapshots(data_dir / "val_coarse.h5")
    gino_grid = tuple(cfg["training"]["gino_grid"])
    epochs = int(cfg["training"]["epochs"])
    lr = float(cfg["training"]["lr"])

    train_timing: dict = out.setdefault("training_speed", {})

    for mcfg in cfg["training"]["models"]:
        mid = mcfg["id"]
        ckpt_path = ckpt_dir / f"{mid}_gpu_bench.pt"
        # 1. Full training on CUDA to get realistic trained checkpoints
        if not ckpt_path.exists():
            t0 = time.perf_counter()
            model, mtype, summ = train_pressure_model(
                mcfg,
                train_snaps,
                val_snaps,
                loss_type="energy",
                epochs=epochs,
                lr=lr,
                seed=0,
                gino_grid=gino_grid,
                device="cuda",
                save_path=ckpt_path,
            )
            _sync("cuda")
            wall = time.perf_counter() - t0
            print(
                f"[train GPU] {mid:10s} (params={summ['n_params']:6d}) | "
                f"{epochs} ep in {wall:.2f}s | val_en={summ['best_val']['median_energy_err']:.4f}",
                flush=True,
            )
        else:
            print(f"[train GPU] CACHED {ckpt_path}", flush=True)

        # 2. Controlled per-epoch training benchmark (15 batches, 1 warmup + 3 timed epochs)
        #    comparing CPU 1-thread, CPU 4-thread, and GPU (with batches pre-prepared on device)
        bench_snaps = train_snaps[:15]
        model_ref, mtype = build_model(mcfg)
        n_params = sum(p.numel() for p in model_ref.parameters())
        entry: dict = {"n_params": int(n_params)}
        for mode, dev, n_thr in [("cpu_1t", "cpu", 1), ("cpu_4t", "cpu", 4), ("gpu", "cuda", 4)]:
            torch.set_num_threads(n_thr)
            model, _ = build_model(mcfg)
            model = model.to(dev)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            batches = [
                prepare_model_batch(
                    s.A,
                    s.b,
                    s.coords,
                    s.volumes,
                    s.bc_tags,
                    dirichlet_dofs=s.dirichlet_dofs,
                    phi_ref=s.phi,
                    model_type=mtype,
                    gino_grid=gino_grid,
                    device=dev,
                )[0]
                for s in bench_snaps
            ]
            # Warmup 1 epoch
            for bdict in batches:
                opt.zero_grad(set_to_none=True)
                pred = model(bdict)
                loss = compute_loss(
                    pred.double(),
                    bdict["phi_hat"],
                    bdict["b_hat_f64"],
                    bdict["volumes"],
                    bdict["dir_mask"],
                    bdict["A_row"],
                    bdict["A_col"],
                    bdict["A_val"],
                    loss_type="energy",
                )
                loss.backward()
                opt.step()
            _sync(dev)

            ep_times = []
            for _ in range(3):
                _sync(dev)
                t0 = time.perf_counter()
                for bdict in batches:
                    opt.zero_grad(set_to_none=True)
                    pred = model(bdict)
                    loss = compute_loss(
                        pred.double(),
                        bdict["phi_hat"],
                        bdict["b_hat_f64"],
                        bdict["volumes"],
                        bdict["dir_mask"],
                        bdict["A_row"],
                        bdict["A_col"],
                        bdict["A_val"],
                        loss_type="energy",
                    )
                    loss.backward()
                    opt.step()
                _sync(dev)
                ep_times.append((time.perf_counter() - t0) * 1e3)
            entry[f"{mode}_ms_per_epoch"] = float(np.median(ep_times))
        entry["speedup_gpu_vs_cpu1t"] = entry["cpu_1t_ms_per_epoch"] / max(entry["gpu_ms_per_epoch"], 1e-9)
        entry["speedup_gpu_vs_cpu4t"] = entry["cpu_4t_ms_per_epoch"] / max(entry["gpu_ms_per_epoch"], 1e-9)
        train_timing[mid] = entry
        print(
            f"[train speed] {mid:10s} | cpu1t={entry['cpu_1t_ms_per_epoch']:6.1f}ms "
            f"cpu4t={entry['cpu_4t_ms_per_epoch']:6.1f}ms gpu={entry['gpu_ms_per_epoch']:6.1f}ms | "
            f"vs 1t: {entry['speedup_gpu_vs_cpu1t']:.2f}x | vs 4t: {entry['speedup_gpu_vs_cpu4t']:.2f}x",
            flush=True,
        )


def stage_bench(cfg: dict, data_dir: Path, ckpt_dir: Path, out: dict) -> None:
    """Benchmark classical & learned solvers on CPU (1t & 4t) vs GPU across all 4 meshes."""
    gino_grid = tuple(cfg["training"]["gino_grid"])
    classical_res: dict = out.setdefault("classical_scipy_pyamg", {})
    neural_res: dict = out.setdefault("neural_solvers", {})

    # Load all trained checkpoints once
    loaded_models = {}
    for mcfg in cfg["training"]["models"]:
        mid = mcfg["id"]
        pl = torch.load(ckpt_dir / f"{mid}_gpu_bench.pt", map_location="cpu", weights_only=False)
        loaded_models[mid] = (pl["model_cfg"], pl["state_dict"])

    for mname, _, _, _ in BENCH_MESHES:
        _, snaps = load_simulation_snapshots(data_dir / f"eval_{mname}.h5")
        snaps_use = snaps[:4]
        print(
            f"\n=== Benchmarking mesh={mname} (Np={snaps_use[0].A.shape[0]}, snaps={len(snaps_use)}) ===",
            flush=True,
        )

        # 1. Classical SciPy / PyAMG baselines (CPU)
        classical_res[mname] = {}
        cls_methods = [
            ("direct_lu", lambda s: direct_spsolve(s.A, s.b)),
            ("cg_zero", lambda s: cg_solve(s.A, s.b, x0=None, rtol=1e-7)),
            ("cg_warm", lambda s: cg_solve(s.A, s.b, x0=s.phi_prev, rtol=1e-7)),
            ("ic_cg_zero", lambda s: ic_cg_solve(s.A, s.b, x0=None, rtol=1e-7)),
            ("amg_cg_zero", lambda s: amg_cg_solve(s.A, s.b, x0=None, rtol=1e-7)),
            ("amg_cg_warm", lambda s: amg_cg_solve(s.A, s.b, x0=s.phi_prev, rtol=1e-7)),
        ]
        for cname, cfn in cls_methods:
            # 1 warmup call on first snap
            cfn(snaps_use[0])
            ts_set, ts_sol, ts_tot, iters_l, res_l = [], [], [], [], []
            for s in snaps_use:
                _, info = cfn(s)
                ts_set.append(info["t_setup"] * 1e3)
                ts_sol.append(info["t_solve"] * 1e3)
                ts_tot.append(info["t_total"] * 1e3)
                iters_l.append(info["iters"])
                res_l.append(info["rel_res"])
            classical_res[mname][cname] = {
                "t_setup_ms": float(np.median(ts_set)),
                "t_solve_ms": float(np.median(ts_sol)),
                "t_total_ms": float(np.median(ts_tot)),
                "iters": float(np.median(iters_l)),
                "rel_res": float(np.median(res_l)),
            }
            c = classical_res[mname][cname]
            print(
                f"  [classical] {cname:12s} | setup={c['t_setup_ms']:6.2f}ms "
                f"solve={c['t_solve_ms']:6.2f}ms total={c['t_total_ms']:6.2f}ms | iters={c['iters']:5.1f}",
                flush=True,
            )

        # 2. Learned models across CPU (1t), CPU (4t), and GPU (CUDA)
        neural_res[mname] = {}
        s0 = snaps_use[0]
        meta0 = {
            "coords": s0.coords,
            "volumes": s0.volumes,
            "bc_tags": s0.bc_tags,
            "dirichlet_dofs": s0.dirichlet_dofs,
            "phi_prev": s0.phi_prev,
        }

        for mid, (mcfg, state_dict) in loaded_models.items():
            neural_res[mname][mid] = {}
            for mode, dev, n_thr in [("cpu_1t", "cpu", 1), ("cpu_4t", "cpu", 4), ("gpu", "cuda", 4)]:
                torch.set_num_threads(n_thr)
                model, mtype = build_model(mcfg)
                model.load_state_dict(state_dict)
                model = model.to(dev)
                model.eval()

                # (a) Setup breakdown: CPU geometry build vs H2D transfer
                # Warmup once
                batch_dev, scale0, _ = prepare_model_batch(
                    s0.A,
                    s0.b,
                    s0.coords,
                    s0.volumes,
                    s0.bc_tags,
                    dirichlet_dofs=s0.dirichlet_dofs,
                    model_type=mtype,
                    gino_grid=gino_grid,
                    device=dev,
                )
                _sync(dev)

                cpu_geom_times, total_setup_times = [], []
                for s in snaps_use:
                    t0 = time.perf_counter()
                    _ = prepare_model_batch(
                        s.A,
                        s.b,
                        s.coords,
                        s.volumes,
                        s.bc_tags,
                        dirichlet_dofs=s.dirichlet_dofs,
                        model_type=mtype,
                        gino_grid=gino_grid,
                        device="cpu",
                    )
                    cpu_geom_times.append((time.perf_counter() - t0) * 1e3)

                    _sync(dev)
                    t0 = time.perf_counter()
                    _ = prepare_model_batch(
                        s.A,
                        s.b,
                        s.coords,
                        s.volumes,
                        s.bc_tags,
                        dirichlet_dofs=s.dirichlet_dofs,
                        model_type=mtype,
                        gino_grid=gino_grid,
                        device=dev,
                    )
                    _sync(dev)
                    total_setup_times.append((time.perf_counter() - t0) * 1e3)

                t_cpu_geom_ms = float(np.median(cpu_geom_times))
                t_setup_ms = float(np.median(total_setup_times))
                t_h2d_ms = max(t_setup_ms - t_cpu_geom_ms, 0.0) if dev == "cuda" else 0.0

                # (b) Pure neural forward pass (tensors pre-resident on device, zero transfer)
                with torch.no_grad():
                    for _ in range(5):
                        _ = model(batch_dev)
                    _sync(dev)
                    pure_times = []
                    n_rep = 20 if mname != "xfine" else 12
                    for _ in range(n_rep):
                        _sync(dev)
                        t0 = time.perf_counter()
                        _ = model(batch_dev)
                        _sync(dev)
                        pure_times.append((time.perf_counter() - t0) * 1e3)
                pure_nn_ms = float(np.median(pure_times))

                # (c) L1 standalone, L2 +3 SSOR, Warm-start CG (1e-7), L3 FCG (1e-6, hybrid=5)
                levels_out = {}
                for lv_key, lv_kw in [
                    ("L1_standalone", {"level": "standalone"}),
                    ("L2_ssor3", {"level": "smoother_k", "smoother": "ssor", "k_smooth": 3}),
                    (
                        "warmstart_cg",
                        {"level": "warmstart_cg", "fcg_rtol": 1e-7, "fcg_max_iter": 1500},
                    ),
                    (
                        "L3_fcg",
                        {
                            "level": "fcg_precond",
                            "fcg_rtol": 1e-6,
                            "fcg_max_iter": 60,
                            "fcg_hybrid_smooth": 5,
                            "use_warm_start": True,
                        },
                    ),
                ]:
                    solver = LearnedPressureSolver(
                        model, mtype, gino_grid=gino_grid, device=dev, **lv_kw
                    )
                    # Warmup once (skip duplicate warmup for expensive L3 on xfine)
                    if lv_key != "L3_fcg":
                        solver(s0.A, s0.b, meta0)
                    eval_snaps = (
                        snaps_use[:2]
                        if (lv_key == "L3_fcg" and mname in ("fine", "xfine"))
                        else snaps_use
                    )
                    tset_l, tsol_l, ttot_l, it_l, res_l, en_l, l2_l = [], [], [], [], [], [], []
                    for s in eval_snaps:
                        meta = {
                            "coords": s.coords,
                            "volumes": s.volumes,
                            "bc_tags": s.bc_tags,
                            "dirichlet_dofs": s.dirichlet_dofs,
                            "phi_prev": s.phi_prev,
                        }
                        phi_hat, info = solver(s.A, s.b, meta)
                        en_e, l2_e = _energy_and_l2(s.A, phi_hat, s.phi, s.volumes)
                        tset_l.append(info["t_setup"] * 1e3)
                        tsol_l.append(info["t_solve"] * 1e3)
                        ttot_l.append(info["t_total"] * 1e3)
                        it_l.append(info["iters"])
                        res_l.append(info["rel_res"])
                        en_l.append(en_e)
                        l2_l.append(l2_e)
                    levels_out[lv_key] = {
                        "t_setup_ms": float(np.median(tset_l)),
                        "t_solve_ms": float(np.median(tsol_l)),
                        "t_total_ms": float(np.median(ttot_l)),
                        "iters": float(np.median(it_l)),
                        "rel_res": float(np.median(res_l)),
                        "energy_err": float(np.median(en_l)),
                        "l2_err": float(np.median(l2_l)),
                    }

                neural_res[mname][mid][mode] = {
                    "pure_nn_ms": pure_nn_ms,
                    "t_cpu_geom_ms": t_cpu_geom_ms,
                    "t_h2d_ms": t_h2d_ms,
                    "t_setup_ms": t_setup_ms,
                    "levels": levels_out,
                }
                l1 = levels_out["L1_standalone"]
                l3 = levels_out["L3_fcg"]
                wcg = levels_out["warmstart_cg"]
                print(
                    f"  [{mid:10s} {mode:6s}] pure_nn={pure_nn_ms:6.2f}ms | setup={t_setup_ms:6.2f}ms "
                    f"(geom={t_cpu_geom_ms:5.2f} h2d={t_h2d_ms:4.2f}) | "
                    f"L1={l1['t_total_ms']:6.2f}ms | "
                    f"wCG={wcg['t_total_ms']:6.2f}ms ({wcg['iters']:4.0f}it) | "
                    f"L3={l3['t_total_ms']:7.1f}ms ({l3['iters']:4.1f}it)",
                    flush=True,
                )

    # 3. Diagnostic: Larger GINO capacity & batched throughput on xfine (GPU occupancy scaling)
    _, xf_snaps = load_simulation_snapshots(data_dir / "eval_xfine.h5")
    s_xf = xf_snaps[0]
    scale_diag = {}
    for label, hidden, grid, n_fno in [
        ("gino_default_h24_g32x12", 24, (32, 12), 3),
        ("gino_wide_h64_g64x24", 64, (64, 24), 4),
        ("gino_large_h128_g96x32", 128, (96, 32), 4),
    ]:
        mcfg_big = {
            "id": label,
            "name": "m2_gino",
            "hidden": hidden,
            "fno_layers": n_fno,
            "modes_x": min(16, grid[0] // 2),
            "modes_y": min(8, grid[1] // 2),
            "use_mesh_refinement": True,
            "refine_layers": 2,
        }
        scale_diag[label] = {}
        for mode, dev, n_thr in [("cpu_1t", "cpu", 1), ("cpu_4t", "cpu", 4), ("gpu", "cuda", 4)]:
            torch.set_num_threads(n_thr)
            model, mtype = build_model(mcfg_big)
            model = model.to(dev).eval()
            b_dev, _, _ = prepare_model_batch(
                s_xf.A,
                s_xf.b,
                s_xf.coords,
                s_xf.volumes,
                s_xf.bc_tags,
                dirichlet_dofs=s_xf.dirichlet_dofs,
                model_type=mtype,
                gino_grid=grid,
                device=dev,
            )
            with torch.no_grad():
                for _ in range(3):
                    _ = model(b_dev)
                _sync(dev)
                times = []
                for _ in range(10):
                    _sync(dev)
                    t0 = time.perf_counter()
                    _ = model(b_dev)
                    _sync(dev)
                    times.append((time.perf_counter() - t0) * 1e3)
            scale_diag[label][f"{mode}_pure_nn_ms"] = float(np.median(times))
        scale_diag[label]["n_params"] = int(sum(p.numel() for p in model.parameters()))
        scale_diag[label]["speedup_vs_cpu1t"] = (
            scale_diag[label]["cpu_1t_pure_nn_ms"] / scale_diag[label]["gpu_pure_nn_ms"]
        )
        scale_diag[label]["speedup_vs_cpu4t"] = (
            scale_diag[label]["cpu_4t_pure_nn_ms"] / scale_diag[label]["gpu_pure_nn_ms"]
        )
        print(
            f"[capacity diag xfine] {label:25s} ({scale_diag[label]['n_params']:7d} params) | "
            f"cpu1t={scale_diag[label]['cpu_1t_pure_nn_ms']:6.2f}ms "
            f"cpu4t={scale_diag[label]['cpu_4t_pure_nn_ms']:6.2f}ms "
            f"gpu={scale_diag[label]['gpu_pure_nn_ms']:6.2f}ms | "
            f"vs 1t={scale_diag[label]['speedup_vs_cpu1t']:.2f}x "
            f"vs 4t={scale_diag[label]['speedup_vs_cpu4t']:.2f}x",
            flush=True,
        )
    out["gino_capacity_scaling_xfine"] = scale_diag


def stage_plot(res_path: Path, fig_path: Path) -> None:
    """Generate 4-panel CPU vs GPU comparison figure in assets/."""
    res = json.loads(res_path.read_text())
    meshes = [m for m, *_ in BENCH_MESHES if m in res["neural_solvers"]]
    nps = [res["meshes"][m]["n_p_dofs"] for m in meshes]
    models = ["m0_ff", "m0_rec", "m1_hier", "m2_gino", "m2_gino_rf"]
    colors = {
        "m0_ff": "#2563eb",
        "m0_rec": "#0891b2",
        "m1_hier": "#7c3aed",
        "m2_gino": "#ea580c",
        "m2_gino_rf": "#dc2626",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))

    # Panel A: Pure neural forward-pass GPU speedup vs CPU (4-thread) across mesh sizes
    ax = axes[0, 0]
    for mid in models:
        sp_4t = [
            res["neural_solvers"][m][mid]["cpu_4t"]["pure_nn_ms"]
            / res["neural_solvers"][m][mid]["gpu"]["pure_nn_ms"]
            for m in meshes
        ]
        sp_1t = [
            res["neural_solvers"][m][mid]["cpu_1t"]["pure_nn_ms"]
            / res["neural_solvers"][m][mid]["gpu"]["pure_nn_ms"]
            for m in meshes
        ]
        ax.plot(nps, sp_4t, marker="o", lw=2.0, color=colors[mid], label=f"{mid} (vs 4T CPU)")
        ax.plot(nps, sp_1t, marker="s", lw=1.0, ls="--", alpha=0.55, color=colors[mid])
    ax.axhline(1.0, color="k", ls=":", lw=1.1, label="Break-even (1.0×)")
    ax.set_xscale("log")
    ax.set_xticks(nps)
    ax.set_xticklabels([f"{m}\n({n:,})" for m, n in zip(meshes, nps, strict=True)], fontsize=8.5)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel("Pure NN Forward Speedup (CPU / GPU)")
    ax.set_title("(a) Pure Neural Forward Speedup vs. Mesh Size\n(solid: vs 4T CPU, dashed: vs 1T CPU)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")

    # Panel B: End-to-end solver wall-clock across meshes (log scale)
    ax = axes[0, 1]
    classical_plot = [
        ("petsc_lu", "PETSc LU (CPU)", "petsc", "#111827", "-"),
        ("petsc_cg_gamg", "PETSc GAMG-CG (CPU)", "petsc", "#2563eb", "-"),
        ("petsc_cg_hypre", "PETSc BoomerAMG (CPU)", "petsc", "#6b7280", "--"),
        ("direct_lu", "SciPy SuperLU (CPU)", "scipy", "#059669", "-"),
        ("amg_cg_warm", "PyAMG-CG warm (CPU)", "scipy", "#10b981", "--"),
    ]
    for key, lbl, src, col, ls in classical_plot:
        if src == "petsc":
            ys = [res["petsc_backends"][m][key]["t_setup_plus_solve_ms"] for m in meshes]
        else:
            ys = [res["classical_scipy_pyamg"][m][key]["t_total_ms"] for m in meshes]
        ax.plot(nps, ys, marker="o", lw=1.8, color=col, ls=ls, label=lbl)

    for mid, lv, lbl, col, ls in [
        ("m2_gino_rf", "L1_standalone", "m2_gino_rf L1 (GPU, no guarantee)", "#dc2626", ":"),
        ("m2_gino_rf", "warmstart_cg", "m2_gino_rf WarmStart-CG (GPU, 1e-7)", "#ea580c", "-."),
        ("m2_gino_rf", "L3_fcg", "m2_gino_rf L3 FCG (GPU, 1e-6)", "#991b1b", "-"),
        ("m1_hier", "L3_fcg", "m1_hier L3 FCG (GPU, 1e-6)", "#7c3aed", "-"),
    ]:
        ys = [res["neural_solvers"][m][mid]["gpu"]["levels"][lv]["t_total_ms"] for m in meshes]
        ax.plot(nps, ys, marker="^", lw=1.8, color=col, ls=ls, label=lbl)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.4, 2500)
    ax.set_xticks(nps)
    ax.set_xticklabels([f"{m}\n({n:,})" for m, n in zip(meshes, nps, strict=True)], fontsize=8.5)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel("Total Wall-Clock Time per Solve [ms]")
    ax.set_title("(b) End-to-End Pressure Solve: Classical CPU vs. Neural GPU")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=6.9, ncol=2, loc="upper left", framealpha=0.92)

    # Panel C: GPU L1 & L2 latency breakdown on xfine (where does time go?)
    ax = axes[1, 0]
    m_show = "xfine"
    x = np.arange(len(models))
    geom_ms = [res["neural_solvers"][m_show][mid]["gpu"]["t_cpu_geom_ms"] for mid in models]
    h2d_ms = [res["neural_solvers"][m_show][mid]["gpu"]["t_h2d_ms"] for mid in models]
    nn_ms = [res["neural_solvers"][m_show][mid]["gpu"]["pure_nn_ms"] for mid in models]
    d2h_ovh = [
        max(
            res["neural_solvers"][m_show][mid]["gpu"]["levels"]["L1_standalone"]["t_solve_ms"]
            - res["neural_solvers"][m_show][mid]["gpu"]["pure_nn_ms"],
            0.0,
        )
        for mid in models
    ]
    ax.bar(x, geom_ms, label="CPU graph/AMG/GINO build")
    ax.bar(x, h2d_ms, bottom=geom_ms, label="H2D transfer")
    b2 = np.array(geom_ms) + np.array(h2d_ms)
    ax.bar(x, nn_ms, bottom=b2, label="GPU NN forward")
    ax.bar(x, d2h_ovh, bottom=b2 + np.array(nn_ms), label="D2H & Python overhead")
    petsc_gamg_xf = res["petsc_backends"][m_show]["petsc_cg_gamg"]["t_setup_plus_solve_ms"]
    petsc_lu_xf = res["petsc_backends"][m_show]["petsc_lu"]["t_setup_plus_solve_ms"]
    ax.axhline(petsc_lu_xf, color="k", ls="--", lw=1.3, label=f"PETSc LU CPU ({petsc_lu_xf:.1f} ms)")
    ax.axhline(
        petsc_gamg_xf, color="#2563eb", ls=":", lw=1.5, label=f"PETSc GAMG CPU ({petsc_gamg_xf:.1f} ms)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15)
    ax.set_ylim(0, 142)
    ax.set_ylabel("Time per Solve [ms]")
    ax.set_title(f"(c) GPU Standalone (L1) Breakdown on {m_show} (Np={res['meshes'][m_show]['n_p_dofs']:,})")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left", framealpha=0.92)

    # Panel D: Training speed (ms/epoch) CPU 1T vs CPU 4T vs GPU
    ax = axes[1, 1]
    tr = res["training_speed"]
    x = np.arange(len(models))
    w = 0.26
    t1 = [tr[m]["cpu_1t_ms_per_epoch"] for m in models]
    t4 = [tr[m]["cpu_4t_ms_per_epoch"] for m in models]
    tg = [tr[m]["gpu_ms_per_epoch"] for m in models]
    ax.bar(x - w, t1, width=w, label="CPU (1 thread)", color="#94a3b8")
    ax.bar(x, t4, width=w, label="CPU (4 threads)", color="#3b82f6")
    ax.bar(x + w, tg, width=w, label="GPU (GTX 1650)", color="#16a34a")
    for i, m in enumerate(models):
        sp = tr[m]["speedup_gpu_vs_cpu1t"]
        ax.text(i + w, tg[i] * 1.04, f"{sp:.1f}×", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(120, 1100)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15)
    ax.set_ylabel("Time per Training Epoch [ms] (15 snaps)")
    ax.set_title("(d) Training Speed: CPU vs. GPU (labels = GPU speedup vs 1T CPU)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(
        "CPU (Core i5-10300H) vs. GPU (GTX 1650) Pressure-Solver Benchmark across ALE FSI2 Scales",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)
    print(f"Saved figure -> {fig_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark classical and neural pressure solvers on CPU vs GPU.")
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--stage", choices=["all", "extract", "train", "bench", "plot"], default="all")
    ap.add_argument("--out-json", default="results/cpu_vs_gpu_benchmark.json")
    ap.add_argument("--fig-out", default="assets/cpu_vs_gpu_speedup.png")
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_dir = Path("data/processed/gpu_bench")
    ckpt_dir = Path("results/checkpoints")
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    out: dict = json.loads(out_path.read_text()) if out_path.exists() else {}
    out["hardware"] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": int(torch.get_num_threads()),
    }

    if args.stage in ("all", "extract"):
        stage_extract(data_dir, out)
        out_path.write_text(json.dumps(out, indent=2))

    if args.stage in ("all", "train"):
        stage_train(cfg, data_dir, ckpt_dir, out)
        out_path.write_text(json.dumps(out, indent=2))

    if args.stage in ("all", "bench"):
        stage_bench(cfg, data_dir, ckpt_dir, out)
        out_path.write_text(json.dumps(out, indent=2))

    if args.stage in ("all", "plot"):
        stage_plot(out_path, Path(args.fig_out))

    print(f"Saved benchmark results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
