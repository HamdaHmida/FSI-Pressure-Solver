"""Phases 4, 5, and 6: Classical baselines, loss ablation, model training (M0/M1/M2), a-priori eval.

Produces reports/phase4_5_6_results.json and checkpoints in reports/checkpoints/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common.config import load_config, save_run_config
from data.dataset import load_simulation_snapshots
from eval.apriori import evaluate_baselines_on_snapshots, evaluate_solver_on_snapshots
from graphs.features import graph_diameter
from models.guarantee import LearnedPressureSolver
from train.trainer import train_pressure_model


def load_split_snaps(manifest: dict, split: str, stride: int = 1) -> list:
    snaps = []
    for sid in manifest["splits"].get(split, []):
        _, s = load_simulation_snapshots(manifest["simulations"][sid]["h5_path"])
        snaps.extend(s[:: max(stride, 1)])
    return snaps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument(
        "--stage",
        choices=["all", "baselines_loss", "loss_only", "models", "h1_sweep"],
        default="all",
    )
    ap.add_argument("--only-models", nargs="*", default=None)
    ap.add_argument("--only-losses", nargs="*", default=None)
    ap.add_argument("--out-json", default="reports/phase4_5_6_results.json")
    args = ap.parse_args()

    import torch

    torch.set_num_threads(1)

    cfg = load_config(args.config)
    reports_dir = Path("reports")
    ckpt_dir = reports_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_run_config(cfg, reports_dir / "runs" / "phase4_5_6")

    manifest_path = Path(cfg["dataset"]["out_dir"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    tcfg = cfg["training"]
    stride = int(tcfg.get("train_stride", 1))
    train_snaps = load_split_snaps(manifest, "train", stride=stride)
    val_snaps = load_split_snaps(manifest, "val")
    test_param_snaps = load_split_snaps(manifest, "test_param")
    test_res_snaps = load_split_snaps(manifest, "test_res")
    test_coarse_snaps = load_split_snaps(manifest, "test_diam_low")

    gino_grid = tuple(tcfg["gino_grid"])
    epochs = int(tcfg["epochs"])
    lr = float(tcfg["lr"])
    device = cfg["device"]
    seeds = [int(s) for s in cfg["seeds"]]

    out_path = Path(args.out_json)
    results: dict = json.loads(out_path.read_text()) if out_path.exists() else {}

    def _save() -> None:
        out_path.write_text(json.dumps(results, indent=2))

    # ---------------- Phase 4 & 5a: Baselines + Loss Ablation ----------------
    if args.stage in ("all", "baselines_loss"):
        print("=== Phase 4: Classical Baselines ===", flush=True)
        results["phase4_baselines"] = {
            "val": evaluate_baselines_on_snapshots(val_snaps[:15], rtol=1e-7),
            "test_param": evaluate_baselines_on_snapshots(test_param_snaps[:15], rtol=1e-7),
            "test_res": evaluate_baselines_on_snapshots(test_res_snaps[:15], rtol=1e-7),
        }
        for sp_name, bdict in results["phase4_baselines"].items():
            print(f"  [{sp_name}]", flush=True)
            for mname, mv in bdict.items():
                print(
                    f"    {mname:13s}: iters={mv['median_iters']:5.1f} | "
                    f"setup={mv['median_t_setup_ms']:6.2f}ms solve={mv['median_t_solve_ms']:6.2f}ms "
                    f"total={mv['median_t_total_ms']:6.2f}ms | res={mv['median_rel_res']:.2e}",
                    flush=True,
                )
        _save()

    if args.stage in ("all", "baselines_loss", "loss_only"):
        print("=== Phase 5a: Loss Function Comparison (M1) ===", flush=True)
        m1_cfg = next(m for m in tcfg["models"] if m["id"] == "m1_hier")
        loss_cmp = results.get("phase5_loss_comparison", {})
        losses = args.only_losses if args.only_losses else tcfg["losses_to_compare"]
        for ltype in losses:
            _, _, summ = train_pressure_model(
                m1_cfg,
                train_snaps,
                val_snaps,
                loss_type=ltype,
                epochs=epochs,
                lr=lr,
                seed=0,
                gino_grid=gino_grid,
                device=device,
            )
            loss_cmp[ltype] = summ["best_val"]
            print(
                f"  loss={ltype:16s} | val_en={summ['best_val']['median_energy_err']:.4f} | "
                f"val_l2={summ['best_val']['median_l2_err']:.4f} | "
                f"val_res={summ['best_val']['median_rel_res']:.4f} | "
                f"beats_jac1={summ['best_val']['beats_jacobi1_energy']}",
                flush=True,
            )
            results["phase5_loss_comparison"] = loss_cmp
            _save()
        best_loss = min(loss_cmp.keys(), key=lambda k: loss_cmp[k]["median_energy_err"])
        print(f"  -> Selected loss on validation set: {best_loss}", flush=True)
        results["selected_loss"] = best_loss
        _save()

    best_loss = results.get("selected_loss", "energy")

    # ---------------- Phase 5b & 6: Model Suite (Multi-Seed) + Guarantee Ladder ----------------
    if args.stage in ("all", "models"):
        print(f"=== Phase 5b & 6: Model Suite (loss={best_loss}) ===", flush=True)
        model_results: dict = results.get("phase5_6_models", {})
        for mcfg in tcfg["models"]:
            mid = mcfg["id"]
            if args.only_models and mid not in args.only_models:
                continue
            seed_runs = []
            best_model = None
            best_mtype = None
            best_seed_val = float("inf")

            for sd in seeds:
                ckpt_p = ckpt_dir / f"{mid}_seed{sd}.pt"
                model, mtype, summ = train_pressure_model(
                    mcfg,
                    train_snaps,
                    val_snaps,
                    loss_type=best_loss,
                    epochs=epochs,
                    lr=lr,
                    seed=sd,
                    gino_grid=gino_grid,
                    device=device,
                    save_path=ckpt_p,
                )
                seed_runs.append(summ)
                if summ["best_val"]["median_energy_err"] < best_seed_val:
                    best_seed_val = summ["best_val"]["median_energy_err"]
                    best_model = model
                    best_mtype = mtype
                    import torch

                    torch.save(
                        {
                            "state_dict": model.state_dict(),
                            "model_cfg": mcfg,
                            "model_type": mtype,
                            "seed": sd,
                        },
                        ckpt_dir / f"{mid}_best.pt",
                    )

            en_vals = [r["best_val"]["median_energy_err"] for r in seed_runs]
            l2_vals = [r["best_val"]["median_l2_err"] for r in seed_runs]
            res_vals = [r["best_val"]["median_rel_res"] for r in seed_runs]

            assert best_model is not None and best_mtype is not None
            ladder_eval: dict = {}
            for split_name, sn_list, do_spec in [
                ("test_param", test_param_snaps[:15], True),
                ("test_res", test_res_snaps[:10], False),
            ]:
                ladder_eval[split_name] = {}
                for lv_name, kw in [
                    ("L1_standalone", {"level": "standalone"}),
                    ("L2_ssor3", {"level": "smoother_k", "smoother": "ssor", "k_smooth": 3}),
                    (
                        "L3_fcg",
                        {
                            "level": "fcg_precond",
                            "fcg_rtol": 1e-7,
                            "fcg_max_iter": 80,
                            "fcg_hybrid_smooth": 1,
                        },
                    ),
                ]:
                    lsolver = LearnedPressureSolver(
                        best_model, best_mtype, gino_grid=gino_grid, device=device, **kw
                    )
                    ladder_eval[split_name][lv_name] = evaluate_solver_on_snapshots(
                        lsolver, sn_list, compute_spectra=(do_spec and lv_name != "L3_fcg")
                    )

            model_results[mid] = {
                "n_params": seed_runs[0]["n_params"],
                "val_energy_mean_std": [float(np.mean(en_vals)), float(np.std(en_vals))],
                "val_l2_mean_std": [float(np.mean(l2_vals)), float(np.std(l2_vals))],
                "val_res_mean_std": [float(np.mean(res_vals)), float(np.std(res_vals))],
                "beats_jacobi1_all_seeds": all(r["best_val"]["beats_jacobi1_energy"] for r in seed_runs),
                "ladder": ladder_eval,
            }
            results["phase5_6_models"] = model_results
            _save()
            tp = ladder_eval["test_param"]
            print(
                f"  {mid:10s} (params={seed_runs[0]['n_params']:6d}) | "
                f"val_en={np.mean(en_vals):.4f}±{np.std(en_vals):.4f} | "
                f"test_param L1 en={tp['L1_standalone']['median_energy_err']:.4f} "
                f"L2(ssor3) en={tp['L2_ssor3']['median_energy_err']:.4f} "
                f"L3(fcg) it={tp['L3_fcg']['median_iters']:.1f} t={tp['L3_fcg']['median_t_total_ms']:.1f}ms",
                flush=True,
            )

    # ---------------- Phase 6 (H1): Depth vs Graph Diameter Sweep ----------------
    if args.stage in ("all", "h1_sweep"):
        print("=== Phase 6 (H1): Depth vs Graph Diameter Sweep (M0_ff) ===", flush=True)
        diam_sets = [
            ("coarse", test_coarse_snaps[:10]),
            ("medium", test_param_snaps[:10]),
            ("fine", test_res_snaps[:10]),
        ]
        h1_sweep = {}
        for depth in tcfg["depth_sweep"]:
            d_cfg = {"id": f"m0_d{depth}", "name": "m0_ff", "hidden": 32, "depth": int(depth)}
            m_d, mt_d, _ = train_pressure_model(
                d_cfg,
                train_snaps,
                val_snaps,
                loss_type=best_loss,
                epochs=epochs,
                lr=lr,
                seed=0,
                gino_grid=gino_grid,
                device=device,
            )
            lsolver = LearnedPressureSolver(m_d, mt_d, level="standalone", device=device)
            row = {}
            for dname, sn_list in diam_sets:
                diam = graph_diameter(sn_list[0].A)
                ev = evaluate_solver_on_snapshots(lsolver, sn_list, compute_spectra=False)
                row[dname] = {
                    "diameter": int(diam),
                    "depth_over_diam": float(depth / max(diam, 1)),
                    "median_energy_err": ev["median_energy_err"],
                    "median_l2_err": ev["median_l2_err"],
                    "median_rel_res": ev["median_rel_res"],
                }
            h1_sweep[str(depth)] = row
            print(
                f"  depth={depth:2d} | "
                f"coarse(d={row['coarse']['diameter']:2d}) en={row['coarse']['median_energy_err']:.4f} | "
                f"med(d={row['medium']['diameter']:2d}) en={row['medium']['median_energy_err']:.4f} | "
                f"fine(d={row['fine']['diameter']:2d}) en={row['fine']['median_energy_err']:.4f}",
                flush=True,
            )
        results["phase6_h1_depth_vs_diameter"] = h1_sweep
        _save()

    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
