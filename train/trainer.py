"""Config-driven training pipeline for M0 (FF & Recurrent GNN), M1 (Hierarchical GNN), M2 (GINO).

Supports comparing all Phase 5 volume-weighted losses separately (supervised, residual,
energy, grad_consistency, combined), multi-seed logging, and the Phase 5 gate check
(beats a single damped Jacobi sweep on small meshes before scaling up).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from baselines.solvers import jacobi_smooth
from common.seeding import set_seed
from data.dataset import PressureSnapshot
from models.gino import GINOPressureModel
from models.gnn import HierarchicalGNN, MatrixGraphGNN
from models.guarantee import prepare_model_batch
from models.losses import compute_loss


def build_model(model_cfg: dict) -> tuple[nn.Module, str]:
    """Instantiate M0 / M0_rec / M1 / M2 / M2_refine from a config dict."""
    name = model_cfg["name"]
    hidden = int(model_cfg.get("hidden", 40))
    if name == "m0_ff":
        return (
            MatrixGraphGNN(hidden=hidden, depth=int(model_cfg.get("depth", 6)), recurrent=False),
            "m0",
        )
    if name == "m0_rec":
        return (
            MatrixGraphGNN(hidden=hidden, depth=int(model_cfg.get("depth", 6)), recurrent=True),
            "m0",
        )
    if name == "m1_hier":
        return (
            HierarchicalGNN(
                hidden=hidden,
                n_levels=int(model_cfg.get("n_levels", 3)),
                pre_steps=int(model_cfg.get("pre_steps", 2)),
                coarse_steps=int(model_cfg.get("coarse_steps", 4)),
                post_steps=int(model_cfg.get("post_steps", 2)),
            ),
            "m1",
        )
    if name == "m2_gino":
        return (
            GINOPressureModel(
                hidden=hidden,
                fno_layers=int(model_cfg.get("fno_layers", 3)),
                modes_x=int(model_cfg.get("modes_x", 12)),
                modes_y=int(model_cfg.get("modes_y", 6)),
                use_mesh_refinement=bool(model_cfg.get("use_mesh_refinement", False)),
                refine_layers=int(model_cfg.get("refine_layers", 2)),
            ),
            "m2",
        )
    raise ValueError(f"Unknown model name: {name!r}")


def precache_batches(
    snaps: list[PressureSnapshot],
    model_type: str,
    gino_grid: tuple[int, int] = (48, 16),
    device: str = "cpu",
) -> list[tuple[dict, float, PressureSnapshot]]:
    """Pre-compute graph / AMG / GINO tensors for fast multi-epoch training."""
    cached = []
    for sn in snaps:
        batch, scale, _ = prepare_model_batch(
            sn.A,
            sn.b,
            sn.coords,
            sn.volumes,
            sn.bc_tags,
            dirichlet_dofs=sn.dirichlet_dofs,
            phi_ref=sn.phi,
            model_type=model_type,
            gino_grid=gino_grid,
            device=device,
        )
        cached.append((batch, scale, sn))
    return cached


@torch.no_grad()
def evaluate_batches(
    model: nn.Module,
    cached: list[tuple[dict, float, PressureSnapshot]],
) -> dict[str, float]:
    """Evaluate volume-weighted L2 error, energy-norm error, relative residual vs 1 Jacobi sweep."""
    model.eval()
    rel_res_list, l2_err_list, en_err_list = [], [], []
    jac_res_list, jac_en_list = [], []

    for batch, scale, sn in cached:
        phi_hat = model(batch).detach().cpu().numpy().astype(np.float64)
        phi_pred = scale * phi_hat
        bn = max(float(np.linalg.norm(sn.b)), 1e-30)
        rel_res_list.append(float(np.linalg.norm(sn.A @ phi_pred - sn.b) / bn))

        diff = phi_pred - sn.phi
        v = np.maximum(sn.volumes, 1e-18)
        l2_err = float(np.sqrt(np.sum(v * diff**2) / max(float(np.sum(v * sn.phi**2)), 1e-30)))
        en_err = float(
            np.sqrt(max(float(diff @ (sn.A @ diff)), 0.0) / max(float(sn.phi @ (sn.A @ sn.phi)), 1e-30))
        )
        l2_err_list.append(l2_err)
        en_err_list.append(en_err)

        # Single damped Jacobi sweep baseline from zero initial guess
        phi_j1 = jacobi_smooth(sn.A, sn.b, np.zeros_like(sn.b), n_steps=1)
        diff_j1 = phi_j1 - sn.phi
        jac_res_list.append(float(np.linalg.norm(sn.A @ phi_j1 - sn.b) / bn))
        jac_en_list.append(
            float(
                np.sqrt(
                    max(float(diff_j1 @ (sn.A @ diff_j1)), 0.0) / max(float(sn.phi @ (sn.A @ sn.phi)), 1e-30)
                )
            )
        )

    med_res = float(np.median(rel_res_list))
    med_en = float(np.median(en_err_list))
    med_jac_res = float(np.median(jac_res_list))
    med_jac_en = float(np.median(jac_en_list))
    return {
        "median_rel_res": med_res,
        "mean_rel_res": float(np.mean(rel_res_list)),
        "median_l2_err": float(np.median(l2_err_list)),
        "median_energy_err": med_en,
        "jacobi1_median_rel_res": med_jac_res,
        "jacobi1_median_energy_err": med_jac_en,
        "beats_jacobi1_energy": med_en < med_jac_en,
        "beats_jacobi1_res": med_res < med_jac_res,
    }


def train_pressure_model(
    model_cfg: dict,
    train_snaps: list[PressureSnapshot],
    val_snaps: list[PressureSnapshot],
    loss_type: str = "energy",
    epochs: int = 35,
    lr: float = 2e-3,
    weight_decay: float = 1e-5,
    seed: int = 0,
    gino_grid: tuple[int, int] = (48, 16),
    device: str = "cpu",
    save_path: str | Path | None = None,
) -> tuple[nn.Module, str, dict]:
    """Train one model with a specified loss and seed; return best-val model & history."""
    rng = set_seed(seed, deterministic_torch=False)
    model, model_type = build_model(model_cfg)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_cached = precache_batches(train_snaps, model_type, gino_grid=gino_grid, device=device)
    val_cached = precache_batches(val_snaps, model_type, gino_grid=gino_grid, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

    best_val_en = float("inf")
    best_state = None
    train_losses: list[float] = []
    val_history: list[dict] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_cached))
        ep_loss = 0.0
        for idx in order:
            batch, _, _ = train_cached[int(idx)]
            opt.zero_grad()
            phi_pred = model(batch).double()
            loss = compute_loss(
                phi_pred,
                batch["phi_hat"],
                batch["b_hat_f64"],
                batch["volumes"],
                batch["dir_mask"],
                batch["A_row"],
                batch["A_col"],
                batch["A_val"],
                loss_type=loss_type,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            ep_loss += float(loss.item())
        sched.step()
        train_losses.append(ep_loss / max(len(train_cached), 1))

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            vm = evaluate_batches(model, val_cached)
            vm["epoch"] = ep
            vm["train_loss"] = train_losses[-1]
            val_history.append(vm)
            if vm["median_energy_err"] < best_val_en:
                best_val_en = vm["median_energy_err"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    final_val = evaluate_batches(model, val_cached)

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "model_cfg": model_cfg, "model_type": model_type}, p)

    summary = {
        "model_cfg": model_cfg,
        "model_type": model_type,
        "loss_type": loss_type,
        "seed": seed,
        "n_params": n_params,
        "epochs": epochs,
        "train_time_s": train_time,
        "final_train_loss": train_losses[-1],
        "best_val": final_val,
        "val_history": val_history,
    }
    return model, model_type, summary
