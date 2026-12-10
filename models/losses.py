"""Volume-weighted loss functions for training learned pressure solvers (Phase 5).

Compare separately:
  1. supervised:       volume-weighted L2 error ||phi_pred - phi_ref||_V^2 / ||phi_ref||_V^2
  2. residual:         FEM dual L2 residual ||A phi_pred - b||_{V^{-1}}^2 / ||b||_{V^{-1}}^2
  3. energy:           variational energy (0.5 phi^T A phi - b^T phi) shifted by exact energy
                       (equivalently 0.5 ||phi - phi*||_A^2 without needing labels during backprop!)
  4. grad_consistency: exact H^1 seminorm error (phi_pred - phi_ref)^T A (phi_pred - phi_ref)
                       normalized by phi_ref^T A phi_ref
  5. combined:         supervised + lambda_grad * grad_consistency + lambda_res * residual
"""

from __future__ import annotations

import torch


def sparse_matvec(row: torch.Tensor, col: torch.Tensor, val: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Differentiable sparse matrix-vector product y = A x for COO tensors."""
    y = torch.zeros_like(x)
    y.index_add_(0, row, val * x[col])
    return y


def compute_loss(
    phi_pred: torch.Tensor,
    phi_ref: torch.Tensor,
    b_hat: torch.Tensor,
    volumes: torch.Tensor,
    dir_mask: torch.Tensor,
    A_row: torch.Tensor,
    A_col: torch.Tensor,
    A_val: torch.Tensor,
    loss_type: str = "energy",
    grad_weight: float = 0.5,
    res_weight: float = 0.05,
) -> torch.Tensor:
    """Compute selected volume-weighted loss on a single normalized system (A, b_hat)."""
    active = ~dir_mask
    v = torch.clamp(volumes, min=1e-18)
    # Enforce exact zero on Dirichlet DOFs before loss evaluation
    phi = torch.where(dir_mask, torch.zeros_like(phi_pred), phi_pred)
    Aphi = sparse_matvec(A_row, A_col, A_val, phi)

    if loss_type == "supervised":
        diff = phi[active] - phi_ref[active]
        num = torch.sum(v[active] * diff * diff)
        den = torch.sum(v[active] * phi_ref[active] * phi_ref[active]).clamp(min=1e-18)
        return num / den

    if loss_type == "residual":
        res = Aphi[active] - b_hat[active]
        num = torch.sum((res * res) / v[active])
        den = torch.sum((b_hat[active] * b_hat[active]) / v[active]).clamp(min=1e-18)
        return num / den

    if loss_type == "energy":
        # J(phi) = 0.5 phi^T A phi - b^T phi. Notice J(phi) - J(phi*) = 0.5 ||phi - phi*||_A^2 >= 0,
        # and J(phi*) = -0.5 b^T phi* < 0. Scaling by 0.5 * |b^T phi*| keeps loss O(1) and >= 0!
        # Importantly, grad_phi J(phi) = A phi - b requires NO ground-truth label phi*!
        j_pred = 0.5 * torch.dot(phi, Aphi) - torch.dot(b_hat, phi)
        j_star = -0.5 * torch.dot(b_hat, phi_ref).detach()
        denom = torch.abs(j_star).clamp(min=1e-18)
        return (j_pred - j_star) / denom

    if loss_type == "grad_consistency":
        diff = phi - phi_ref
        Adiff = sparse_matvec(A_row, A_col, A_val, diff)
        Aref = sparse_matvec(A_row, A_col, A_val, phi_ref)
        num = torch.dot(diff, Adiff)
        den = torch.dot(phi_ref, Aref).clamp(min=1e-18)
        return num / den

    if loss_type == "supervised_grad":
        l_sup = compute_loss(phi_pred, phi_ref, b_hat, volumes, dir_mask, A_row, A_col, A_val, "supervised")
        l_grd = compute_loss(
            phi_pred, phi_ref, b_hat, volumes, dir_mask, A_row, A_col, A_val, "grad_consistency"
        )
        return l_sup + grad_weight * l_grd

    if loss_type == "energy_res":
        l_en = compute_loss(phi_pred, phi_ref, b_hat, volumes, dir_mask, A_row, A_col, A_val, "energy")
        l_res = compute_loss(phi_pred, phi_ref, b_hat, volumes, dir_mask, A_row, A_col, A_val, "residual")
        return l_en + res_weight * l_res

    raise ValueError(f"Unknown loss_type: {loss_type!r}")
