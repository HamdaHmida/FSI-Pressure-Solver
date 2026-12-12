"""Unit tests for classical baselines, FCG, neural pressure models (M0/M1/M2), and losses."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from fsilp.baselines.solvers import (
    amg_cg_solve,
    benchmark_classical_baselines,
    cg_solve,
    direct_spsolve,
    fcg_solve,
    ic_cg_solve,
    jacobi_smooth,
    jacobi_solve,
    ssor_smooth,
)
from fsilp.graphs.features import build_matrix_graph, graph_diameter
from fsilp.models.gino import GINOPressureModel
from fsilp.models.gnn import HierarchicalGNN, MatrixGraphGNN
from fsilp.models.guarantee import LearnedPressureSolver, prepare_model_batch
from fsilp.models.losses import compute_loss


def _make_2d_poisson_system(nx: int = 12, ny: int = 8):
    """Build a small 2D SPD grid Laplacian with Dirichlet BC on right boundary (x=L)."""
    xs = np.linspace(0.0, 2.5, nx)
    ys = np.linspace(0.0, 0.41, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    n = coords.shape[0]
    dx = 2.5 / (nx - 1)
    dy = 0.41 / (ny - 1)

    rows, cols, vals = [], [], []
    dir_mask = np.isclose(coords[:, 0], 2.5)
    bc_tags = np.zeros(n, dtype=np.int32)
    bc_tags[np.isclose(coords[:, 0], 0.0)] = 1
    bc_tags[dir_mask] = 2
    bc_tags[np.isclose(coords[:, 1], 0.0) | np.isclose(coords[:, 1], 0.41)] = 3

    for i in range(nx):
        for j in range(ny):
            k = i * ny + j
            if dir_mask[k]:
                rows.append(k)
                cols.append(k)
                vals.append(1.0)
                continue
            diag = 0.0
            for di, dj, w in [(-1, 0, dy / dx), (1, 0, dy / dx), (0, -1, dx / dy), (0, 1, dx / dy)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < nx and 0 <= nj < ny:
                    nb = ni * ny + nj
                    diag += w
                    if not dir_mask[nb]:
                        rows.append(k)
                        cols.append(nb)
                        vals.append(-w)
            rows.append(k)
            cols.append(k)
            vals.append(diag)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    rng = np.random.default_rng(7)
    b = rng.standard_normal(n) * (dx * dy)
    b[dir_mask] = 0.0
    volumes = np.full(n, dx * dy, dtype=np.float64)
    dir_dofs = np.where(dir_mask)[0].astype(np.int32)
    return A, b, coords, volumes, bc_tags, dir_dofs


def test_classical_baselines_and_fcg_convergence():
    A, b, *_ = _make_2d_poisson_system(14, 10)
    x_ref, info_lu = direct_spsolve(A, b)
    assert info_lu["rel_res"] < 1e-13

    x_cg, info_cg = cg_solve(A, b, rtol=1e-10)
    assert info_cg["rel_res"] < 1e-9
    assert np.allclose(x_cg, x_ref, rtol=1e-7)

    x_ic, info_ic = ic_cg_solve(A, b, rtol=1e-10)
    assert info_ic["rel_res"] < 1e-9
    assert info_ic["iters"] < info_cg["iters"]

    x_amg, info_amg = amg_cg_solve(A, b, rtol=1e-10)
    assert info_amg["rel_res"] < 1e-9
    assert info_amg["iters"] < info_cg["iters"]

    # Nonlinear preconditioner inside FCG must still converge to exact solution!
    inv_d = 1.0 / A.diagonal()

    def nonlinear_precond(r: np.ndarray) -> np.ndarray:
        return inv_d * r + 0.05 * np.tanh(inv_d * r)

    x_fcg, info_fcg = fcg_solve(A, b, precond_fn=nonlinear_precond, rtol=1e-9, max_iter=500)
    assert info_fcg["converged"]
    assert info_fcg["rel_res"] < 1e-8
    assert np.allclose(x_fcg, x_ref, rtol=1e-6)

    # Smoothers reduce residual
    x_j1 = jacobi_smooth(A, b, np.zeros_like(b), n_steps=5)
    x_s1 = ssor_smooth(A, b, np.zeros_like(b), n_steps=3)
    bn = np.linalg.norm(b)
    assert np.linalg.norm(A @ x_j1 - b) < bn
    assert np.linalg.norm(A @ x_s1 - b) < np.linalg.norm(A @ x_j1 - b)

    _, info_jac = jacobi_solve(A, b, rtol=1e-3, max_iter=500)
    assert info_jac["rel_res"] < 1.0

    bench = benchmark_classical_baselines(A, b, phi_prev=0.9 * x_ref, rtol=1e-8)
    assert bench["cg_warm"]["iters"] < bench["cg_zero"]["iters"]


def test_graph_features_normalization_and_diameter():
    A, b, coords, volumes, bc_tags, dir_dofs = _make_2d_poisson_system(12, 8)
    phi_ref, _ = direct_spsolve(A, b)
    g = build_matrix_graph(A, b, coords, volumes, bc_tags, dirichlet_dofs=dir_dofs, phi_ref=phi_ref)
    assert g["node_feats"].shape == (A.shape[0], 14)
    assert g["edge_feats"].shape[1] == 5
    # Linearity invariance check: A @ phi_hat == b_hat
    assert np.allclose(A @ g["phi_hat"], g["b_hat"], atol=1e-12)
    diam = graph_diameter(A)
    assert diam >= 10


@pytest.mark.parametrize(
    "loss_type", ["supervised", "residual", "energy", "grad_consistency", "supervised_grad", "energy_res"]
)
def test_all_losses_zero_at_exact_solution(loss_type: str):
    A, b, coords, volumes, bc_tags, dir_dofs = _make_2d_poisson_system(10, 6)
    phi_ref, _ = direct_spsolve(A, b)
    batch, _, _ = prepare_model_batch(
        A, b, coords, volumes, bc_tags, dirichlet_dofs=dir_dofs, phi_ref=phi_ref, model_type="m0"
    )
    loss_exact = compute_loss(
        batch["phi_hat"],
        batch["phi_hat"],
        batch["b_hat_f64"],
        batch["volumes"],
        batch["dir_mask"],
        batch["A_row"],
        batch["A_col"],
        batch["A_val"],
        loss_type=loss_type,
    )
    assert abs(float(loss_exact.item())) < 1e-10

    phi_pert = batch["phi_hat"] + 0.1 * torch.ones_like(batch["phi_hat"])
    loss_pert = compute_loss(
        phi_pert,
        batch["phi_hat"],
        batch["b_hat_f64"],
        batch["volumes"],
        batch["dir_mask"],
        batch["A_row"],
        batch["A_col"],
        batch["A_val"],
        loss_type=loss_type,
    )
    assert float(loss_pert.item()) > 1e-6


@pytest.mark.parametrize(
    "model,mtype",
    [
        (MatrixGraphGNN(hidden=16, depth=3, recurrent=False), "m0"),
        (MatrixGraphGNN(hidden=16, depth=3, recurrent=True), "m0"),
        (HierarchicalGNN(hidden=16, n_levels=2, pre_steps=1, coarse_steps=2, post_steps=1), "m1"),
        (GINOPressureModel(hidden=16, fno_layers=2, modes_x=6, modes_y=4, use_mesh_refinement=False), "m2"),
        (GINOPressureModel(hidden=16, fno_layers=2, modes_x=6, modes_y=4, use_mesh_refinement=True), "m2"),
    ],
)
def test_models_forward_backward_and_guarantee_ladder(model, mtype: str):
    A, b, coords, volumes, bc_tags, dir_dofs = _make_2d_poisson_system(12, 8)
    phi_ref, _ = direct_spsolve(A, b)
    batch, _, _ = prepare_model_batch(
        A,
        b,
        coords,
        volumes,
        bc_tags,
        dirichlet_dofs=dir_dofs,
        phi_ref=phi_ref,
        model_type=mtype,
        gino_grid=(16, 8),
    )
    out = model(batch)
    assert out.shape == (A.shape[0],)
    # Exact zero on Dirichlet DOFs
    assert torch.all(out[batch["dir_mask"]] == 0.0)
    # Differentiable backprop via energy loss
    loss = compute_loss(
        out.double(),
        batch["phi_hat"],
        batch["b_hat_f64"],
        batch["volumes"],
        batch["dir_mask"],
        batch["A_row"],
        batch["A_col"],
        batch["A_val"],
        loss_type="energy",
    )
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # Guarantee ladder Level 1, 2, 3
    meta = {"coords": coords, "volumes": volumes, "bc_tags": bc_tags, "dirichlet_dofs": dir_dofs}
    for lv in ("standalone", "smoother_k", "fcg_precond"):
        solver = LearnedPressureSolver(
            model, mtype, level=lv, k_smooth=2, fcg_rtol=1e-7, fcg_max_iter=150, gino_grid=(16, 8)
        )
        phi_hat, info = solver(A, b, meta)
        assert np.all(np.isfinite(phi_hat))
        if lv == "fcg_precond":
            assert info["rel_res"] < 1e-6, f"FCG failed for {mtype}: {info}"
