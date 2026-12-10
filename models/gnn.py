"""M0 (Matrix-Graph GNN: feed-forward & recurrent residual) and M1 (Hierarchical AMG GNN).

Pure PyTorch (no external PyG dependency) using scatter index_add_ so it runs identically
on CPU and GPU and stays lightweight and reproducible.
"""

from __future__ import annotations

import numpy as np
import pyamg
import scipy.sparse as sp
import torch
import torch.nn as nn


class MPBlock(nn.Module):
    """Edge-conditioned message-passing block with residual connection and LayerNorm."""

    def __init__(self, hidden: int, edge_dim: int) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_feats: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        m_in = torch.cat([h[src], h[dst], edge_feats], dim=-1)
        m = self.msg_mlp(m_in)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, m)
        deg = torch.zeros((h.shape[0], 1), dtype=h.dtype, device=h.device)
        deg.index_add_(0, dst, torch.ones((dst.shape[0], 1), dtype=h.dtype, device=h.device))
        agg = agg / deg.clamp(min=1.0)
        return self.norm(h + self.upd_mlp(torch.cat([h, agg], dim=-1)))


class MatrixGraphGNN(nn.Module):
    """M0: Matrix-graph GNN in feed-forward or recurrent residual (weight-tied) mode.

    In recurrent mode (``recurrent=True``), the same MPBlock is applied ``depth`` times
    and injects the current residual (b_hat - A phi) / diag(A) at each recurrent step,
    mimicking a learned stationary iterator with O(1) parameter count vs depth.
    """

    def __init__(
        self,
        node_in: int = 14,
        edge_in: int = 5,
        hidden: int = 48,
        depth: int = 6,
        recurrent: bool = False,
    ) -> None:
        super().__init__()
        self.depth = int(depth)
        self.recurrent = bool(recurrent)
        self.node_enc = nn.Sequential(nn.Linear(node_in, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.edge_enc = nn.Sequential(nn.Linear(edge_in, hidden), nn.GELU(), nn.Linear(hidden, hidden))

        if self.recurrent:
            self.block = MPBlock(hidden, hidden)
            self.res_inject = nn.Linear(2, hidden)  # [100*current_phi, 100*jacobi_res]
            self.step_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.step_head[-1].weight)
            nn.init.zeros_(self.step_head[-1].bias)
        else:
            self.blocks = nn.ModuleList([MPBlock(hidden, hidden) for _ in range(self.depth)])
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        x = batch["node_feats"]
        edge_index = batch["edge_index"]
        edge_feats = batch["edge_feats"]
        dir_mask = batch["dir_mask"]
        b_hat = batch["b_hat"]
        diag = batch["diag"].clamp(min=1e-18)

        h = self.node_enc(x)
        e = self.edge_enc(edge_feats)

        if not self.recurrent:
            for blk in self.blocks:
                h = blk(h, edge_index, e)
            # Scale head to O(1e-2) matching physical scale of normalized phi_hat
            phi = 0.01 * self.head(h).squeeze(-1) + (b_hat / diag)
            return torch.where(dir_mask, torch.zeros_like(phi), phi)

        # Recurrent residual refinement: phi_{k+1} = phi_k + delta_k
        A_row, A_col, A_val = batch["A_row"], batch["A_col"], batch["A_val"].to(b_hat.dtype)
        phi = torch.where(dir_mask, torch.zeros_like(b_hat), (2.0 / 3.0) * (b_hat / diag))
        for _ in range(self.depth):
            Aphi = torch.zeros_like(phi)
            Aphi.index_add_(0, A_row, A_val * phi[A_col])
            r_jac = (b_hat - Aphi) / diag
            r_jac = torch.where(dir_mask, torch.zeros_like(r_jac), r_jac)
            h = h + self.res_inject(100.0 * torch.stack([phi, r_jac], dim=-1))
            h = self.block(h, edge_index, e)
            dphi = 0.01 * self.step_head(h).squeeze(-1)
            phi = torch.where(dir_mask, torch.zeros_like(phi), phi + dphi + 0.5 * r_jac)
        return phi


def build_amg_coarsening_levels(A: sp.csr_matrix, max_levels: int = 3) -> list[dict]:
    """Build AMG-style aggregation hierarchy (prolongators P and coarse operators A_c)."""
    ml = pyamg.smoothed_aggregation_solver(A, max_levels=max_levels, max_coarse=32)
    levels = []
    for lv_idx, lv in enumerate(ml.levels):
        Ai = lv.A.tocsr()
        diag = np.maximum(Ai.diagonal(), 1e-18)
        A_coo = Ai.tocoo()
        off = A_coo.row != A_coo.col
        src = A_coo.row[off].astype(np.int64)
        dst = A_coo.col[off].astype(np.int64)
        a_ij = A_coo.data[off]
        a_norm = a_ij / np.sqrt(diag[src] * diag[dst])
        ef = np.column_stack([a_ij.astype(np.float32), a_norm.astype(np.float32)])
        entry = {
            "n": Ai.shape[0],
            "edge_index": np.vstack([src, dst]),
            "edge_feats": ef,
            "diag": diag.astype(np.float32),
        }
        if lv_idx < len(ml.levels) - 1:
            P = lv.P.tocoo()
            entry["P_row"] = P.row.astype(np.int64)
            entry["P_col"] = P.col.astype(np.int64)
            entry["P_val"] = P.data.astype(np.float32)
            entry["n_coarse"] = P.shape[1]
        levels.append(entry)
    return levels


def _spmm(
    row: torch.Tensor,
    col: torch.Tensor,
    val: torch.Tensor,
    X: torch.Tensor,
    n_out: int,
) -> torch.Tensor:
    """Sparse matrix (n_out, n_in) times dense (n_in, C)."""
    out = torch.zeros((n_out, X.shape[1]), dtype=X.dtype, device=X.device)
    out.index_add_(0, row, val.unsqueeze(-1) * X[col])
    return out


class HierarchicalGNN(nn.Module):
    """M1: AMG-coarsened Graph U-Net (V-cycle message passing across algebraic scales)."""

    def __init__(
        self,
        node_in: int = 14,
        edge_in: int = 5,
        hidden: int = 48,
        n_levels: int = 3,
        pre_steps: int = 2,
        coarse_steps: int = 4,
        post_steps: int = 2,
    ) -> None:
        super().__init__()
        self.n_levels = int(n_levels)
        self.node_enc = nn.Sequential(nn.Linear(node_in, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.fine_edge_enc = nn.Sequential(nn.Linear(edge_in, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.coarse_edge_enc = nn.Sequential(nn.Linear(2, hidden), nn.GELU(), nn.Linear(hidden, hidden))

        self.down_blocks = nn.ModuleList(
            [nn.ModuleList([MPBlock(hidden, hidden) for _ in range(pre_steps)]) for _ in range(n_levels)]
        )
        self.coarse_blocks = nn.ModuleList([MPBlock(hidden, hidden) for _ in range(coarse_steps)])
        self.up_blocks = nn.ModuleList(
            [nn.ModuleList([MPBlock(hidden, hidden) for _ in range(post_steps)]) for _ in range(n_levels)]
        )
        self.skip_merge = nn.ModuleList([nn.Linear(2 * hidden, hidden) for _ in range(n_levels)])
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, batch: dict) -> torch.Tensor:
        x = batch["node_feats"]
        dir_mask = batch["dir_mask"]
        b_hat = batch["b_hat"]
        diag = batch["diag"].clamp(min=1e-18)
        amg_levels: list[dict[str, torch.Tensor]] = batch["amg_levels"]

        h = self.node_enc(x)
        fine_e = self.fine_edge_enc(batch["edge_feats"])
        num_lv = min(len(amg_levels), self.n_levels)

        skips: list[torch.Tensor] = []
        edge_embs: list[torch.Tensor] = []
        edge_indices: list[torch.Tensor] = []

        # Downward V-cycle (pre-smoothing + restriction R = P^T)
        for lv in range(num_lv):
            ei = batch["edge_index"] if lv == 0 else amg_levels[lv]["edge_index"]
            ee = fine_e if lv == 0 else self.coarse_edge_enc(amg_levels[lv]["edge_feats"])
            edge_indices.append(ei)
            edge_embs.append(ee)
            for blk in self.down_blocks[lv]:
                h = blk(h, ei, ee)
            if lv < num_lv - 1:
                skips.append(h)
                # Restrict: h_c = P^T h_f, normalized by column sum of |P|
                P_row = amg_levels[lv]["P_row"]
                P_col = amg_levels[lv]["P_col"]
                P_val = amg_levels[lv]["P_val"]
                n_c = int(amg_levels[lv]["n_coarse"])
                h_c = _spmm(P_col, P_row, P_val, h, n_c)
                w_c = torch.zeros((n_c, 1), dtype=h.dtype, device=h.device)
                w_c.index_add_(0, P_col, torch.abs(P_val).unsqueeze(-1))
                h = h_c / w_c.clamp(min=1e-6)

        # Coarsest-level global propagation
        ei_c = edge_indices[-1]
        ee_c = edge_embs[-1]
        for blk in self.coarse_blocks:
            h = blk(h, ei_c, ee_c)

        # Upward V-cycle (prolongation P + skip fusion + post-smoothing)
        for lv in range(num_lv - 2, -1, -1):
            P_row = amg_levels[lv]["P_row"]
            P_col = amg_levels[lv]["P_col"]
            P_val = amg_levels[lv]["P_val"]
            n_f = int(amg_levels[lv]["n"])
            h_up = _spmm(P_row, P_col, P_val, h, n_f)
            h = self.skip_merge[lv](torch.cat([skips[lv], h_up], dim=-1))
            for blk in self.up_blocks[lv]:
                h = blk(h, edge_indices[lv], edge_embs[lv])

        phi = 0.01 * self.head(h).squeeze(-1) + (b_hat / diag)
        return torch.where(dir_mask, torch.zeros_like(phi), phi)
