"""M2: GINO-style pressure operator (Li et al. NeurIPS 2023 adapted to 2D ALE pressure PDE).

Architecture:
  1. Radius-graph encoder (GNO): maps irregular moving-mesh nodes (x_i, y_i) + features
     onto a regular 2D latent grid (nx, ny) spanning [0, L] x [0, H].
  2. Latent 2D FNO processor: concatenates the moving-geometry SDF channel + grid coordinates
     and applies spectral convolution layers (truncated Fourier modes kx, ky) globally.
  3. Radius-graph decoder (GNO): maps latent grid features back to irregular mesh nodes.
  4. Optional mesh-edge refinement GNN layers (``use_mesh_refinement=True/False``) to
     directly ablate H2 (high-frequency & near-wall recovery on top of low-pass FNO).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from fsilp.graphs.features import compute_grid_sdf
from fsilp.models.gnn import MPBlock


def build_gino_geometry(
    coords: np.ndarray,
    bc_tags: np.ndarray,
    nx: int = 48,
    ny: int = 16,
    L: float = 2.5,
    H: float = 0.41,
    radius: float | None = None,
    k_fallback: int = 4,
) -> dict[str, np.ndarray]:
    """Build radius-graph encoder/decoder edges and latent-grid SDF for one mesh snapshot."""
    xs = np.linspace(0.0, L, nx)
    ys = np.linspace(0.0, H, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    grid_xy = np.stack([gx, gy], axis=-1)  # (nx, ny, 2)
    grid_pts = grid_xy.reshape(-1, 2)
    n_grid = grid_pts.shape[0]
    n_mesh = coords.shape[0]

    dx = L / max(nx - 1, 1)
    dy = H / max(ny - 1, 1)
    rad = float(radius) if radius is not None else float(1.6 * np.hypot(dx, dy))

    # Encoder: mesh nodes -> grid nodes within radius (with k-NN fallback if empty)
    mesh_tree = cKDTree(coords)
    enc_lists = mesh_tree.query_ball_point(grid_pts, r=rad)
    enc_src, enc_dst = [], []
    for g_idx, nbrs in enumerate(enc_lists):
        if len(nbrs) == 0:
            _, idx = mesh_tree.query(grid_pts[g_idx], k=min(k_fallback, n_mesh))
            nbrs = np.atleast_1d(idx).tolist()
        enc_src.extend(nbrs)
        enc_dst.extend([g_idx] * len(nbrs))
    enc_src_a = np.asarray(enc_src, dtype=np.int64)
    enc_dst_a = np.asarray(enc_dst, dtype=np.int64)
    enc_dxy = (grid_pts[enc_dst_a] - coords[enc_src_a]).astype(np.float32)
    enc_dist = np.linalg.norm(enc_dxy, axis=1, keepdims=True)
    enc_ef = np.hstack([enc_dxy, enc_dist])

    # Decoder: grid nodes -> mesh nodes within radius (with k-NN fallback)
    grid_tree = cKDTree(grid_pts)
    dec_lists = grid_tree.query_ball_point(coords, r=rad)
    dec_src, dec_dst = [], []
    for m_idx, nbrs in enumerate(dec_lists):
        if len(nbrs) == 0:
            _, idx = grid_tree.query(coords[m_idx], k=min(k_fallback, n_grid))
            nbrs = np.atleast_1d(idx).tolist()
        dec_src.extend(nbrs)
        dec_dst.extend([m_idx] * len(nbrs))
    dec_src_a = np.asarray(dec_src, dtype=np.int64)
    dec_dst_a = np.asarray(dec_dst, dtype=np.int64)
    dec_dxy = (coords[dec_dst_a] - grid_pts[dec_src_a]).astype(np.float32)
    dec_dist = np.linalg.norm(dec_dxy, axis=1, keepdims=True)
    dec_ef = np.hstack([dec_dxy, dec_dist])

    sdf = compute_grid_sdf(grid_xy, coords, bc_tags, L=L, H=H).astype(np.float32)
    grid_geom = np.stack([gx / L, gy / H, sdf], axis=-1).astype(np.float32)  # (nx, ny, 3)

    return {
        "nx": np.array(nx, dtype=np.int64),
        "ny": np.array(ny, dtype=np.int64),
        "enc_edge_index": np.vstack([enc_src_a, enc_dst_a]),
        "enc_edge_feats": enc_ef,
        "dec_edge_index": np.vstack([dec_src_a, dec_dst_a]),
        "dec_edge_feats": dec_ef,
        "grid_geom": grid_geom,
    }


class SpectralConv2d(nn.Module):
    """2D Fourier layer keeping ``modes_x`` and ``modes_y`` lowest frequencies."""

    def __init__(self, width: int, modes_x: int, modes_y: int) -> None:
        super().__init__()
        self.width = width
        self.modes_x = modes_x
        self.modes_y = modes_y
        scale = 1.0 / (width * width)
        self.w1 = nn.Parameter(scale * torch.randn(width, width, modes_x, modes_y, 2))
        self.w2 = nn.Parameter(scale * torch.randn(width, width, modes_x, modes_y, 2))

    @staticmethod
    def _cmul(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # a: (B, C_in, mx, my) complex, w: (C_in, C_out, mx, my) complex
        return torch.einsum("bixy,ioxy->boxy", a, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, nx, ny)
        nx, ny = x.shape[-2], x.shape[-1]
        x_ft = torch.fft.rfft2(x, norm="ortho")
        mx = min(self.modes_x, nx // 2)
        my = min(self.modes_y, ny // 2 + 1)

        out_ft = torch.zeros_like(x_ft)
        w1 = torch.view_as_complex(self.w1[:, :, :mx, :my].contiguous())
        w2 = torch.view_as_complex(self.w2[:, :, :mx, :my].contiguous())
        out_ft[:, :, :mx, :my] = self._cmul(x_ft[:, :, :mx, :my], w1)
        out_ft[:, :, -mx:, :my] = self._cmul(x_ft[:, :, -mx:, :my], w2)
        return torch.fft.irfft2(out_ft, s=(nx, ny), norm="ortho")


class FNO2dBlock(nn.Module):
    def __init__(self, width: int, modes_x: int, modes_y: int) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, modes_x, modes_y)
        self.pointwise = nn.Conv2d(width, width, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=min(8, width), num_channels=width)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.act(self.spectral(x) + self.pointwise(x)))


class BipartiteGNO(nn.Module):
    """Local kernel-integral GNO layer between source and target point sets."""

    def __init__(self, in_dim: int, out_dim: int, edge_dim: int = 3) -> None:
        super().__init__()
        self.kernel_mlp = nn.Sequential(
            nn.Linear(in_dim + edge_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.weight_mlp = nn.Sequential(
            nn.Linear(edge_dim, out_dim // 2),
            nn.GELU(),
            nn.Linear(out_dim // 2, 1),
        )

    def forward(
        self,
        h_src: torch.Tensor,
        edge_index: torch.Tensor,
        edge_feats: torch.Tensor,
        n_dst: int,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        msg = self.kernel_mlp(torch.cat([h_src[src], edge_feats], dim=-1))
        w = torch.sigmoid(self.weight_mlp(edge_feats)) + 1e-4
        out = torch.zeros((n_dst, msg.shape[1]), dtype=msg.dtype, device=msg.device)
        wsum = torch.zeros((n_dst, 1), dtype=msg.dtype, device=msg.device)
        out.index_add_(0, dst, w * msg)
        wsum.index_add_(0, dst, w)
        return out / wsum.clamp(min=1e-6)


class GINOPressureModel(nn.Module):
    """M2: GINO-style model (GNO encoder -> FNO + SDF on latent grid -> GNO decoder [+ mesh GNN])."""

    def __init__(
        self,
        node_in: int = 14,
        edge_in: int = 5,
        hidden: int = 40,
        fno_layers: int = 3,
        modes_x: int = 12,
        modes_y: int = 6,
        use_mesh_refinement: bool = False,
        refine_layers: int = 2,
    ) -> None:
        super().__init__()
        self.use_mesh_refinement = bool(use_mesh_refinement)
        self.node_enc = nn.Sequential(nn.Linear(node_in, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.gno_enc = BipartiteGNO(hidden, hidden, edge_dim=3)
        self.grid_lift = nn.Conv2d(hidden + 3, hidden, kernel_size=1)
        self.fno_blocks = nn.ModuleList(
            [FNO2dBlock(hidden, modes_x=modes_x, modes_y=modes_y) for _ in range(fno_layers)]
        )
        self.gno_dec = BipartiteGNO(hidden, hidden, edge_dim=3)
        self.fuse = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU())

        if self.use_mesh_refinement:
            self.edge_enc = nn.Sequential(nn.Linear(edge_in, hidden), nn.GELU(), nn.Linear(hidden, hidden))
            self.refine_blocks = nn.ModuleList([MPBlock(hidden, hidden) for _ in range(refine_layers)])

        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        x = batch["node_feats"]
        dir_mask = batch["dir_mask"]
        b_hat = batch["b_hat"]
        diag = batch["diag"].clamp(min=1e-18)
        nx = int(batch["nx"])
        ny = int(batch["ny"])

        h_mesh = self.node_enc(x)
        # 1. Mesh -> regular latent grid
        h_grid_flat = self.gno_enc(h_mesh, batch["enc_edge_index"], batch["enc_edge_feats"], nx * ny)
        h_grid = h_grid_flat.view(nx, ny, -1)
        grid_in = torch.cat([h_grid, batch["grid_geom"]], dim=-1)  # (nx, ny, hidden+3)
        grid_t = grid_in.permute(2, 0, 1).unsqueeze(0)  # (1, C, nx, ny)
        grid_t = self.grid_lift(grid_t)

        # 2. Global FNO layers on latent grid
        for blk in self.fno_blocks:
            grid_t = blk(grid_t)

        # 3. Regular latent grid -> mesh
        h_grid_out = grid_t.squeeze(0).permute(1, 2, 0).reshape(nx * ny, -1)
        h_dec = self.gno_dec(h_grid_out, batch["dec_edge_index"], batch["dec_edge_feats"], h_mesh.shape[0])
        h = self.fuse(torch.cat([h_mesh, h_dec], dim=-1))

        # 4. Optional local mesh-edge refinement (ablation target for H2)
        if self.use_mesh_refinement:
            e = self.edge_enc(batch["edge_feats"])
            for blk in self.refine_blocks:
                h = blk(h, batch["edge_index"], e)

        phi = 0.01 * self.head(h).squeeze(-1) + (b_hat / diag)
        return torch.where(dir_mask, torch.zeros_like(phi), phi)
