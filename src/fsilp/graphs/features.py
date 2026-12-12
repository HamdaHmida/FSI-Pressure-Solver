"""Graph construction, wall distance, and volume-weighted normalization for pressure systems.

Converts an extracted sparse SPD pressure system (A, b, coords, volumes, bc_tags) into:
  - Normalized linear system (A, b_hat, phi_hat, scale) using the resolution-invariant
    FEM L2 norm of the RHS density:  scale = sqrt(sum_i b_i^2 / V_i).
    Because A * phi = b is linear, A * (phi / scale) = b / scale holds identically, and
    scale = ||f_h||_{L2(Omega)} is O(1) independent of mesh resolution h.
  - Node features: [b_hat_density, log(V), bc_one_hot(6), wall_dist, log(diag(A)), is_dirichlet]
  - Edge features: [A_ij, A_ij / sqrt(A_ii A_jj), dx, dy, dist]
  - Radius-graph / bilinear mapping for GINO latent regular grid + SDF channel.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from fsilp.fsi_solver.meshes import TAG_CYLINDER, TAG_INTERFACE, TAG_OUTLET, TAG_WALLS

NUM_BC_CLASSES = 6  # 0=interior, 1=inlet, 2=outlet, 3=walls, 4=cylinder, 5=interface


def compute_wall_distance(coords: np.ndarray, bc_tags: np.ndarray) -> np.ndarray:
    """Euclidean distance from every pressure node to nearest wall / cylinder / FSI interface."""
    wall_mask = np.isin(bc_tags, [TAG_WALLS, TAG_CYLINDER, TAG_INTERFACE])
    if not np.any(wall_mask):
        return np.zeros(coords.shape[0], dtype=np.float64)
    tree = cKDTree(coords[wall_mask])
    dists, _ = tree.query(coords)
    return dists.astype(np.float64)


def compute_grid_sdf(
    grid_xy: np.ndarray,
    coords: np.ndarray,
    bc_tags: np.ndarray,
    L: float = 2.5,
    H: float = 0.41,
) -> np.ndarray:
    """Approximate signed distance function on a regular latent grid (nx, ny, 2).

    Positive inside the fluid channel outside the obstacle, negative inside solid/outside walls.
    Computed from the moving fluid boundary nodes (walls, cylinder, deformed FSI interface).
    """
    pts = grid_xy.reshape(-1, 2)
    wall_mask = np.isin(bc_tags, [TAG_WALLS, TAG_CYLINDER, TAG_INTERFACE])
    if not np.any(wall_mask):
        return np.zeros(grid_xy.shape[:2], dtype=np.float64)

    wall_tree = cKDTree(coords[wall_mask])
    d_wall, _ = wall_tree.query(pts)

    # Determine inside-fluid vs inside-obstacle: distance to nearest fluid mesh node vs local spacing
    all_tree = cKDTree(coords)
    d_fluid, nn_idx = all_tree.query(pts)
    # Estimate local spacing around nearest fluid node (distance to its 2nd nearest neighbor)
    d2, _ = all_tree.query(coords[nn_idx], k=2)
    local_h = np.maximum(d2[:, 1], 1e-4)

    outside_channel = (pts[:, 0] < 0.0) | (pts[:, 0] > L) | (pts[:, 1] < 0.0) | (pts[:, 1] > H)
    inside_obstacle = d_fluid > 1.25 * local_h
    sign = np.where(outside_channel | inside_obstacle, -1.0, 1.0)
    return (sign * d_wall).reshape(grid_xy.shape[:2])


def normalize_rhs(
    b: np.ndarray, volumes: np.ndarray, dirichlet_mask: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Scale b by its resolution-invariant FEM L2 density norm sqrt(sum b_i^2 / V_i)."""
    v_safe = np.maximum(volumes, 1e-18)
    if dirichlet_mask is not None:
        active = ~dirichlet_mask
        scale = float(np.sqrt(np.sum((b[active] ** 2) / v_safe[active])))
    else:
        scale = float(np.sqrt(np.sum((b**2) / v_safe)))
    scale = max(scale, 1e-30)
    return b / scale, scale


def build_matrix_graph(
    A: sp.csr_matrix,
    b: np.ndarray,
    coords: np.ndarray,
    volumes: np.ndarray,
    bc_tags: np.ndarray,
    dirichlet_dofs: np.ndarray | None = None,
    phi_ref: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build node & edge feature tensors from a sparse SPD pressure system (A, b)."""
    n = A.shape[0]
    dir_mask = np.zeros(n, dtype=bool)
    if dirichlet_dofs is not None and len(dirichlet_dofs) > 0:
        dir_mask[dirichlet_dofs] = True
    else:
        dir_mask = bc_tags == TAG_OUTLET

    b_hat, scale = normalize_rhs(b, volumes, dir_mask)
    v_safe = np.maximum(volumes, 1e-18)
    b_density = b_hat / v_safe
    # Normalize b_density to unit RMS for numerically well-conditioned NN inputs
    b_rms = max(float(np.sqrt(np.mean(b_density**2))), 1e-30)

    diag = np.maximum(A.diagonal(), 1e-18)
    wall_dist = compute_wall_distance(coords, bc_tags)

    bc_oh = np.zeros((n, NUM_BC_CLASSES), dtype=np.float32)
    bc_clamped = np.clip(bc_tags, 0, NUM_BC_CLASSES - 1)
    bc_oh[np.arange(n), bc_clamped] = 1.0

    # Node features: [b_hat, b_density/b_rms, log(V), log(diag), wall_dist, x, y, is_dir, bc_oh(6)]
    node_feats = np.column_stack(
        [
            b_hat.astype(np.float32),
            (b_density / b_rms).astype(np.float32),
            np.log(v_safe).astype(np.float32),
            np.log(diag).astype(np.float32),
            wall_dist.astype(np.float32),
            coords[:, 0].astype(np.float32),
            coords[:, 1].astype(np.float32),
            dir_mask.astype(np.float32),
            bc_oh,
        ]
    )  # shape (n, 14)

    # Directed edges from off-diagonal nonzeros of A (plus optional self-loops excluded)
    A_coo = A.tocoo()
    off = A_coo.row != A_coo.col
    src = A_coo.row[off].astype(np.int64)
    dst = A_coo.col[off].astype(np.int64)
    a_ij = A_coo.data[off]
    a_norm = a_ij / np.sqrt(diag[src] * diag[dst])
    dxy = coords[dst] - coords[src]
    dist = np.linalg.norm(dxy, axis=1)
    edge_feats = np.column_stack(
        [
            a_ij.astype(np.float32),
            a_norm.astype(np.float32),
            dxy[:, 0].astype(np.float32),
            dxy[:, 1].astype(np.float32),
            dist.astype(np.float32),
        ]
    )  # shape (E, 5)

    out: dict[str, np.ndarray] = {
        "node_feats": node_feats,
        "edge_index": np.vstack([src, dst]),
        "edge_feats": edge_feats,
        "b_hat": b_hat.astype(np.float64),
        "scale": np.array(scale, dtype=np.float64),
        "volumes": volumes.astype(np.float64),
        "coords": coords.astype(np.float64),
        "bc_tags": bc_tags.astype(np.int32),
        "wall_dist": wall_dist.astype(np.float64),
        "dir_mask": dir_mask,
        "diag": diag.astype(np.float64),
    }
    if phi_ref is not None:
        out["phi_hat"] = (phi_ref / scale).astype(np.float64)
    return out


def graph_diameter(A: sp.csr_matrix) -> int:
    """Compute exact unweighted graph diameter of sparse matrix A (via BFS from peripheral nodes)."""
    from scipy.sparse.csgraph import shortest_path

    # Double-sweep BFS gives exact or near-exact diameter in O(E)
    n = A.shape[0]
    G = sp.csr_matrix((np.ones(A.nnz), A.indices, A.indptr), shape=A.shape)
    if n <= 1500:
        d = shortest_path(G, directed=False, unweighted=True)
        finite = d[np.isfinite(d)]
        return int(np.max(finite)) if finite.size > 0 else 0
    # 4-sweep BFS heuristic for larger meshes
    node = 0
    best = 0
    for _ in range(4):
        d = shortest_path(G, directed=False, unweighted=True, indices=node)
        finite_idx = np.where(np.isfinite(d))[0]
        far = int(finite_idx[np.argmax(d[finite_idx])])
        best = max(best, int(d[far]))
        node = far
    return best
