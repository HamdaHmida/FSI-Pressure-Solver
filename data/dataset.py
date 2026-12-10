"""Phase 2 & 3: Pressure system extraction, HDF5 storage, simulation-level splitting, dataset card.

Each simulation run is saved to its own HDF5 file containing per-snapshot groups:
  - A_data, A_indices, A_indptr, A_shape (sparse CSR)
  - b, phi (reference direct solve), p_prev, p_next
  - coords, volumes, bc_tags, dirichlet_dofs
  - iface_vel, iface_acc (when present), step, subiter, t

Splits are strictly BY SIMULATION and BY PARAMETER / RESOLUTION — never by random snapshot —
to eliminate temporal leakage and test genuine generalization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp


@dataclass
class PressureSnapshot:
    sim_id: str
    snap_idx: int
    step: int
    subiter: int
    t: float
    A: sp.csr_matrix
    b: np.ndarray
    phi: np.ndarray
    p_prev: np.ndarray
    p_next: np.ndarray
    coords: np.ndarray
    volumes: np.ndarray
    bc_tags: np.ndarray
    dirichlet_dofs: np.ndarray
    phi_prev: np.ndarray
    iface_vel: np.ndarray | None
    iface_acc: np.ndarray | None


class PressureDatasetRecorder:
    """Hook passed to ALEFluidIPCS(export_hook=...) to record pressure systems to HDF5."""

    def __init__(
        self,
        out_path: str | Path,
        sim_metadata: dict,
        every_n_steps: int = 1,
        record_all_subiters: bool = True,
        max_snapshots: int | None = None,
    ) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.sim_metadata = sim_metadata
        self.every_n_steps = int(every_n_steps)
        self.record_all_subiters = bool(record_all_subiters)
        self.max_snapshots = max_snapshots
        self.count = 0
        self._fh = h5py.File(self.out_path, "w")
        self._fh.attrs["metadata_json"] = json.dumps(sim_metadata)

    def __call__(self, meta: dict) -> None:
        step = int(meta["step"])
        sub = int(meta["subiter"])
        if step % self.every_n_steps != 0:
            return
        if (not self.record_all_subiters) and sub > 1:
            return
        if self.max_snapshots is not None and self.count >= self.max_snapshots:
            return

        grp = self._fh.create_group(f"snap_{self.count:06d}")
        A: sp.csr_matrix = meta["A"]
        grp.attrs["step"] = step
        grp.attrs["subiter"] = sub
        grp.attrs["t"] = float(meta["t"])
        grp.attrs["dt"] = float(meta["dt"])
        grp.attrs["rho_f"] = float(meta["rho_f"])
        grp.attrs["alpha0"] = float(meta["alpha0"])
        grp.attrs["n_dofs"] = int(A.shape[0])
        grp.attrs["nnz"] = int(A.nnz)

        grp.create_dataset("A_data", data=A.data, compression="gzip", compression_opts=2)
        grp.create_dataset("A_indices", data=A.indices, compression="gzip", compression_opts=2)
        grp.create_dataset("A_indptr", data=A.indptr)
        grp.create_dataset("b", data=meta["b"])
        grp.create_dataset("phi", data=meta["phi"])
        grp.create_dataset("p_prev", data=meta["p_prev"])
        grp.create_dataset("p_next", data=meta["p_next"])
        grp.create_dataset("phi_prev", data=meta["phi_prev"])
        grp.create_dataset("coords", data=meta["coords"])
        grp.create_dataset("volumes", data=meta["volumes"])
        grp.create_dataset("bc_tags", data=meta["bc_tags"])
        grp.create_dataset("dirichlet_dofs", data=meta["dirichlet_dofs"])
        if meta.get("iface_vel") is not None:
            grp.create_dataset("iface_vel", data=meta["iface_vel"])
        if meta.get("iface_acc") is not None:
            grp.create_dataset("iface_acc", data=meta["iface_acc"])
        self.count += 1

    def close(self) -> None:
        self._fh.attrs["num_snapshots"] = self.count
        self._fh.close()


def load_simulation_snapshots(h5_path: str | Path) -> tuple[dict, list[PressureSnapshot]]:
    """Load all pressure snapshots and simulation metadata from one HDF5 file."""
    h5_path = Path(h5_path)
    snaps: list[PressureSnapshot] = []
    with h5py.File(h5_path, "r") as fh:
        meta = json.loads(fh.attrs["metadata_json"])
        sim_id = str(meta.get("sim_id", h5_path.stem))
        keys = sorted(k for k in fh.keys() if k.startswith("snap_"))
        for idx, k in enumerate(keys):
            g = fh[k]
            n = int(g.attrs["n_dofs"])
            A = sp.csr_matrix((g["A_data"][:], g["A_indices"][:], g["A_indptr"][:]), shape=(n, n))
            snaps.append(
                PressureSnapshot(
                    sim_id=sim_id,
                    snap_idx=idx,
                    step=int(g.attrs["step"]),
                    subiter=int(g.attrs["subiter"]),
                    t=float(g.attrs["t"]),
                    A=A,
                    b=g["b"][:],
                    phi=g["phi"][:],
                    p_prev=g["p_prev"][:],
                    p_next=g["p_next"][:],
                    coords=g["coords"][:],
                    volumes=g["volumes"][:],
                    bc_tags=g["bc_tags"][:],
                    dirichlet_dofs=g["dirichlet_dofs"][:],
                    phi_prev=g["phi_prev"][:],
                    iface_vel=g["iface_vel"][:] if "iface_vel" in g else None,
                    iface_acc=g["iface_acc"][:] if "iface_acc" in g else None,
                )
            )
    return meta, snaps


def verify_simulation_splits(manifest: dict) -> None:
    """Assert strict simulation-level separation across train/val/test splits (zero leakage)."""
    splits = manifest["splits"]
    seen: dict[str, str] = {}
    for split_name, sim_ids in splits.items():
        for sid in sim_ids:
            if sid in seen:
                raise AssertionError(
                    f"Data leakage: simulation {sid!r} appears in both {seen[sid]!r} and {split_name!r}"
                )
            seen[sid] = split_name
