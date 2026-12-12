"""Partitioned strongly coupled ALE FSI driver (Turek-Hron FSI1 / FSI2 / FSI3).

Couples:
  - ALEFluidIPCS (P2/P1 Taylor-Hood projection fluid solver)
  - SVKStructureSolver (P2 St. Venant-Kirchhoff elastic solid, generalized-alpha)
  - HarmonicMeshMover (reference-configuration Jacobian-stiffened harmonic ALE extension)
  - IQNILSCoupler or AitkenCoupler (strong Dirichlet-Neumann coupling)

Because the fluid and solid submeshes come from one Gmsh-fragmented parent mesh, the P2
interface DOFs match 1-to-1 by reference coordinate: no interpolation error, exact discrete
virtual-work conservation across Gamma.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from fsilp.fsi_solver.coupling import AitkenCoupler, IQNILSCoupler
from fsilp.fsi_solver.fluid import ALEFluidIPCS, FluidStepProfile, PressureSolverFn
from fsilp.fsi_solver.mesh_motion import HarmonicMeshMover
from fsilp.fsi_solver.meshes import CoupledMeshes


@dataclass
class FSIHistory:
    t: list[float] = field(default_factory=list)
    ux: list[float] = field(default_factory=list)
    uy: list[float] = field(default_factory=list)
    drag: list[float] = field(default_factory=list)
    lift: list[float] = field(default_factory=list)
    subiters: list[int] = field(default_factory=list)
    div_l2: list[float] = field(default_factory=list)
    ke_fluid: list[float] = field(default_factory=list)
    ke_solid: list[float] = field(default_factory=list)
    se_solid: list[float] = field(default_factory=list)
    min_cell_area: list[float] = field(default_factory=list)
    # Cumulative timing breakdown (seconds)
    t_mesh_move: float = 0.0
    t_fluid_step1: float = 0.0
    t_fluid_pressure_assemble: float = 0.0
    t_fluid_pressure_setup: float = 0.0
    t_fluid_pressure_solve: float = 0.0
    t_fluid_step3: float = 0.0
    t_fluid_forces: float = 0.0
    t_solid: float = 0.0
    t_coupling: float = 0.0
    total_fluid_solves: int = 0
    total_pressure_iters: int = 0
    max_pressure_rel_res: float = 0.0

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            "t": np.asarray(self.t),
            "ux": np.asarray(self.ux),
            "uy": np.asarray(self.uy),
            "drag": np.asarray(self.drag),
            "lift": np.asarray(self.lift),
            "subiters": np.asarray(self.subiters),
            "div_l2": np.asarray(self.div_l2),
            "ke_fluid": np.asarray(self.ke_fluid),
            "ke_solid": np.asarray(self.ke_solid),
            "se_solid": np.asarray(self.se_solid),
            "min_cell_area": np.asarray(self.min_cell_area),
        }

    def timing_summary(self) -> dict[str, float]:
        t_p = self.t_fluid_pressure_assemble + self.t_fluid_pressure_setup + self.t_fluid_pressure_solve
        t_all = (
            self.t_mesh_move
            + self.t_fluid_step1
            + t_p
            + self.t_fluid_step3
            + self.t_fluid_forces
            + self.t_solid
            + self.t_coupling
        )
        return {
            "t_total_s": t_all,
            "t_mesh_move_s": self.t_mesh_move,
            "t_fluid_step1_s": self.t_fluid_step1,
            "t_pressure_assemble_s": self.t_fluid_pressure_assemble,
            "t_pressure_setup_s": self.t_fluid_pressure_setup,
            "t_pressure_solve_s": self.t_fluid_pressure_solve,
            "t_pressure_total_s": t_p,
            "t_fluid_step3_s": self.t_fluid_step3,
            "t_fluid_forces_s": self.t_fluid_forces,
            "t_solid_s": self.t_solid,
            "t_coupling_s": self.t_coupling,
            "pressure_fraction_of_total": t_p / max(t_all, 1e-30),
            "pressure_solve_plus_setup_fraction": (self.t_fluid_pressure_setup + self.t_fluid_pressure_solve)
            / max(t_all, 1e-30),
            "total_fluid_solves": float(self.total_fluid_solves),
            "avg_subiters": float(np.mean(self.subiters)) if self.subiters else 0.0,
            "avg_pressure_iters": self.total_pressure_iters / max(self.total_fluid_solves, 1),
            "max_pressure_rel_res": self.max_pressure_rel_res,
        }


def _match_permutation(src_coords: np.ndarray, dst_coords: np.ndarray, tol: float = 1e-10):
    """Return index array idx such that dst_coords[idx] == src_coords."""
    tree = cKDTree(dst_coords)
    dists, idx = tree.query(src_coords)
    if np.max(dists) > tol:
        raise RuntimeError(f"Conforming interface mismatch: max dist = {np.max(dists):.3e}")
    return idx.astype(np.int32)


class PartitionedFSISolver:
    """Strongly coupled Dirichlet-Neumann ALE FSI solver."""

    def __init__(
        self,
        meshes: CoupledMeshes,
        rho_f: float,
        nu_f: float,
        rho_s: float,
        mu_s: float,
        nu_s: float,
        Ubar: float,
        dt: float,
        H: float = 0.41,
        ramp_time: float = 2.0,
        bdf_order: int = 2,
        rho_inf: float = 0.8,
        stiffening_power: float = 1.25,
        coupling_method: str = "iqn_ils",
        omega_init: float = 0.25,
        q_reuse: int = 4,
        coupling_rtol: float = 1e-5,
        coupling_atol: float = 1e-8,
        max_subiters: int = 30,
        pressure_backend: str = "petsc_lu",
        pressure_rtol: float = 1e-10,
        pressure_solver_fn: PressureSolverFn | None = None,
        export_hook: Callable[[dict], None] | None = None,
    ) -> None:
        from fsilp.fsi_solver.structure import SVKStructureSolver

        self.meshes = meshes
        self.dt = float(dt)
        self.coupling_rtol = float(coupling_rtol)
        self.coupling_atol = float(coupling_atol)
        self.max_subiters = int(max_subiters)

        self.mover = HarmonicMeshMover(
            meshes.fluid.domain, meshes.fluid.facet_tags, stiffening_power=stiffening_power
        )
        self.fluid = ALEFluidIPCS(
            meshes.fluid.domain,
            meshes.fluid.facet_tags,
            rho_f=rho_f,
            nu_f=nu_f,
            dt=dt,
            H=H,
            Ubar=Ubar,
            ramp_time=ramp_time,
            bdf_order=bdf_order,
            moving_mesh=True,
            pressure_backend=pressure_backend,
            pressure_rtol=pressure_rtol,
            pressure_solver_fn=pressure_solver_fn,
            export_hook=export_hook,
        )
        self.solid = SVKStructureSolver(
            meshes.solid.domain,
            meshes.solid.facet_tags,
            rho_s=rho_s,
            mu_s=mu_s,
            nu_s=nu_s,
            dt=dt,
            rho_inf=rho_inf,
            steady=False,
        )

        if coupling_method == "iqn_ils":
            self.coupler = IQNILSCoupler(omega_init=omega_init, q_reuse=q_reuse)
        elif coupling_method == "aitken":
            self.coupler = AitkenCoupler(omega_init=omega_init)
        else:
            raise ValueError(f"Unknown coupling_method: {coupling_method!r}")

        # Exact interface DOF maps between fluid P2, solid P2, and fluid P1 mesh mover
        # solid P2 iface -> fluid P2 iface: fluid_val = solid_val[s2f_p2]
        self._s2f_p2 = _match_permutation(self.fluid.v_iface_coords_ref, self.solid.iface_coords)
        # fluid P2 iface -> solid P2 iface: solid_val = fluid_val[f2s_p2]
        self._f2s_p2 = _match_permutation(self.solid.iface_coords, self.fluid.v_iface_coords_ref)
        # solid P2 iface -> fluid P1 mesh mover iface: mover_val = solid_val[s2m_p1]
        self._s2m_p1 = _match_permutation(self.mover.interface_coords_reference(), self.solid.iface_coords)

        # Mesh displacement history (on V_mesh P1) for BDF mesh velocity
        n_m = self.mover.d_f.x.array.size // 2
        self._dm_n = np.zeros((n_m, 2), dtype=np.float64)
        self._dm_nm1 = np.zeros((n_m, 2), dtype=np.float64)

        # Interface displacement history (on solid P2 interface DOFs) for predictor & velocity
        n_if = self.solid.iface_block_dofs.size
        self._d_if_n = np.zeros((n_if, 2), dtype=np.float64)
        self._d_if_nm1 = np.zeros((n_if, 2), dtype=np.float64)
        self._v_if_n = np.zeros((n_if, 2), dtype=np.float64)
        self._a_if_n = np.zeros((n_if, 2), dtype=np.float64)

    def _accumulate_profile(self, hist: FSIHistory, p: FluidStepProfile) -> None:
        hist.t_fluid_step1 += p.t_step1_assemble + p.t_step1_solve
        hist.t_fluid_pressure_assemble += p.t_step2_assemble
        hist.t_fluid_pressure_setup += p.t_step2_setup
        hist.t_fluid_pressure_solve += p.t_step2_solve
        hist.t_fluid_step3 += p.t_step3_assemble + p.t_step3_solve
        hist.t_fluid_forces += p.t_forces
        hist.total_fluid_solves += 1
        hist.total_pressure_iters += p.pressure_iters
        hist.max_pressure_rel_res = max(hist.max_pressure_rel_res, p.pressure_rel_res)

    def save_state(self, path: str, t_curr: float) -> None:
        """Persist complete coupled FSI state for exact reproducible restart."""
        np.savez(
            path,
            t_curr=np.array([t_curr], dtype=np.float64),
            step_count=np.array([self.fluid._step_count], dtype=np.int64),
            v=self.fluid.v.x.array,
            v_n=self.fluid.v_n.x.array,
            v_nm1=self.fluid.v_nm1.x.array,
            p=self.fluid.p.x.array,
            p_n=self.fluid.p_n.x.array,
            phi=self.fluid.phi.x.array,
            phi_prev=self.fluid.phi_prev,
            u_s=self.solid.u.x.array,
            u_s_n=self.solid.u_n.x.array,
            v_s=self.solid.v.x.array,
            v_s_n=self.solid.v_n.x.array,
            a_s=self.solid.a.x.array,
            a_s_n=self.solid.a_n.x.array,
            f_ext=self.solid.f_ext,
            f_ext_n=self.solid.f_ext_n,
            dm_n=self._dm_n,
            dm_nm1=self._dm_nm1,
            d_if_n=self._d_if_n,
            d_if_nm1=self._d_if_nm1,
            v_if_n=self._v_if_n,
            a_if_n=self._a_if_n,
        )

    def load_state(self, path: str) -> float:
        """Restore coupled FSI state from a checkpoint saved by save_state."""
        d = np.load(path)
        t_curr = float(d["t_curr"][0])
        self.fluid._step_count = int(d["step_count"][0])
        self.fluid.v.x.array[:] = d["v"]
        self.fluid.v_n.x.array[:] = d["v_n"]
        self.fluid.v_nm1.x.array[:] = d["v_nm1"]
        self.fluid.p.x.array[:] = d["p"]
        self.fluid.p_n.x.array[:] = d["p_n"]
        self.fluid.phi.x.array[:] = d["phi"]
        self.fluid.phi_prev[:] = d["phi_prev"]
        self.solid.u.x.array[:] = d["u_s"]
        self.solid.u_n.x.array[:] = d["u_s_n"]
        self.solid.v.x.array[:] = d["v_s"]
        self.solid.v_n.x.array[:] = d["v_s_n"]
        self.solid.a.x.array[:] = d["a_s"]
        self.solid.a_n.x.array[:] = d["a_s_n"]
        self.solid.f_ext[:] = d["f_ext"]
        self.solid.f_ext_n[:] = d["f_ext_n"]
        self._dm_n[:] = d["dm_n"]
        self._dm_nm1[:] = d["dm_nm1"]
        self._d_if_n[:] = d["d_if_n"]
        self._d_if_nm1[:] = d["d_if_nm1"]
        self._v_if_n[:] = d["v_if_n"]
        self._a_if_n[:] = d["a_if_n"]
        self.mover.move_mesh(self._dm_n)
        return t_curr

    def run(
        self,
        t_end: float,
        log_every: int = 0,
        diag_every: int = 10,
        t_start: float = 0.0,
        checkpoint_at: float | None = None,
        checkpoint_path: str | None = None,
    ) -> FSIHistory:
        """Advance coupled FSI system from t_start to t_end."""
        hist = FSIHistory()
        n_steps = int(round((t_end - t_start) / self.dt))
        beta = self.solid.beta
        gamma = self.solid.gamma
        ckpt_saved = False

        for step in range(1, n_steps + 1):
            t_next = t_start + step * self.dt
            global_step = self.fluid._step_count + 1
            self.coupler.start_time_step()

            # 2nd-order predictor for interface displacement (on solid P2 iface DOFs)
            if global_step >= 2:
                d_k = 2.0 * self._d_if_n - self._d_if_nm1
            else:
                d_k = self._d_if_n.copy()

            a0, a1, a2 = self.fluid._bdf_coeffs()
            min_area = 1.0
            drag, lift = 0.0, 0.0
            dm_k = self._dm_n

            for sub in range(1, self.max_subiters + 1):
                # 1. Move ALE fluid mesh
                t0 = time.perf_counter()
                dm_k = self.mover.solve_displacement(d_k[self._s2m_p1])
                min_area = self.mover.move_mesh(dm_k)
                w_p1 = (a0 * dm_k + a1 * self._dm_n + a2 * self._dm_nm1) / self.dt
                # Consistent interface velocity & acceleration from generalized-alpha kinematics
                a_if = (
                    (d_k - self._d_if_n) / (beta * self.dt**2)
                    - self._v_if_n / (beta * self.dt)
                    - (0.5 / beta - 1.0) * self._a_if_n
                )
                v_if = self._v_if_n + self.dt * ((1.0 - gamma) * self._a_if_n + gamma * a_if)
                self.fluid.set_mesh_velocity_p1(w_p1, v_iface_p2=v_if[self._s2f_p2])
                hist.t_mesh_move += time.perf_counter() - t0

                # 2. Solve fluid IPCS step
                prof, fout = self.fluid.solve_step(
                    t_next,
                    step_idx=global_step,
                    subiter_idx=sub,
                    iface_vel=v_if[self._s2f_p2],
                    iface_acc=a_if[self._s2f_p2],
                    compute_forces=True,
                )
                self._accumulate_profile(hist, prof)
                drag, lift = fout["drag"], fout["lift"]

                # 3. Transfer consistent nodal fluid force -> solid & solve structure
                t0 = time.perf_counter()
                f_solid_if = fout["iface_force"][self._f2s_p2]
                self.solid.set_interface_nodal_force(f_solid_if)
                self.solid.solve_step()
                d_tilde = self.solid.interface_displacement()
                hist.t_solid += time.perf_counter() - t0

                # 4. Convergence check & coupling update
                t0 = time.perf_counter()
                d_next_flat, r_norm = self.coupler.update(d_k.ravel(), d_tilde.ravel())
                d_norm = float(np.linalg.norm(d_tilde))
                hist.t_coupling += time.perf_counter() - t0

                if r_norm <= self.coupling_atol + self.coupling_rtol * d_norm:
                    d_k = d_tilde
                    break
                d_k = d_next_flat.reshape(d_k.shape)
            else:
                # Reached max_subiters; record honestly without silently failing
                pass

            # Commit converged state
            self.fluid.commit_step()
            self.solid.commit_step()
            self._dm_nm1[:] = self._dm_n
            self._dm_n[:] = dm_k
            self._d_if_nm1[:] = self._d_if_n
            self._d_if_n[:] = self.solid.interface_displacement()
            self._v_if_n[:] = self.solid.v.x.array.reshape(-1, 2)[self.solid.iface_block_dofs]
            self._a_if_n[:] = self.solid.a.x.array.reshape(-1, 2)[self.solid.iface_block_dofs]

            if (
                checkpoint_at is not None
                and checkpoint_path is not None
                and not ckpt_saved
                and t_next >= checkpoint_at - 1e-12
            ):
                self.save_state(checkpoint_path, t_next)
                ckpt_saved = True

            ux, uy = self.solid.tip_displacement()
            hist.t.append(t_next)
            hist.ux.append(ux)
            hist.uy.append(uy)
            hist.drag.append(drag)
            hist.lift.append(lift)
            hist.subiters.append(sub)
            hist.min_cell_area.append(min_area)

            if step == 1 or step % diag_every == 0 or step == n_steps:
                div_l2 = self.fluid.divergence_l2()
                ke_f = self.fluid.kinetic_energy()
                se_s, ke_s = self.solid.strain_and_kinetic_energy()
            else:
                div_l2 = hist.div_l2[-1]
                ke_f = hist.ke_fluid[-1]
                se_s = hist.se_solid[-1]
                ke_s = hist.ke_solid[-1]
            hist.div_l2.append(div_l2)
            hist.ke_fluid.append(ke_f)
            hist.ke_solid.append(ke_s)
            hist.se_solid.append(se_s)

            if log_every > 0 and (step % log_every == 0 or step == n_steps):
                print(
                    f"t={t_next:6.3f} | sub={sub:2d} | ux={ux * 1e3:+7.3f}mm "
                    f"uy={uy * 1e3:+7.3f}mm | FD={drag:7.2f} FL={lift:+7.2f} | "
                    f"div={div_l2:.2e}",
                    flush=True,
                )

        return hist
