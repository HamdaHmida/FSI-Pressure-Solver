"""ALE Incremental Pressure Correction Scheme (IPCS, Taylor-Hood P2/P1) in DOLFINx.

Three-step projection per time step (or FSI coupling sub-iteration) on moving mesh Omega_f(t):
  Step 1 (Tentative velocity):   BDF1/BDF2 + semi-implicit ALE convection + 2*mu*eps(v):eps(psi)
                                 using p^n; Dirichlet BCs on inlet, walls, cylinder, interface.
  Step 2 (Pressure correction):  -Delta phi = -(alpha0 * rho_f / dt) div(v_tilde)
                                 with phi = 0 on outlet (strictly SPD sparse matrix A).
                                 Accepts pluggable pressure solver & data-export callbacks.
  Step 3 (Velocity projection):  M v^{n+1} = M v_tilde - (dt / (alpha0 * rho_f)) G phi
                                 with Dirichlet BCs enforced on no-slip / inlet / interface.

Forces and interface tractions are computed via the variationally consistent momentum residual
functional (superconvergent and free of boundary-gradient noise).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc as fem_petsc
from petsc4py import PETSc

from fsilp.fsi_solver.meshes import TAG_CYLINDER, TAG_INLET, TAG_INTERFACE, TAG_OUTLET, TAG_WALLS

PressureSolverFn = Callable[
    [sp.csr_matrix, np.ndarray, dict],
    tuple[np.ndarray, dict],
]


@dataclass
class FluidStepProfile:
    t_step1_assemble: float = 0.0
    t_step1_solve: float = 0.0
    t_step2_assemble: float = 0.0
    t_step2_setup: float = 0.0
    t_step2_solve: float = 0.0
    t_step3_assemble: float = 0.0
    t_step3_solve: float = 0.0
    t_forces: float = 0.0
    pressure_iters: int = 0
    pressure_rel_res: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def t_total(self) -> float:
        return (
            self.t_step1_assemble
            + self.t_step1_solve
            + self.t_step2_assemble
            + self.t_step2_setup
            + self.t_step2_solve
            + self.t_step3_assemble
            + self.t_step3_solve
            + self.t_forces
        )

    @property
    def t_pressure(self) -> float:
        return self.t_step2_assemble + self.t_step2_setup + self.t_step2_solve


def petsc_mat_to_csr(A: PETSc.Mat) -> sp.csr_matrix:
    """Convert a serial PETSc AIJ matrix to a SciPy CSR matrix (copy)."""
    indptr, indices, data = A.getValuesCSR()
    return sp.csr_matrix((data.copy(), indices.copy(), indptr.copy()), shape=A.getSize())


class ALEFluidIPCS:
    """Partitioned ALE IPCS (P2/P1) incompressible Navier-Stokes solver."""

    def __init__(
        self,
        fluid_mesh: mesh.Mesh,
        facet_tags: mesh.MeshTags,
        rho_f: float,
        nu_f: float,
        dt: float,
        H: float = 0.41,
        Ubar: float = 1.0,
        ramp_time: float = 2.0,
        bdf_order: int = 2,
        rotational: bool = False,
        moving_mesh: bool = True,
        velocity_solver: str = "iterative",
        pressure_backend: str = "petsc_lu",
        pressure_rtol: float = 1e-10,
        pressure_solver_fn: PressureSolverFn | None = None,
        export_hook: Callable[[dict], None] | None = None,
        custom_inlet_fn: Callable[[np.ndarray, float], np.ndarray] | None = None,
    ) -> None:
        self.mesh = fluid_mesh
        self.facet_tags = facet_tags
        self.rho_f = float(rho_f)
        self.nu_f = float(nu_f)
        self.mu_f = self.rho_f * self.nu_f
        self.dt = float(dt)
        self.H = float(H)
        self.Ubar = float(Ubar)
        self.ramp_time = float(ramp_time)
        self.bdf_order = int(bdf_order)
        self.rotational = bool(rotational)
        self.moving_mesh = bool(moving_mesh)
        self.velocity_solver = velocity_solver
        self.pressure_backend = pressure_backend
        self.pressure_rtol = float(pressure_rtol)
        self.pressure_solver_fn = pressure_solver_fn
        self.export_hook = export_hook
        self.custom_inlet_fn = custom_inlet_fn

        gdim = fluid_mesh.geometry.dim
        self.V = fem.functionspace(fluid_mesh, ("Lagrange", 2, (gdim,)))
        self.Q = fem.functionspace(fluid_mesh, ("Lagrange", 1))
        self.V_p1 = fem.functionspace(fluid_mesh, ("Lagrange", 1, (gdim,)))

        # Velocity & pressure history functions
        self.v = fem.Function(self.V, name="v")
        self.v_tilde = fem.Function(self.V, name="v_tilde")
        self.v_n = fem.Function(self.V, name="v_n")
        self.v_nm1 = fem.Function(self.V, name="v_nm1")
        self.v_adv = fem.Function(self.V, name="v_adv")
        self.w_mesh = fem.Function(self.V, name="w_mesh")  # ALE mesh velocity in V (P2)

        self.p = fem.Function(self.Q, name="p")
        self.p_n = fem.Function(self.Q, name="p_n")
        self.phi = fem.Function(self.Q, name="phi")
        self.phi_prev = np.zeros(self.Q.dofmap.index_map.size_local, dtype=np.float64)

        # Boundary DOFs
        fdim = fluid_mesh.topology.dim - 1
        self.inlet_facets = facet_tags.find(TAG_INLET)
        self.outlet_facets = facet_tags.find(TAG_OUTLET)
        self.wall_facets = facet_tags.find(TAG_WALLS)
        self.cyl_facets = facet_tags.find(TAG_CYLINDER)
        self.iface_facets = facet_tags.find(TAG_INTERFACE)

        self.v_inlet_dofs = fem.locate_dofs_topological(self.V, fdim, self.inlet_facets)
        self.v_wall_dofs = fem.locate_dofs_topological(self.V, fdim, self.wall_facets)
        self.v_cyl_dofs = fem.locate_dofs_topological(self.V, fdim, self.cyl_facets)
        self.v_iface_dofs = fem.locate_dofs_topological(self.V, fdim, self.iface_facets)
        self.v_body_dofs = np.unique(np.concatenate([self.v_cyl_dofs, self.v_iface_dofs]))

        # Pressure boundary tags per Q node: 0=interior, 1=inlet, 2=outlet, 3=walls, 4=cyl, 5=iface
        n_q = self.Q.dofmap.index_map.size_local
        self.p_bc_tags = np.zeros(n_q, dtype=np.int32)
        for tag_id, facets in [
            (TAG_WALLS, self.wall_facets),
            (TAG_INLET, self.inlet_facets),
            (TAG_OUTLET, self.outlet_facets),
            (TAG_CYLINDER, self.cyl_facets),
            (TAG_INTERFACE, self.iface_facets),
        ]:
            if facets.size > 0:
                qd = fem.locate_dofs_topological(self.Q, fdim, facets)
                self.p_bc_tags[qd] = tag_id

        # Pressure Dirichlet BC on outlet (or pin dof 0 if no outlet)
        if self.outlet_facets.size > 0:
            self.p_dir_dofs = fem.locate_dofs_topological(self.Q, fdim, self.outlet_facets)
        else:
            self.p_dir_dofs = np.array([0], dtype=np.int32)
        self.bc_p = [fem.dirichletbc(PETSc.ScalarType(0.0), self.p_dir_dofs, self.Q)]

        # Velocity Dirichlet BC functions
        self.v_in_func = fem.Function(self.V, name="v_in")
        self.v_iface_func = fem.Function(self.V, name="v_iface")
        zero_v = np.zeros(gdim, dtype=PETSc.ScalarType)
        self.bcs_v = [
            fem.dirichletbc(self.v_in_func, self.v_inlet_dofs),
            fem.dirichletbc(zero_v, self.v_wall_dofs, self.V),
            fem.dirichletbc(zero_v, self.v_cyl_dofs, self.V),
        ]
        if self.v_iface_dofs.size > 0:
            self.bcs_v.append(fem.dirichletbc(self.v_iface_func, self.v_iface_dofs))

        # Reference interface coordinates for V (P2)
        self.v_iface_coords_ref = self.V.tabulate_dof_coordinates()[self.v_iface_dofs, :2].copy()

        # Time-stepping constants
        self._dt_c = fem.Constant(fluid_mesh, PETSc.ScalarType(self.dt))
        self._a0_c = fem.Constant(fluid_mesh, PETSc.ScalarType(1.0))
        self._a1_c = fem.Constant(fluid_mesh, PETSc.ScalarType(-1.0))
        self._a2_c = fem.Constant(fluid_mesh, PETSc.ScalarType(0.0))

        self._step_count = 0
        self._cached_static_A2 = False
        self._cached_static_A3 = False
        self._build_forms_and_solvers()

    def _eps(self, u: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        return 0.5 * (ufl.grad(u) + ufl.grad(u).T)

    def _build_forms_and_solvers(self) -> None:
        v_tr = ufl.TrialFunction(self.V)
        psi = ufl.TestFunction(self.V)
        phi_tr = ufl.TrialFunction(self.Q)
        q = ufl.TestFunction(self.Q)

        rho = self.rho_f
        mu = self.mu_f
        dt = self._dt_c
        a0, a1, a2 = self._a0_c, self._a1_c, self._a2_c

        # --- Step 1: Tentative velocity ---
        a1_ufl = (
            (rho * a0 / dt) * ufl.inner(v_tr, psi) * ufl.dx
            + rho * ufl.inner(ufl.dot(self.v_adv, ufl.nabla_grad(v_tr)), psi) * ufl.dx
            + 2.0 * mu * ufl.inner(self._eps(v_tr), self._eps(psi)) * ufl.dx
        )
        L1_ufl = (
            -(rho / dt) * ufl.inner(a1 * self.v_n + a2 * self.v_nm1, psi) * ufl.dx
            + self.p_n * ufl.div(psi) * ufl.dx
        )
        self._a1_form = fem.form(a1_ufl)
        self._L1_form = fem.form(L1_ufl)
        self._A1 = fem_petsc.create_matrix(self._a1_form)
        self._b1 = fem_petsc.create_vector(self.V)

        self._ksp1 = PETSc.KSP().create(self.mesh.comm)
        self._ksp1.setOperators(self._A1)
        if self.velocity_solver == "iterative":
            self._ksp1.setType(PETSc.KSP.Type.GMRES)
            self._ksp1.getPC().setType(PETSc.PC.Type.ILU)
            self._ksp1.setTolerances(rtol=1e-11, atol=1e-14, max_it=500)
        else:
            self._ksp1.setType(PETSc.KSP.Type.PREONLY)
            self._ksp1.getPC().setType(PETSc.PC.Type.LU)

        # --- Step 2: Pressure Poisson (SPD) ---
        a2_ufl = ufl.inner(ufl.grad(phi_tr), ufl.grad(q)) * ufl.dx
        L2_ufl = -(a0 * rho / dt) * ufl.div(self.v_tilde) * q * ufl.dx
        self._a2_form = fem.form(a2_ufl)
        self._L2_form = fem.form(L2_ufl)
        self._A2 = fem_petsc.create_matrix(self._a2_form)
        self._b2 = fem_petsc.create_vector(self.Q)

        self._ksp2 = PETSc.KSP().create(self.mesh.comm)
        self._ksp2.setOperators(self._A2)
        if self.pressure_backend == "petsc_lu":
            self._ksp2.setType(PETSc.KSP.Type.PREONLY)
            self._ksp2.getPC().setType(PETSc.PC.Type.LU)
        elif self.pressure_backend == "petsc_cg_hypre":
            self._ksp2.setType(PETSc.KSP.Type.CG)
            self._ksp2.getPC().setType(PETSc.PC.Type.HYPRE)
            self._ksp2.setTolerances(rtol=self.pressure_rtol, atol=1e-14, max_it=1000)
        elif self.pressure_backend == "petsc_cg_gamg":
            self._ksp2.setType(PETSc.KSP.Type.CG)
            self._ksp2.getPC().setType(PETSc.PC.Type.GAMG)
            self._ksp2.setTolerances(rtol=self.pressure_rtol, atol=1e-14, max_it=1000)
        elif self.pressure_backend == "petsc_cg_icc":
            self._ksp2.setType(PETSc.KSP.Type.CG)
            self._ksp2.getPC().setType(PETSc.PC.Type.ICC)
            self._ksp2.setTolerances(rtol=self.pressure_rtol, atol=1e-14, max_it=2000)
        else:
            self._ksp2.setType(PETSc.KSP.Type.PREONLY)
            self._ksp2.getPC().setType(PETSc.PC.Type.LU)

        # --- Step 3: Velocity projection ---
        a3_ufl = ufl.inner(v_tr, psi) * ufl.dx
        L3_ufl = (
            ufl.inner(self.v_tilde, psi) * ufl.dx
            - (dt / (a0 * rho)) * ufl.inner(ufl.grad(self.phi), psi) * ufl.dx
        )
        self._a3_form = fem.form(a3_ufl)
        self._L3_form = fem.form(L3_ufl)
        self._A3 = fem_petsc.create_matrix(self._a3_form)
        self._b3 = fem_petsc.create_vector(self.V)

        self._ksp3 = PETSc.KSP().create(self.mesh.comm)
        self._ksp3.setOperators(self._A3)
        if self.velocity_solver == "iterative":
            self._ksp3.setType(PETSc.KSP.Type.CG)
            self._ksp3.getPC().setType(PETSc.PC.Type.JACOBI)
            self._ksp3.setTolerances(rtol=1e-11, atol=1e-14, max_it=300)
        else:
            self._ksp3.setType(PETSc.KSP.Type.PREONLY)
            self._ksp3.getPC().setType(PETSc.PC.Type.LU)

        # --- Variational momentum residual functional for consistent forces ---
        # R_f(psi) = int_{Omega_f} [rho*dv/dt*psi + rho*((v-w).grad v)*psi + sigma_f:grad(psi)] dx
        #          = int_{dOmega_f} (sigma_f n_f) . psi ds
        # Force exerted BY fluid ON body = -R_f(psi)
        res_f_ufl = (
            (rho / dt) * ufl.inner(a0 * self.v + a1 * self.v_n + a2 * self.v_nm1, psi) * ufl.dx
            + rho * ufl.inner(ufl.dot(self.v - self.w_mesh, ufl.nabla_grad(self.v)), psi) * ufl.dx
            + 2.0 * mu * ufl.inner(self._eps(self.v), self._eps(psi)) * ufl.dx
            - self.p * ufl.div(psi) * ufl.dx
        )
        self._res_f_form = fem.form(res_f_ufl)
        self._res_f_vec = fem_petsc.create_vector(self.V)

        # Lumped P1 nodal volumes for pressure-graph features & volume-weighted norms
        self._vol_form = fem.form(q * ufl.dx)
        self._vol_vec = fem_petsc.create_vector(self.Q)

        # Diagnostics: L2 divergence norm & fluid kinetic energy
        self._div_sq_form = fem.form(ufl.div(self.v) ** 2 * ufl.dx)
        self._ke_form = fem.form(0.5 * rho * ufl.inner(self.v, self.v) * ufl.dx)

        # Optional rotational pressure update L2 projection: div(v_tilde) onto Q
        if self.rotational:
            self._m_q_form = fem.form(phi_tr * q * ufl.dx)
            self._div_vt_form = fem.form(ufl.div(self.v_tilde) * q * ufl.dx)
            self._M_q = fem_petsc.create_matrix(self._m_q_form)
            self._b_mq = fem_petsc.create_vector(self.Q)
            self._div_q = fem.Function(self.Q)
            self._ksp_mq = PETSc.KSP().create(self.mesh.comm)
            self._ksp_mq.setOperators(self._M_q)
            self._ksp_mq.setType(PETSc.KSP.Type.PREONLY)
            self._ksp_mq.getPC().setType(PETSc.PC.Type.LU)

    def _update_inflow(self, t_next: float) -> None:
        coords = self.V.tabulate_dof_coordinates()
        if self.custom_inlet_fn is not None:
            vals = self.custom_inlet_fn(coords, t_next)
            self.v_in_func.x.array[:] = vals.ravel()
        else:
            y = coords[:, 1]
            ramp = (
                0.5 * (1.0 - np.cos(0.5 * np.pi * t_next / (self.ramp_time / 2.0)))
                if (self.ramp_time > 0.0 and t_next < self.ramp_time)
                else 1.0
            )
            # Note: for ramp_time = 2.0, 0.5*(1 - cos(pi * t / 2)) matches Turek-Hron eq. (11)
            if self.ramp_time > 0.0 and t_next < self.ramp_time:
                ramp = 0.5 * (1.0 - np.cos(np.pi * t_next / self.ramp_time))
            u_x = 1.5 * self.Ubar * (4.0 / (self.H**2)) * y * (self.H - y) * ramp
            arr = self.v_in_func.x.array.reshape(-1, 2)
            arr[:, 0] = u_x
            arr[:, 1] = 0.0
        self.v_in_func.x.scatter_forward()

    def set_mesh_velocity_p1(self, w_p1_dofs: np.ndarray, v_iface_p2: np.ndarray | None = None):
        """Interpolate P1 mesh velocity onto P2 V and set interface no-slip BC."""
        w_p1 = fem.Function(self.V_p1)
        w_p1.x.array[:] = w_p1_dofs.ravel()
        self.w_mesh.interpolate(w_p1)
        if v_iface_p2 is not None and self.v_iface_dofs.size > 0:
            arr = self.v_iface_func.x.array.reshape(-1, 2)
            arr[:] = 0.0
            arr[self.v_iface_dofs] = v_iface_p2
            # Also match w_mesh on interface DOFs
            w_arr = self.w_mesh.x.array.reshape(-1, 2)
            w_arr[self.v_iface_dofs] = v_iface_p2
        elif self.v_iface_dofs.size > 0:
            self.v_iface_func.x.array[:] = self.w_mesh.x.array
        self.w_mesh.x.scatter_forward()
        self.v_iface_func.x.scatter_forward()

    def _bdf_coeffs(self) -> tuple[float, float, float]:
        if self.bdf_order == 2 and self._step_count >= 1:
            return 1.5, -2.0, 0.5
        return 1.0, -1.0, 0.0

    def pressure_node_volumes(self) -> np.ndarray:
        """Lumped P1 nodal volumes int_{Omega_f} varphi_i dx."""
        with self._vol_vec.localForm() as loc:
            loc.set(0.0)
        fem_petsc.assemble_vector(self._vol_vec, self._vol_form)
        self._vol_vec.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        return self._vol_vec.array.copy()

    def solve_step(
        self,
        t_next: float,
        step_idx: int = 0,
        subiter_idx: int = 0,
        iface_vel: np.ndarray | None = None,
        iface_acc: np.ndarray | None = None,
        compute_forces: bool = True,
    ) -> tuple[FluidStepProfile, dict]:
        """Run one IPCS fluid solve at t_next (does NOT commit v_n/p_n until commit_step)."""
        prof = FluidStepProfile()
        a0, a1, a2 = self._bdf_coeffs()
        self._a0_c.value = a0
        self._a1_c.value = a1
        self._a2_c.value = a2

        self._update_inflow(t_next)

        # Semi-implicit convecting velocity: v_extrap - w_mesh
        if self.bdf_order == 2 and self._step_count >= 1:
            self.v_adv.x.array[:] = 2.0 * self.v_n.x.array - self.v_nm1.x.array - self.w_mesh.x.array
        else:
            self.v_adv.x.array[:] = self.v_n.x.array - self.w_mesh.x.array
        self.v_adv.x.scatter_forward()

        # ---------------- Step 1: Tentative velocity ----------------
        t0 = time.perf_counter()
        self._A1.zeroEntries()
        fem_petsc.assemble_matrix(self._A1, self._a1_form, bcs=self.bcs_v)
        self._A1.assemble()
        with self._b1.localForm() as loc:
            loc.set(0.0)
        fem_petsc.assemble_vector(self._b1, self._L1_form)
        fem_petsc.apply_lifting(self._b1, [self._a1_form], [self.bcs_v])
        self._b1.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(self._b1, self.bcs_v)
        prof.t_step1_assemble = time.perf_counter() - t0

        t0 = time.perf_counter()
        self._ksp1.setOperators(self._A1)
        self._ksp1.solve(self._b1, self.v_tilde.x.petsc_vec)
        self.v_tilde.x.scatter_forward()
        prof.t_step1_solve = time.perf_counter() - t0

        # ---------------- Step 2: Pressure Poisson (SPD) ----------------
        t0 = time.perf_counter()
        need_A2 = self.moving_mesh or (not self._cached_static_A2)
        if need_A2:
            self._A2.zeroEntries()
            fem_petsc.assemble_matrix(self._A2, self._a2_form, bcs=self.bc_p)
            self._A2.assemble()
            self._cached_static_A2 = True
        with self._b2.localForm() as loc:
            loc.set(0.0)
        fem_petsc.assemble_vector(self._b2, self._L2_form)
        fem_petsc.apply_lifting(self._b2, [self._a2_form], [self.bc_p])
        self._b2.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(self._b2, self.bc_p)
        prof.t_step2_assemble = time.perf_counter() - t0

        if self.pressure_solver_fn is not None or self.export_hook is not None:
            A2_csr = petsc_mat_to_csr(self._A2)
            b2_np = self._b2.array.copy()
            coords_q = self.Q.tabulate_dof_coordinates()[:, :2].copy()
            vols_q = self.pressure_node_volumes()
            meta = {
                "step": step_idx,
                "subiter": subiter_idx,
                "t": t_next,
                "coords": coords_q,
                "volumes": vols_q,
                "bc_tags": self.p_bc_tags.copy(),
                "dirichlet_dofs": self.p_dir_dofs.copy(),
                "phi_prev": self.phi_prev.copy(),
                "iface_vel": iface_vel.copy() if iface_vel is not None else None,
                "iface_acc": iface_acc.copy() if iface_acc is not None else None,
                "dt": self.dt,
                "rho_f": self.rho_f,
                "alpha0": a0,
            }

        if self.pressure_solver_fn is not None:
            phi_np, pinfo = self.pressure_solver_fn(A2_csr, b2_np, meta)
            self.phi.x.array[:] = phi_np
            self.phi.x.scatter_forward()
            prof.t_step2_setup = float(pinfo.get("t_setup", 0.0))
            prof.t_step2_solve = float(pinfo.get("t_solve", 0.0))
            prof.pressure_iters = int(pinfo.get("iters", 0))
            bn = float(np.linalg.norm(b2_np))
            prof.pressure_rel_res = float(np.linalg.norm(A2_csr @ phi_np - b2_np) / max(bn, 1e-30))
            prof.extra = pinfo
        else:
            t0 = time.perf_counter()
            if need_A2:
                self._ksp2.setOperators(self._A2)
                self._ksp2.setUp()
            prof.t_step2_setup = time.perf_counter() - t0

            t0 = time.perf_counter()
            if self.pressure_backend != "petsc_lu":
                # Warm-start iterative PETSc solvers from previous phi? Start from 0 for clean ref
                self._ksp2.setInitialGuessNonzero(False)
            self._ksp2.solve(self._b2, self.phi.x.petsc_vec)
            self.phi.x.scatter_forward()
            prof.t_step2_solve = time.perf_counter() - t0
            prof.pressure_iters = int(self._ksp2.getIterationNumber())
            # Exact relative residual
            r_tmp = self._b2.duplicate()
            self._A2.mult(self.phi.x.petsc_vec, r_tmp)
            r_tmp.axpy(-1.0, self._b2)
            bn = float(self._b2.norm())
            prof.pressure_rel_res = float(r_tmp.norm() / max(bn, 1e-30))
            r_tmp.destroy()

        if self.export_hook is not None:
            meta["A"] = A2_csr
            meta["b"] = b2_np
            meta["phi"] = self.phi.x.array.copy()
            meta["p_prev"] = self.p_n.x.array.copy()
            meta["p_next"] = (self.p_n.x.array + self.phi.x.array).copy()
            meta["profile"] = prof
            self.export_hook(meta)

        # Update pressure: p^{n+1} = p^n + phi (- mu * div(v_tilde) if rotational)
        if self.rotational:
            self._M_q.zeroEntries()
            fem_petsc.assemble_matrix(self._M_q, self._m_q_form)
            self._M_q.assemble()
            with self._b_mq.localForm() as loc:
                loc.set(0.0)
            fem_petsc.assemble_vector(self._b_mq, self._div_vt_form)
            self._ksp_mq.setOperators(self._M_q)
            self._ksp_mq.solve(self._b_mq, self._div_q.x.petsc_vec)
            self.p.x.array[:] = self.p_n.x.array + self.phi.x.array - self.mu_f * self._div_q.x.array
        else:
            self.p.x.array[:] = self.p_n.x.array + self.phi.x.array
        self.p.x.scatter_forward()

        # ---------------- Step 3: Velocity projection ----------------
        t0 = time.perf_counter()
        need_A3 = self.moving_mesh or (not self._cached_static_A3)
        if need_A3:
            self._A3.zeroEntries()
            fem_petsc.assemble_matrix(self._A3, self._a3_form, bcs=self.bcs_v)
            self._A3.assemble()
            self._ksp3.setOperators(self._A3)
            self._ksp3.setUp()
            self._cached_static_A3 = True
        with self._b3.localForm() as loc:
            loc.set(0.0)
        fem_petsc.assemble_vector(self._b3, self._L3_form)
        fem_petsc.apply_lifting(self._b3, [self._a3_form], [self.bcs_v])
        self._b3.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(self._b3, self.bcs_v)
        prof.t_step3_assemble = time.perf_counter() - t0

        t0 = time.perf_counter()
        self._ksp3.solve(self._b3, self.v.x.petsc_vec)
        self.v.x.scatter_forward()
        prof.t_step3_solve = time.perf_counter() - t0

        # ---------------- Consistent Forces ----------------
        out: dict = {}
        if compute_forces:
            t0 = time.perf_counter()
            with self._res_f_vec.localForm() as loc:
                loc.set(0.0)
            fem_petsc.assemble_vector(self._res_f_vec, self._res_f_form)
            self._res_f_vec.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
            # Force ON body = -R_f
            f_nodal = -self._res_f_vec.array.reshape(-1, 2)
            body_force = f_nodal[self.v_body_dofs].sum(axis=0)
            out["drag"] = float(body_force[0])
            out["lift"] = float(body_force[1])
            if self.v_iface_dofs.size > 0:
                out["iface_force"] = f_nodal[self.v_iface_dofs].copy()
            prof.t_forces = time.perf_counter() - t0

        return prof, out

    def commit_step(self) -> None:
        """Advance time history after coupling convergence."""
        self.v_nm1.x.array[:] = self.v_n.x.array
        self.v_n.x.array[:] = self.v.x.array
        self.p_n.x.array[:] = self.p.x.array
        self.phi_prev[:] = self.phi.x.array
        self._step_count += 1

    def divergence_l2(self) -> float:
        return float(np.sqrt(max(fem.assemble_scalar(self._div_sq_form), 0.0)))

    def kinetic_energy(self) -> float:
        return float(fem.assemble_scalar(self._ke_form))

    def get_pressure_matrix_csr(self) -> sp.csr_matrix:
        """Assemble and return the current pressure Poisson matrix A as CSR."""
        self._A2.zeroEntries()
        fem_petsc.assemble_matrix(self._A2, self._a2_form, bcs=self.bc_p)
        self._A2.assemble()
        return petsc_mat_to_csr(self._A2)
