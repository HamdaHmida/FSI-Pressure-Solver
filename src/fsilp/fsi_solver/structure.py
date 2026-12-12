"""Total Lagrangian St. Venant-Kirchhoff (SVK) P2 elastic structure solver.

Supports:
  - Steady nonlinear elasticity (CSM1, CSM2, steady FSI1)
  - Generalized-alpha time integration (Chung & Hulbert 1993) for dynamic FSI (CSM3, FSI2/3)
  - Consistent nodal external load vector on the FSI interface (exact virtual-work duality)
  - Gravity body force for standalone CSM1/2/3 verification
"""

from __future__ import annotations

import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc as fem_petsc
from petsc4py import PETSc

from fsilp.fsi_solver.meshes import TAG_CLAMP, TAG_INTERFACE


class SVKStructureSolver:
    """Nonlinear St. Venant-Kirchhoff P2 solid solver with generalized-alpha time stepping."""

    def __init__(
        self,
        solid_mesh: mesh.Mesh,
        facet_tags: mesh.MeshTags,
        rho_s: float,
        mu_s: float,
        nu_s: float,
        dt: float = 1e-3,
        rho_inf: float = 0.8,
        gravity: tuple[float, float] = (0.0, 0.0),
        steady: bool = False,
        newton_rtol: float = 1e-10,
        newton_atol: float = 1e-11,
        newton_max_it: int = 25,
    ) -> None:
        self.mesh = solid_mesh
        self.facet_tags = facet_tags
        self.rho_s = float(rho_s)
        self.mu_s = float(mu_s)
        self.nu_s = float(nu_s)
        self.lambda_s = 2.0 * self.mu_s * self.nu_s / (1.0 - 2.0 * self.nu_s)
        self.dt = float(dt)
        self.steady = bool(steady)
        self.newton_rtol = newton_rtol
        self.newton_atol = newton_atol
        self.newton_max_it = newton_max_it

        # Generalized-alpha parameters (Chung & Hulbert 1993)
        self.rho_inf = float(rho_inf)
        self.alpha_m = (2.0 * self.rho_inf - 1.0) / (self.rho_inf + 1.0)
        self.alpha_f = self.rho_inf / (self.rho_inf + 1.0)
        self.gamma = 0.5 - self.alpha_m + self.alpha_f
        self.beta = 0.25 * (1.0 - self.alpha_m + self.alpha_f) ** 2

        gdim = solid_mesh.geometry.dim
        self.V = fem.functionspace(solid_mesh, ("Lagrange", 2, (gdim,)))
        self.n_dofs = self.V.dofmap.index_map.size_local * self.V.dofmap.index_map_bs

        # Current trial / state functions
        self.u = fem.Function(self.V, name="u_s")
        self.u_n = fem.Function(self.V, name="u_s_n")
        self.v_n = fem.Function(self.V, name="v_s_n")
        self.a_n = fem.Function(self.V, name="a_s_n")
        self.v = fem.Function(self.V, name="v_s")
        self.a = fem.Function(self.V, name="a_s")

        # Consistent nodal external force vector (n_dofs,) from fluid at t^{n+1} and t^n
        self.f_ext = np.zeros(self.n_dofs, dtype=np.float64)
        self.f_ext_n = np.zeros(self.n_dofs, dtype=np.float64)

        # Clamped boundary (attached to rigid cylinder)
        fdim = solid_mesh.topology.dim - 1
        clamp_facets = facet_tags.find(TAG_CLAMP)
        self.clamp_dofs = fem.locate_dofs_topological(self.V, fdim, clamp_facets)
        zero_vec = np.zeros(gdim, dtype=PETSc.ScalarType)
        self.bc_clamp = fem.dirichletbc(zero_vec, self.clamp_dofs, self.V)
        self.bcs = [self.bc_clamp]

        # Interface DOFs (block indices into V)
        iface_facets = facet_tags.find(TAG_INTERFACE)
        self.iface_block_dofs = fem.locate_dofs_topological(self.V, fdim, iface_facets)
        self.iface_coords = self.V.tabulate_dof_coordinates()[self.iface_block_dofs, :2]

        # Tip control point A(0) = (0.6, 0.2)
        all_coords = self.V.tabulate_dof_coordinates()[:, :2]
        dists = np.linalg.norm(all_coords - np.array([0.6, 0.2]), axis=1)
        self.tip_block_dof = int(np.argmin(dists))
        self.tip_coord_ref = all_coords[self.tip_block_dof].copy()

        # Build UFL residual & Jacobian
        self._g_const = fem.Constant(solid_mesh, np.array(gravity, dtype=PETSc.ScalarType))
        self._dt_const = fem.Constant(solid_mesh, PETSc.ScalarType(self.dt))
        self._build_forms()

    def _pk1(self, u_expr: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        d = self.mesh.geometry.dim
        I = ufl.Identity(d)  # noqa: E741
        F = I + ufl.grad(u_expr)
        E = 0.5 * (F.T * F - I)
        S = self.lambda_s * ufl.tr(E) * I + 2.0 * self.mu_s * E
        return F * S

    def _build_forms(self) -> None:
        v_test = ufl.TestFunction(self.V)
        du = ufl.TrialFunction(self.V)

        P_np1 = self._pk1(self.u)
        if self.steady:
            res_ufl = (
                ufl.inner(P_np1, ufl.grad(v_test)) * ufl.dx
                - self.rho_s * ufl.inner(self._g_const, v_test) * ufl.dx
            )
        else:
            dt = self._dt_const
            a_np1 = (
                (self.u - self.u_n) / (self.beta * dt**2)
                - self.v_n / (self.beta * dt)
                - (0.5 / self.beta - 1.0) * self.a_n
            )
            a_mid = (1.0 - self.alpha_m) * a_np1 + self.alpha_m * self.a_n
            P_n = self._pk1(self.u_n)
            P_mid = (1.0 - self.alpha_f) * P_np1 + self.alpha_f * P_n
            res_ufl = (
                self.rho_s * ufl.inner(a_mid, v_test) * ufl.dx
                + ufl.inner(P_mid, ufl.grad(v_test)) * ufl.dx
                - self.rho_s * ufl.inner(self._g_const, v_test) * ufl.dx
            )

        J_ufl = ufl.derivative(res_ufl, self.u, du)
        self._res_form = fem.form(res_ufl)
        self._J_form = fem.form(J_ufl)

        self._J = fem_petsc.create_matrix(self._J_form)
        self._r = fem_petsc.create_vector(self.V)
        self._du_vec = fem_petsc.create_vector(self.V)

        self._ksp = PETSc.KSP().create(self.mesh.comm)
        self._ksp.setOperators(self._J)
        self._ksp.setType(PETSc.KSP.Type.PREONLY)
        self._ksp.getPC().setType(PETSc.PC.Type.LU)

    def set_interface_nodal_force(self, iface_force: np.ndarray) -> None:
        """Set consistent nodal external force on the interface, shape (n_iface, 2)."""
        self.f_ext[:] = 0.0
        f_view = self.f_ext.reshape(-1, 2)
        f_view[self.iface_block_dofs] = iface_force

    def solve_step(self, init_guess: np.ndarray | None = None, n_load_steps: int = 1) -> int:
        """Solve nonlinear solid equilibrium for u^{n+1} (does NOT commit state to u_n)."""
        if init_guess is not None:
            self.u.x.array[:] = init_guess
        else:
            self.u.x.array[:] = self.u_n.x.array
        # Enforce zero clamp BC on initial guess
        u_view = self.u.x.array.reshape(-1, 2)
        u_view[self.clamp_dofs] = 0.0
        self.u.x.scatter_forward()

        # Effective external nodal load at midpoint (or full load if steady)
        if self.steady:
            f_eff_full = self.f_ext.copy()
        else:
            f_eff_full = (1.0 - self.alpha_f) * self.f_ext + self.alpha_f * self.f_ext_n

        g_full = self._g_const.value.copy()
        zero_vec = np.zeros(self.mesh.geometry.dim, dtype=PETSc.ScalarType)
        bc_du = [fem.dirichletbc(zero_vec, self.clamp_dofs, self.V)]

        def _eval_res(f_eff: np.ndarray) -> float:
            with self._r.localForm() as loc:
                loc.set(0.0)
            fem_petsc.assemble_vector(self._r, self._res_form)
            self._r.array[:] -= f_eff
            self._r.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
            fem_petsc.set_bc(self._r, bc_du)
            return float(self._r.norm())

        total_iters = 0
        for ls in range(1, max(n_load_steps, 1) + 1):
            frac = ls / max(n_load_steps, 1)
            self._g_const.value[:] = frac * g_full
            f_eff = frac * f_eff_full

            r0_norm = None
            for _it in range(1, self.newton_max_it + 1):
                rnorm = _eval_res(f_eff)
                if r0_norm is None:
                    r0_norm = max(rnorm, 1e-30)
                if rnorm <= self.newton_atol or rnorm <= self.newton_rtol * r0_norm:
                    break

                self._J.zeroEntries()
                fem_petsc.assemble_matrix(self._J, self._J_form, bcs=bc_du)
                self._J.assemble()

                self._ksp.setOperators(self._J)
                self._ksp.solve(self._r, self._du_vec)

                du = self._du_vec.array
                du_norm = float(np.linalg.norm(du))
                u_norm = max(float(np.linalg.norm(self.u.x.array)), 1.0)
                self.u.x.array[:] -= du
                self.u.x.scatter_forward()
                total_iters += 1

                if du_norm <= 1e-11 * u_norm:
                    break
            else:
                self._g_const.value[:] = g_full
                raise RuntimeError(
                    f"SVK Newton failed to converge after {self.newton_max_it} iters "
                    f"(rnorm={rnorm:.3e}, r0={r0_norm:.3e})"
                )

        self._g_const.value[:] = g_full

        # Update candidate velocity & acceleration at n+1
        if not self.steady:
            dt = self.dt
            self.a.x.array[:] = (
                (self.u.x.array - self.u_n.x.array) / (self.beta * dt**2)
                - self.v_n.x.array / (self.beta * dt)
                - (0.5 / self.beta - 1.0) * self.a_n.x.array
            )
            self.v.x.array[:] = self.v_n.x.array + dt * (
                (1.0 - self.gamma) * self.a_n.x.array + self.gamma * self.a.x.array
            )
        return total_iters

    def commit_step(self) -> None:
        """Advance stored previous-step state (u_n, v_n, a_n, f_ext_n) <- current solution."""
        self.u_n.x.array[:] = self.u.x.array
        self.v_n.x.array[:] = self.v.x.array
        self.a_n.x.array[:] = self.a.x.array
        self.f_ext_n[:] = self.f_ext

    def interface_displacement(self) -> np.ndarray:
        """Current interface displacement, shape (n_iface, 2)."""
        return self.u.x.array.reshape(-1, 2)[self.iface_block_dofs].copy()

    def tip_displacement(self) -> tuple[float, float]:
        """Displacement (ux, uy) of control point A(0) = (0.6, 0.2)."""
        uv = self.u.x.array.reshape(-1, 2)[self.tip_block_dof]
        return float(uv[0]), float(uv[1])

    def strain_and_kinetic_energy(self) -> tuple[float, float]:
        """Elastic strain energy and kinetic energy of the solid on Omega_s^0."""
        d = self.mesh.geometry.dim
        I = ufl.Identity(d)  # noqa: E741
        F = I + ufl.grad(self.u)
        E = 0.5 * (F.T * F - I)
        W = 0.5 * self.lambda_s * ufl.tr(E) ** 2 + self.mu_s * ufl.inner(E, E)
        e_strain = float(fem.assemble_scalar(fem.form(W * ufl.dx)))
        e_kin = float(fem.assemble_scalar(fem.form(0.5 * self.rho_s * ufl.inner(self.v, self.v) * ufl.dx)))
        return e_strain, e_kin
