"""ALE fluid mesh motion: reference-configuration Jacobian-stiffened harmonic extension.

Solves:   -div( k(x_hat) grad(d_f) ) = 0   in Omega_f^0
with      d_f = d_Gamma on Gamma^0,   d_f = 0 on outer walls / inlet / outlet / cylinder.

Using k(x_hat) = (cell_volume)^(-stiffening_power) protects small boundary-layer elements
near the flapping beam from distortion or inversion (Shamanskiy & Simeon 2021). Because
the PDE is posed on the reference mesh Omega_f^0, the matrix is constant, factorized once
at initialization, and never suffers from accumulated distortion over long periodic runs.
"""

from __future__ import annotations

import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc as fem_petsc
from petsc4py import PETSc

from fsilp.fsi_solver.meshes import TAG_CYLINDER, TAG_INLET, TAG_INTERFACE, TAG_OUTLET, TAG_WALLS


class HarmonicMeshMover:
    """Factorized-once Jacobian-stiffened harmonic extension for ALE mesh updates."""

    def __init__(
        self,
        fluid_mesh: mesh.Mesh,
        facet_tags: mesh.MeshTags,
        stiffening_power: float = 1.25,
        mode: str = "elastic",
        nu_mesh: float = 0.38,
    ) -> None:
        self.mesh = fluid_mesh
        self.facet_tags = facet_tags
        self.mode = mode
        self.nu_mesh = float(nu_mesh)
        self.x0 = fluid_mesh.geometry.x.copy()  # (n_geom_nodes, 3)

        # P1 vector space matches P1 mesh geometry DOFs (with permutation map)
        self.V_mesh = fem.functionspace(fluid_mesh, ("Lagrange", 1, (fluid_mesh.geometry.dim,)))
        self.d_f = fem.Function(self.V_mesh, name="mesh_disp")
        self.d_bc_func = fem.Function(self.V_mesh, name="mesh_disp_bc")

        # Map from V_mesh DOF index -> geometry.x row index (matches by coordinates on x0)
        dof_coords = self.V_mesh.tabulate_dof_coordinates()[:, :2]
        geom_coords = self.x0[:, :2]
        # Exact coordinate matching (both are P1 vertices of the same mesh)
        self._dof_to_geom = self._match_coords(dof_coords, geom_coords)

        # Cell-wise stiffening weight k = (cell_area / mean_area)^(-p)
        tdim = fluid_mesh.topology.dim
        DG0 = fem.functionspace(fluid_mesh, ("DG", 0))
        k_fn = fem.Function(DG0)
        cell_vol = ufl.CellVolume(fluid_mesh)
        expr = fem.Expression(cell_vol, DG0.element.interpolation_points)
        k_fn.interpolate(expr)
        vols = k_fn.x.array.copy()
        mean_v = float(np.mean(vols))
        k_fn.x.array[:] = np.power(np.maximum(vols / mean_v, 1e-12), -stiffening_power)

        # Fixed zero-displacement boundaries + moving FSI interface boundary
        fdim = tdim - 1
        fixed_tags = [TAG_INLET, TAG_OUTLET, TAG_WALLS, TAG_CYLINDER]
        fixed_facets = np.concatenate([facet_tags.find(t) for t in fixed_tags if facet_tags.find(t).size > 0])
        iface_facets = facet_tags.find(TAG_INTERFACE)

        self.fixed_dofs = fem.locate_dofs_topological(self.V_mesh, fdim, fixed_facets)
        self.iface_dofs = fem.locate_dofs_topological(self.V_mesh, fdim, iface_facets)

        zero_val = np.zeros(fluid_mesh.geometry.dim, dtype=PETSc.ScalarType)
        bc_fixed = fem.dirichletbc(zero_val, self.fixed_dofs, self.V_mesh)
        self._bc_iface = fem.dirichletbc(self.d_bc_func, self.iface_dofs)
        self._bcs = [bc_fixed, self._bc_iface]

        # Assemble stiffness matrix ONCE on Omega_f^0 and LU-factorize
        u = ufl.TrialFunction(self.V_mesh)
        v = ufl.TestFunction(self.V_mesh)
        if self.mode == "elastic":
            eps_u = 0.5 * (ufl.grad(u) + ufl.grad(u).T)
            eps_v = 0.5 * (ufl.grad(v) + ufl.grad(v).T)
            lam_m = 2.0 * self.nu_mesh / (1.0 - 2.0 * self.nu_mesh)
            sig_u = lam_m * ufl.tr(eps_u) * ufl.Identity(fluid_mesh.geometry.dim) + 2.0 * eps_u
            a_form = fem.form(k_fn * ufl.inner(sig_u, eps_v) * ufl.dx)
        else:
            a_form = fem.form(k_fn * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
        zero_rhs = fem.Constant(fluid_mesh, zero_val)
        L_form = fem.form(ufl.inner(zero_rhs, v) * ufl.dx)

        self._a_form = a_form
        self._L_form = L_form
        # Assemble un-BC'd reference stiffness matrix A0_raw ONCE on Omega_f^0 so
        # Dirichlet lifting never accidentally integrates on the deformed mesh Omega_f(t).
        self._A_raw = fem_petsc.assemble_matrix(a_form)
        self._A_raw.assemble()
        self._A = fem_petsc.assemble_matrix(a_form, bcs=self._bcs)
        self._A.assemble()
        self._b = fem_petsc.create_vector(self.V_mesh)

        # Scalar DOF indices (2*block + c) for fixed and interface Dirichlet rows
        self._fixed_scalar_dofs = np.concatenate([2 * self.fixed_dofs, 2 * self.fixed_dofs + 1])
        self._iface_scalar_dofs = np.concatenate([2 * self.iface_dofs, 2 * self.iface_dofs + 1])

        self._ksp = PETSc.KSP().create(fluid_mesh.comm)
        self._ksp.setOperators(self._A)
        self._ksp.setType(PETSc.KSP.Type.PREONLY)
        pc = self._ksp.getPC()
        pc.setType(PETSc.PC.Type.LU)
        self._ksp.setFromOptions()
        self._ksp.setUp()

        # Cell vertex connectivity for fast bijectivity (min signed area) checks
        fluid_mesh.topology.create_connectivity(tdim, 0)
        self._cells_geom = fluid_mesh.geometry.dofmaps[0]  # (n_cells, 3)

    @staticmethod
    def _match_coords(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """Exact matching of 2D point arrays via KD-tree."""
        from scipy.spatial import cKDTree

        tree = cKDTree(dst)
        dists, idx = tree.query(src)
        if np.max(dists) > 1e-11:
            raise RuntimeError(f"Mesh DOF-to-geometry mismatch: max dist = {np.max(dists):.3e}")
        return idx.astype(np.int32)

    def interface_coords_reference(self) -> np.ndarray:
        """Reference coordinates of P1 interface DOFs, shape (n_iface, 2)."""
        return self.V_mesh.tabulate_dof_coordinates()[self.iface_dofs, :2]

    def solve_displacement(self, iface_disp: np.ndarray) -> np.ndarray:
        """Given interface displacements (n_iface, 2), compute fluid mesh displacement field."""
        arr = self.d_bc_func.x.array.reshape(-1, 2)
        arr[:] = 0.0
        arr[self.iface_dofs] = iface_disp
        self.d_bc_func.x.scatter_forward()

        # Exact reference-configuration Dirichlet lifting: b = -A_raw * d_bc on interior DOFs,
        # b = 0 on fixed DOFs, b = d_bc on interface DOFs.
        self._A_raw.mult(self.d_bc_func.x.petsc_vec, self._b)
        self._b.scale(-1.0)
        self._b.array[self._iface_scalar_dofs] = self.d_bc_func.x.array[self._iface_scalar_dofs]
        self._b.array[self._fixed_scalar_dofs] = 0.0

        self._ksp.solve(self._b, self.d_f.x.petsc_vec)
        self.d_f.x.scatter_forward()
        return self.d_f.x.array.reshape(-1, 2).copy()

    def move_mesh(self, disp_dofs: np.ndarray) -> float:
        """Update fluid_mesh.geometry.x = x0 + disp and return minimum triangle signed area."""
        self.mesh.geometry.x[:, :2] = self.x0[:, :2]
        self.mesh.geometry.x[self._dof_to_geom, :2] += disp_dofs
        min_area = self.min_cell_signed_area()
        if min_area <= 0.0:
            raise RuntimeError(f"ALE mesh inverted! min signed cell area = {min_area:.3e}")
        return min_area

    def reset_mesh(self) -> None:
        self.mesh.geometry.x[:] = self.x0

    def min_cell_signed_area(self) -> float:
        """Minimum signed area across all 2D triangles (positive iff no inverted elements)."""
        pts = self.mesh.geometry.x[self._cells_geom, :2]  # (n_cells, 3, 2)
        v1 = pts[:, 1] - pts[:, 0]
        v2 = pts[:, 2] - pts[:, 0]
        areas = 0.5 * (v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
        return float(np.min(areas))
