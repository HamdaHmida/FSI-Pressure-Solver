"""Verification tests: SPD matrix, mesh motion, Taylor-Green, CSM1/2, DFG 2D-1, FSI1."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from fsilp.fsi_solver.fluid import ALEFluidIPCS
from fsilp.fsi_solver.mesh_motion import HarmonicMeshMover
from fsilp.fsi_solver.meshes import build_turek_hron_meshes
from fsilp.fsi_solver.verify import (
    run_csm_verification,
    run_dfg_2d1_verification,
    run_fsi1_verification,
    run_taylor_green_convergence,
)


@pytest.mark.dolfinx
def test_pressure_matrix_spd_undeformed_and_deformed():
    """Pressure Poisson matrix A must be strictly symmetric positive definite on moving meshes."""
    coupled = build_turek_hron_meshes(h_flag=0.015, h_cyl=0.025, h_far=0.10)
    mover = HarmonicMeshMover(coupled.fluid.domain, coupled.fluid.facet_tags, stiffening_power=1.0)
    fluid = ALEFluidIPCS(
        coupled.fluid.domain,
        coupled.fluid.facet_tags,
        rho_f=1e3,
        nu_f=1e-3,
        dt=1e-2,
        Ubar=0.2,
    )

    for amp in (0.0, 0.06):  # undeformed and large 60 mm upward deflection
        coords_if = mover.interface_coords_reference()
        s = np.clip((coords_if[:, 0] - 0.25) / 0.35, 0.0, 1.0)
        disp_if = np.column_stack([-0.15 * amp * s**2, amp * s**2])
        dm = mover.solve_displacement(disp_if)
        min_area = mover.move_mesh(dm)
        assert min_area > 0.0
        # Regression check: re-solving while mesh is deformed must give the exact same field
        dm_again = mover.solve_displacement(disp_if)
        assert np.max(np.abs(dm_again - dm)) < 1e-13

        A = fluid.get_pressure_matrix_csr()
        asym = np.linalg.norm((A - A.T).data) / max(np.linalg.norm(A.data), 1e-30)
        assert asym < 1e-14, f"Matrix not symmetric: rel asym = {asym}"
        # Dense eigencheck on small mesh confirms strict positive definiteness
        eigs = sla.eigvalsh(A.toarray())
        assert eigs[0] > 0.0, f"Matrix not SPD: lambda_min = {eigs[0]}"


@pytest.mark.dolfinx
def test_taylor_green_spatial_convergence_order():
    """IPCS P2/P1 must achieve ~3rd-order velocity and ~2nd-order pressure spatial convergence."""
    res = run_taylor_green_convergence(n_list=(8, 16, 32), dt=2e-3, t_end=0.02, nu=0.05)
    assert res["rates_v"][-1] > 2.5, f"Velocity order too low: {res['rates_v']}"
    assert res["rates_p"][-1] > 1.7, f"Pressure order too low: {res['rates_p']}"
    assert res["levels"][-1]["div_l2"] < 2e-2


@pytest.mark.dolfinx
def test_csm1_and_csm2_match_turek_hron():
    """SVK P2 structure must reproduce Turek-Hron CSM1 and CSM2 within 1%."""
    res = run_csm_verification(h_flag=0.005)
    for case in ("CSM1", "CSM2"):
        assert res[case]["rel_err_ux"] < 0.015, f"{case} ux err: {res[case]}"
        assert res[case]["rel_err_uy"] < 0.01, f"{case} uy err: {res[case]}"


@pytest.mark.dolfinx
def test_dfg_2d1_rigid_cylinder():
    """Rigid cylinder at Re=20 must match Schaefer-Turek (1996) 2D-1 drag & lift."""
    res = run_dfg_2d1_verification(h_cyl=0.01, h_far=0.05, dt=0.025, t_end=5.0)
    assert 5.50 <= res["cD"] <= 5.65, f"cD out of range: {res}"
    assert 0.008 <= res["cL"] <= 0.013, f"cL out of range: {res}"


@pytest.mark.dolfinx
@pytest.mark.slow
def test_fsi1_steady_within_turek_2010_spread():
    """FSI1 steady coupled response must fall within Turek et al. (2010) Table 2 spread."""
    res = run_fsi1_verification(h_flag=0.008, h_cyl=0.012, h_far=0.055, dt=0.02, t_end=8.0, log_every=0)
    assert res["rel_err_ref"]["ux"] < 0.03, res
    assert res["rel_err_ref"]["uy"] < 0.03, res
    assert res["rel_err_ref"]["drag"] < 0.01, res
    assert res["rel_err_ref"]["lift"] < 0.03, res
