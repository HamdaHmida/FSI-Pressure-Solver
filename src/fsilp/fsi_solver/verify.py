"""Sub-solver and coupled FSI verification ladder:
1. Taylor-Green vortex (spatial & temporal convergence order for IPCS P2/P1)
2. Rigid cylinder DFG 2D-1 (Schaefer & Turek 1996) & CFD1 (Turek & Hron 2006)
3. Nonlinear elastic structure CSM1 & CSM2 (Turek & Hron 2006 Tables 9-10)
4. Coupled steady FSI1 (Turek & Hron 2006 Table 13 / Turek et al. 2010 Table 2)
5. Coupled periodic FSI2 (Turek & Hron 2006 Table 14 + independent studies)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

from fsilp.common.benchmark import check_in_band, fsi2_primary_band, load_benchmark, periodic_stats
from fsilp.fsi_solver.fluid import ALEFluidIPCS
from fsilp.fsi_solver.fsi import PartitionedFSISolver
from fsilp.fsi_solver.meshes import (
    TAG_INLET,
    build_rigid_cylinder_mesh,
    build_turek_hron_meshes,
)
from fsilp.fsi_solver.structure import SVKStructureSolver


def run_taylor_green_convergence(
    n_list: tuple[int, ...] = (8, 16, 32),
    dt: float = 5e-3,
    t_end: float = 0.05,
    nu: float = 0.05,
    rho: float = 1.0,
) -> dict:
    """Spatial convergence test for IPCS P2/P1 on the exact 2D Taylor-Green vortex."""
    results = []
    for n in n_list:
        msh = mesh.create_unit_square(MPI.COMM_WORLD, n, n, mesh.CellType.triangle)
        tdim = msh.topology.dim
        fdim = tdim - 1
        msh.topology.create_connectivity(fdim, tdim)
        bdy_facets = mesh.exterior_facet_indices(msh.topology)
        # Tag ALL exterior facets as TAG_INLET (Dirichlet velocity) and pin one pressure DOF
        ft = mesh.meshtags(msh, fdim, bdy_facets, np.full(bdy_facets.size, TAG_INLET, dtype=np.int32))

        def exact_v(coords: np.ndarray, t: float) -> np.ndarray:
            x, y = coords[:, 0], coords[:, 1]
            dec = np.exp(-2.0 * (np.pi**2) * nu * t)
            vx = -np.cos(np.pi * x) * np.sin(np.pi * y) * dec
            vy = np.sin(np.pi * x) * np.cos(np.pi * y) * dec
            return np.column_stack([vx, vy])

        def exact_p(coords: np.ndarray, t: float) -> np.ndarray:
            x, y = coords[:, 0], coords[:, 1]
            dec = np.exp(-4.0 * (np.pi**2) * nu * t)
            return -0.25 * rho * (np.cos(2.0 * np.pi * x) + np.cos(2.0 * np.pi * y)) * dec

        solver = ALEFluidIPCS(
            msh,
            ft,
            rho_f=rho,
            nu_f=nu,
            dt=dt,
            bdf_order=2,
            moving_mesh=False,
            custom_inlet_fn=exact_v,
        )
        # Initialize at t = 0 and t = -dt for clean BDF2 startup
        v_coords = solver.V.tabulate_dof_coordinates()
        q_coords = solver.Q.tabulate_dof_coordinates()
        solver.v_n.x.array[:] = exact_v(v_coords, 0.0).ravel()
        solver.v_nm1.x.array[:] = exact_v(v_coords, -dt).ravel()
        p0 = exact_p(q_coords, 0.0)
        p0 -= p0[solver.p_dir_dofs[0]]  # match pinned pressure gauge
        solver.p_n.x.array[:] = p0
        solver._step_count = 1  # use BDF2 from step 1 with exact history

        n_steps = int(round(t_end / dt))
        for s in range(1, n_steps + 1):
            solver.solve_step(s * dt, step_idx=s, compute_forces=False)
            solver.commit_step()

        # Compute L2 errors (pressure shifted to zero-mean for gauge invariance)
        v_ex = fem.Function(solver.V)
        v_ex.x.array[:] = exact_v(v_coords, t_end).ravel()
        p_ex = fem.Function(solver.Q)
        p_ex_arr = exact_p(q_coords, t_end)
        p_ex.x.array[:] = p_ex_arr - np.mean(p_ex_arr)

        p_num = fem.Function(solver.Q)
        p_num.x.array[:] = solver.p.x.array - np.mean(solver.p.x.array)

        err_v = float(
            np.sqrt(fem.assemble_scalar(fem.form(ufl.inner(solver.v - v_ex, solver.v - v_ex) * ufl.dx)))
        )
        err_p = float(np.sqrt(fem.assemble_scalar(fem.form((p_num - p_ex) ** 2 * ufl.dx))))
        div_l2 = solver.divergence_l2()
        results.append({"n": n, "h": 1.0 / n, "err_v_l2": err_v, "err_p_l2": err_p, "div_l2": div_l2})

    rates_v, rates_p = [], []
    for i in range(1, len(results)):
        r_h = np.log(results[i - 1]["h"] / results[i]["h"])
        rates_v.append(float(np.log(results[i - 1]["err_v_l2"] / results[i]["err_v_l2"]) / r_h))
        rates_p.append(float(np.log(results[i - 1]["err_p_l2"] / results[i]["err_p_l2"]) / r_h))
    return {"levels": results, "rates_v": rates_v, "rates_p": rates_p}


def run_csm_verification(h_flag: float = 0.005) -> dict:
    """Verify steady nonlinear SVK structure solver on Turek-Hron CSM1 and CSM2."""
    bench = load_benchmark()
    coupled = build_turek_hron_meshes(h_flag=h_flag, h_cyl=0.015, h_far=0.08)
    out = {}
    for case_name in ("CSM1", "CSM2"):
        c = bench["cases"][case_name]
        ref = bench["reference"][case_name]
        solid = SVKStructureSolver(
            coupled.solid.domain,
            coupled.solid.facet_tags,
            rho_s=c["rho_s"],
            mu_s=c["mu_s"],
            nu_s=c["nu_s"],
            gravity=tuple(c["gravity"]),
            steady=True,
        )
        iters = solid.solve_step(n_load_steps=4)
        ux, uy = solid.tip_displacement()
        out[case_name] = {
            "n_dofs": solid.n_dofs,
            "newton_iters": iters,
            "ux": ux,
            "uy": uy,
            "ref_ux": ref["ux"],
            "ref_uy": ref["uy"],
            "rel_err_ux": abs(ux - ref["ux"]) / abs(ref["ux"]),
            "rel_err_uy": abs(uy - ref["uy"]) / abs(ref["uy"]),
        }
    return out


def run_dfg_2d1_verification(
    h_cyl: float = 0.008, h_far: float = 0.04, dt: float = 0.02, t_end: float = 6.0
) -> dict:
    """Verify rigid-cylinder fluid solver on Schaefer & Turek (1996) 2D-1 (Re=20 steady)."""
    bench = load_benchmark()
    st = bench["schaefer_turek_1996"]["2D-1"]
    geom = bench["schaefer_turek_1996"]["geometry"]

    dm = build_rigid_cylinder_mesh(
        L=geom["L"],
        H=geom["H"],
        cx=geom["cylinder_center"][0],
        cy=geom["cylinder_center"][1],
        r=geom["cylinder_radius"],
        h_cyl=h_cyl,
        h_far=h_far,
    )
    Ubar = (2.0 / 3.0) * st["Um"]
    solver = ALEFluidIPCS(
        dm.domain,
        dm.facet_tags,
        rho_f=st["rho"],
        nu_f=st["nu"],
        dt=dt,
        H=geom["H"],
        Ubar=Ubar,
        ramp_time=1.0,
        bdf_order=2,
        moving_mesh=False,
    )
    n_steps = int(round(t_end / dt))
    drag, lift = 0.0, 0.0
    for s in range(1, n_steps + 1):
        _, fout = solver.solve_step(s * dt, step_idx=s, compute_forces=(s == n_steps))
        solver.commit_step()
        if s == n_steps:
            drag, lift = fout["drag"], fout["lift"]

    D = 2.0 * geom["cylinder_radius"]
    coeff = 2.0 / (st["rho"] * (Ubar**2) * D)
    cD = coeff * drag
    cL = coeff * lift
    return {
        "n_p_dofs": solver.Q.dofmap.index_map.size_local,
        "n_v_dofs": solver.V.dofmap.index_map.size_local * 2,
        "cD": cD,
        "cL": cL,
        "ref_cD_interval": st["cD"],
        "ref_cL_interval": st["cL"],
        "cD_in_bounds": st["cD"][0] <= cD <= st["cD"][1],
        "cL_in_bounds": st["cL"][0] <= cL <= st["cL"][1],
        "div_l2": solver.divergence_l2(),
    }


def run_cfd1_verification(
    h_flag: float = 0.008, h_cyl: float = 0.012, h_far: float = 0.05, dt: float = 0.02, t_end: float = 6.0
) -> dict:
    """Verify fluid solver on Turek-Hron CFD1 (Re=20, rigid flag)."""
    bench = load_benchmark()
    c = bench["cases"]["CFD1"]
    ref = bench["reference"]["CFD1"]
    coupled = build_turek_hron_meshes(h_flag=h_flag, h_cyl=h_cyl, h_far=h_far)
    solver = ALEFluidIPCS(
        coupled.fluid.domain,
        coupled.fluid.facet_tags,
        rho_f=c["rho_f"],
        nu_f=c["nu_f"],
        dt=dt,
        Ubar=c["Ubar"],
        ramp_time=1.0,
        bdf_order=2,
        moving_mesh=False,
    )
    n_steps = int(round(t_end / dt))
    drag, lift = 0.0, 0.0
    for s in range(1, n_steps + 1):
        _, fout = solver.solve_step(s * dt, step_idx=s, compute_forces=(s == n_steps))
        solver.commit_step()
        if s == n_steps:
            drag, lift = fout["drag"], fout["lift"]
    return {
        "drag": drag,
        "lift": lift,
        "ref_drag": ref["drag"],
        "ref_lift": ref["lift"],
        "rel_err_drag": abs(drag - ref["drag"]) / abs(ref["drag"]),
        "rel_err_lift": abs(lift - ref["lift"]) / abs(ref["lift"]),
    }


def run_fsi1_verification(
    h_flag: float = 0.008,
    h_cyl: float = 0.012,
    h_far: float = 0.055,
    dt: float = 0.02,
    t_end: float = 8.0,
    coupling_method: str = "iqn_ils",
    log_every: int = 50,
) -> dict:
    """Verify coupled partitioned ALE solver on Turek-Hron FSI1 (Re=20 steady)."""
    bench = load_benchmark()
    c = bench["cases"]["FSI1"]
    ref = bench["reference"]["FSI1"]
    coupled = build_turek_hron_meshes(h_flag=h_flag, h_cyl=h_cyl, h_far=h_far)
    t0 = time.perf_counter()
    fsi = PartitionedFSISolver(
        coupled,
        rho_f=c["rho_f"],
        nu_f=c["nu_f"],
        rho_s=c["rho_s"],
        mu_s=c["mu_s"],
        nu_s=c["nu_s"],
        Ubar=c["Ubar"],
        dt=dt,
        ramp_time=2.0,
        coupling_method=coupling_method,
        omega_init=0.25,
        coupling_rtol=1e-6,
        coupling_atol=1e-10,
    )
    hist = fsi.run(t_end=t_end, log_every=log_every, diag_every=25)
    elapsed = time.perf_counter() - t0
    ux, uy, drag, lift = hist.ux[-1], hist.uy[-1], hist.drag[-1], hist.lift[-1]

    # Turek et al. 2010 Table 2 finest-mesh spread across methods
    rows = bench["fsi1_t10_table2"]
    spread = {}
    for q in ("ux", "uy", "drag", "lift"):
        vals = [r[q] for r in rows if q in r]
        spread[q] = (float(min(vals)), float(max(vals)))

    return {
        "n_p_dofs": fsi.fluid.Q.dofmap.index_map.size_local,
        "n_v_dofs": fsi.fluid.V.dofmap.index_map.size_local * 2,
        "n_s_dofs": fsi.solid.n_dofs,
        "dt": dt,
        "t_end": t_end,
        "wall_s": elapsed,
        "ux": ux,
        "uy": uy,
        "drag": drag,
        "lift": lift,
        "ref": ref,
        "t10_spread": spread,
        "in_t10_spread": {
            "ux": spread["ux"][0] <= ux <= spread["ux"][1],
            "uy": spread["uy"][0] <= uy <= spread["uy"][1],
            "drag": spread["drag"][0] <= drag <= spread["drag"][1],
            "lift": spread["lift"][0] <= lift <= spread["lift"][1],
        },
        "rel_err_ref": {
            "ux": abs(ux - ref["ux"]) / abs(ref["ux"]),
            "uy": abs(uy - ref["uy"]) / abs(ref["uy"]),
            "drag": abs(drag - ref["drag"]) / abs(ref["drag"]),
            "lift": abs(lift - ref["lift"]) / abs(ref["lift"]),
        },
        "timing": hist.timing_summary(),
    }


def run_fsi2_verification(
    h_flag: float = 0.008,
    h_cyl: float = 0.014,
    h_far: float = 0.06,
    dt: float = 0.002,
    t_end: float = 12.0,
    t_stats_start: float = 8.0,
    coupling_method: str = "iqn_ils",
    pressure_backend: str = "petsc_lu",
    log_every: int = 250,
    save_history_path: str | Path | None = None,
    checkpoint_at: float | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict:
    """Run Turek-Hron FSI2 (Re=100 periodic) and compare against TH06 Table 14 band."""
    bench = load_benchmark()
    c = bench["cases"]["FSI2"]
    band = fsi2_primary_band(bench)
    coupled = build_turek_hron_meshes(h_flag=h_flag, h_cyl=h_cyl, h_far=h_far)
    t0 = time.perf_counter()
    fsi = PartitionedFSISolver(
        coupled,
        rho_f=c["rho_f"],
        nu_f=c["nu_f"],
        rho_s=c["rho_s"],
        mu_s=c["mu_s"],
        nu_s=c["nu_s"],
        Ubar=c["Ubar"],
        dt=dt,
        ramp_time=2.0,
        coupling_method=coupling_method,
        omega_init=0.25,
        q_reuse=2,
        coupling_rtol=1e-5,
        coupling_atol=1e-8,
        pressure_backend=pressure_backend,
    )
    hist = fsi.run(
        t_end=t_end,
        log_every=log_every,
        diag_every=25,
        checkpoint_at=checkpoint_at,
        checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else None,
    )
    elapsed = time.perf_counter() - t0
    arr = hist.to_arrays()
    if save_history_path is not None:
        p = Path(save_history_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **arr)

    stats = {}
    in_band = {}
    for q in ("ux", "uy", "drag", "lift"):
        try:
            st = periodic_stats(arr["t"], arr[q], t_start=t_stats_start)
            stats[q] = {
                "mean": st.mean,
                "amplitude": st.amplitude,
                "freq_period": st.freq_period,
                "freq_fft": st.freq_fft,
                "n_periods": st.n_periods,
            }
            in_band[q] = {
                "mean": check_in_band(st.mean, band[q]["mean"]),
                "amplitude": check_in_band(st.amplitude, band[q]["amplitude"]),
                "freq": check_in_band(st.freq_period, band[q]["freq"]),
            }
        except ValueError as exc:
            stats[q] = {"error": str(exc)}
            in_band[q] = {"mean": False, "amplitude": False, "freq": False}

    return {
        "n_p_dofs": fsi.fluid.Q.dofmap.index_map.size_local,
        "n_v_dofs": fsi.fluid.V.dofmap.index_map.size_local * 2,
        "n_s_dofs": fsi.solid.n_dofs,
        "dt": dt,
        "t_end": t_end,
        "wall_s": elapsed,
        "stats": stats,
        "primary_band_th06_L34": band,
        "in_primary_band": in_band,
        "min_cell_area_overall": float(np.min(arr["min_cell_area"])),
        "max_div_l2": float(np.max(arr["div_l2"])),
        "timing": hist.timing_summary(),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--step",
        choices=["tg", "csm", "dfg", "cfd1", "fsi1", "fsi2", "ladder"],
        default="ladder",
    )
    ap.add_argument("--out", default="results/verification_ladder.json")
    args = ap.parse_args()

    report: dict = {}
    if args.step in ("tg", "ladder"):
        print("=== 1. Taylor-Green convergence ===", flush=True)
        report["taylor_green"] = run_taylor_green_convergence()
        print(json.dumps(report["taylor_green"], indent=2), flush=True)
    if args.step in ("csm", "ladder"):
        print("=== 2. CSM1 & CSM2 structure ===", flush=True)
        report["csm"] = run_csm_verification()
        print(json.dumps(report["csm"], indent=2), flush=True)
    if args.step in ("dfg", "ladder"):
        print("=== 3. DFG 2D-1 rigid cylinder ===", flush=True)
        report["dfg_2d1"] = run_dfg_2d1_verification()
        print(json.dumps(report["dfg_2d1"], indent=2), flush=True)
    if args.step in ("cfd1", "ladder"):
        print("=== 4. Turek-Hron CFD1 ===", flush=True)
        report["cfd1"] = run_cfd1_verification()
        print(json.dumps(report["cfd1"], indent=2), flush=True)
    if args.step in ("fsi1", "ladder"):
        print("=== 5. Turek-Hron FSI1 ===", flush=True)
        report["fsi1"] = run_fsi1_verification()
        print(json.dumps(report["fsi1"], indent=2), flush=True)
    if args.step == "fsi2":
        print("=== 6. Turek-Hron FSI2 ===", flush=True)
        report["fsi2"] = run_fsi2_verification()
        print(json.dumps(report["fsi2"], indent=2), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
