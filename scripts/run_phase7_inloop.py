"""Phase 7: In-loop FSI2 evaluation across Guarantee Ladder + explicit H4 error-injection study.

Produces reports/phase7_inloop.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from baselines.solvers import amg_cg_solve
from common.benchmark import load_benchmark
from common.config import load_config, save_run_config
from eval.inloop import make_controlled_error_solver, run_inloop_case
from fsi_solver.meshes import build_turek_hron_meshes
from models.guarantee import LearnedPressureSolver
from train.trainer import build_model


def load_checkpoint(ckpt_path: Path, device: str = "cpu"):
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model, mtype = build_model(payload["model_cfg"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, mtype


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument(
        "--part",
        choices=["all", "ref_amg", "h4_biased", "h4_random", "ladder_l1_l2", "ladder_l3"],
        default="all",
    )
    ap.add_argument("--out-json", default="reports/phase7_inloop.json")
    ap.add_argument("--l3-t-end", type=float, default=None)
    args = ap.parse_args()

    import numpy as np

    torch.set_num_threads(1)

    cfg = load_config(args.config)
    reports_dir = Path("reports")
    ckpt_dir = reports_dir / "checkpoints"
    save_run_config(cfg, reports_dir / "runs" / "phase7")

    bench = load_benchmark()
    fsi2_params = bench["cases"]["FSI2"]
    icfg = cfg["inloop"]
    gino_grid = tuple(cfg["training"]["gino_grid"])
    device = cfg["device"]

    meshes = build_turek_hron_meshes(
        h_flag=float(icfg["h_flag"]),
        h_cyl=float(icfg["h_cyl"]),
        h_far=float(icfg["h_far"]),
    )
    dt = float(icfg["dt"])
    resume_ckpt = icfg.get("resume_ckpt")
    t_end = float(icfg["t_end"])
    t_stats = float(icfg["t_stats_start"])
    fcg_rtol = float(icfg["fcg_rtol"])
    out_path = Path(args.out_json)
    ref_npz = reports_dir / "phase7_ref_arr.npz"

    out: dict = (
        json.loads(out_path.read_text())
        if out_path.exists()
        else {"config": icfg, "guarantee_ladder": {}, "h4_error_injection": {}}
    )

    ref_arr = dict(np.load(ref_npz)) if ref_npz.exists() else None

    # 1 & 2. Reference direct solve + Classical AMG-CG
    if args.part in ("all", "ref_amg"):
        print("=== Phase 7.1: Reference FSI2 (Direct LU) ===", flush=True)
        ref_sum, ref_arr = run_inloop_case(
            meshes,
            fsi2_params,
            dt,
            t_end,
            t_stats,
            pressure_solver_fn=None,
            label="ref_direct_lu",
            resume_ckpt=resume_ckpt,
        )
        np.savez(ref_npz, **ref_arr)
        out["reference"] = ref_sum
        print(
            f"  ref_direct_lu: uy={ref_sum['periodic'].get('uy')} wall={ref_sum['wall_s']:.1f}s",
            flush=True,
        )

        print("=== Phase 7.2: Classical Baseline In-Loop (PyAMG-CG) ===", flush=True)
        amg_sum, _ = run_inloop_case(
            meshes,
            fsi2_params,
            dt,
            t_end,
            t_stats,
            pressure_solver_fn=lambda A, b, m: amg_cg_solve(A, b, x0=m.get("phi_prev"), rtol=fcg_rtol),
            ref_arr=ref_arr,
            label="amg_cg_warm",
            resume_ckpt=resume_ckpt,
        )
        out["classical_amg_cg"] = amg_sum
        out_path.write_text(json.dumps(out, indent=2))
        print(
            f"  amg_cg_warm: uy={amg_sum['periodic'].get('uy')} "
            f"traj_err={amg_sum.get('uy_traj_rel_l2', -1):.2e} wall={amg_sum['wall_s']:.1f}s",
            flush=True,
        )

    # 3a. Guarantee ladder Levels 1 & 2
    if args.part in ("all", "ladder_l1_l2"):
        print("=== Phase 7.3a: Learned Solvers Guarantee Ladder (L1 & L2) ===", flush=True)
        for mid in ("m2_gino_rf", "m1_hier", "m0_ff"):
            ckpt_p = ckpt_dir / f"{mid}_best.pt"
            if not ckpt_p.exists():
                continue
            model, mtype = load_checkpoint(ckpt_p, device=device)
            out["guarantee_ladder"].setdefault(mid, {})
            for lv_name, kw in [
                ("L1_standalone", {"level": "standalone"}),
                ("L2_ssor3", {"level": "smoother_k", "smoother": "ssor", "k_smooth": 3}),
            ]:
                lsolver = LearnedPressureSolver(model, mtype, gino_grid=gino_grid, device=device, **kw)
                lsum, _ = run_inloop_case(
                    meshes,
                    fsi2_params,
                    dt,
                    t_end,
                    t_stats,
                    pressure_solver_fn=lsolver,
                    ref_arr=ref_arr,
                    label=f"{mid}_{lv_name}",
                    resume_ckpt=resume_ckpt,
                )
                out["guarantee_ladder"][mid][lv_name] = lsum
                out_path.write_text(json.dumps(out, indent=2))
                print(
                    f"  {mid:10s} {lv_name:14s} | crashed={lsum.get('crashed')} "
                    f"uy={lsum.get('periodic', {}).get('uy')} "
                    f"traj_err={lsum.get('uy_traj_rel_l2', float('nan')):.3e} "
                    f"div={lsum.get('mean_div_l2', float('nan')):.2e} wall={lsum['wall_s']:.1f}s",
                    flush=True,
                )

    # 3b. Guarantee ladder Level 3 (FCG preconditioned; uses m0_rec & m1_hier which converge fastest in FCG)
    if args.part in ("all", "ladder_l3"):
        print("=== Phase 7.3b: Learned Solvers Guarantee Ladder (L3 FCG) ===", flush=True)
        t_end_l3 = float(args.l3_t_end) if args.l3_t_end is not None else t_end
        # Slice ref_arr to match t_end_l3 if shorter horizon used on CPU
        ref_l3 = None
        if ref_arr is not None:
            m_ref = ref_arr["t"] <= t_end_l3 + 1e-9
            ref_l3 = {k: v[m_ref] for k, v in ref_arr.items()}
        for mid in ("m1_hier", "m2_gino_rf"):
            ckpt_p = ckpt_dir / f"{mid}_best.pt"
            if not ckpt_p.exists():
                continue
            model, mtype = load_checkpoint(ckpt_p, device=device)
            out["guarantee_ladder"].setdefault(mid, {})
            lsolver = LearnedPressureSolver(
                model,
                mtype,
                gino_grid=gino_grid,
                device=device,
                level="fcg_precond",
                fcg_rtol=1e-6,
                fcg_max_iter=80,
                fcg_hybrid_smooth=2,
            )
            lsum, _ = run_inloop_case(
                meshes,
                fsi2_params,
                dt,
                t_end_l3,
                t_stats,
                pressure_solver_fn=lsolver,
                ref_arr=ref_l3,
                label=f"{mid}_L3_fcg",
                resume_ckpt=resume_ckpt,
            )
            lsum["l3_t_end"] = t_end_l3
            out["guarantee_ladder"][mid]["L3_fcg"] = lsum
            out_path.write_text(json.dumps(out, indent=2))
            print(
                f"  {mid:10s} L3_fcg         | crashed={lsum.get('crashed')} "
                f"uy={lsum.get('periodic', {}).get('uy')} "
                f"traj_err={lsum.get('uy_traj_rel_l2', float('nan')):.3e} "
                f"div={lsum.get('mean_div_l2', float('nan')):.2e} wall={lsum['wall_s']:.1f}s",
                flush=True,
            )

    # 4. Explicit Hypothesis H4: Controlled pressure error injection
    h4_modes = []
    if args.part in ("all", "h4_biased"):
        h4_modes.append("interface_biased")
    if args.part in ("all", "h4_random"):
        h4_modes.append("random_hf")
    if h4_modes:
        print(
            f"=== Phase 7.4: Hypothesis H4 Controlled Pressure-Error Injection ({h4_modes}) ===",
            flush=True,
        )
        for mode in h4_modes:
            out["h4_error_injection"][mode] = {}
            for eps in icfg["h4_epsilons"]:
                eps_f = float(eps)
                psol = make_controlled_error_solver(eps_f, mode=mode, seed=0)
                h4_sum, _ = run_inloop_case(
                    meshes,
                    fsi2_params,
                    dt,
                    t_end,
                    t_stats,
                    pressure_solver_fn=psol,
                    ref_arr=ref_arr,
                    label=f"h4_{mode}_{eps_f:.0e}",
                    resume_ckpt=resume_ckpt,
                )
                out["h4_error_injection"][mode][f"{eps_f:.0e}"] = h4_sum
                out_path.write_text(json.dumps(out, indent=2))
                print(
                    f"  H4 {mode:16s} eps={eps_f:.0e} | crashed={h4_sum.get('crashed')} "
                    f"uy={h4_sum.get('periodic', {}).get('uy')} "
                    f"traj_err={h4_sum.get('uy_traj_rel_l2', float('nan')):.3e} "
                    f"phase_lag={h4_sum.get('phase_lag_s', float('nan')):.4f}s",
                    flush=True,
                )

    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
