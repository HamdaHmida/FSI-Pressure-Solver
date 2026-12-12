"""Resumable chunked Level-3 (FCG preconditioned) in-loop FSI2 evaluation runner."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fsilp.common.benchmark import load_benchmark
from fsilp.common.config import load_config
from fsilp.eval.inloop import summarize_inloop_run
from fsilp.fsi_solver.fsi import PartitionedFSISolver
from fsilp.fsi_solver.meshes import build_turek_hron_meshes
from fsilp.models.guarantee import LearnedPressureSolver
from fsilp.train.trainer import build_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--t-end", type=float, required=True)
    ap.add_argument("--t-stats-start", type=float, default=12.55)
    ap.add_argument("--hybrid-smooth", type=int, default=5)
    ap.add_argument("--fcg-rtol", type=float, default=1e-6)
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    torch.set_num_threads(1)
    cfg = load_config("configs/experiments.yaml")
    icfg = cfg["inloop"]
    gino_grid = tuple(cfg["training"]["gino_grid"])
    fsi2 = load_benchmark()["cases"]["FSI2"]
    meshes = build_turek_hron_meshes(h_flag=icfg["h_flag"], h_cyl=icfg["h_cyl"], h_far=icfg["h_far"])

    pl = torch.load(f"results/checkpoints/{args.model_id}_best.pt", map_location="cpu", weights_only=False)
    m, mt = build_model(pl["model_cfg"])
    m.load_state_dict(pl["state_dict"])
    m.eval()

    lsolver = LearnedPressureSolver(
        m,
        mt,
        gino_grid=gino_grid,
        device="cpu",
        level="fcg_precond",
        fcg_rtol=args.fcg_rtol,
        fcg_max_iter=80,
        fcg_hybrid_smooth=args.hybrid_smooth,
        use_warm_start=True,
    )

    fsi = PartitionedFSISolver(
        meshes,
        rho_f=fsi2["rho_f"],
        nu_f=fsi2["nu_f"],
        rho_s=fsi2["rho_s"],
        mu_s=fsi2["mu_s"],
        nu_s=fsi2["nu_s"],
        Ubar=fsi2["Ubar"],
        dt=float(icfg["dt"]),
        ramp_time=2.0,
        coupling_method="iqn_ils",
        omega_init=0.25,
        q_reuse=2,
        coupling_rtol=1e-5,
        coupling_atol=1e-8,
        pressure_solver_fn=lsolver,
    )

    state_p = Path(f"results/inloop_l3_{args.model_id}_state.npz")
    hist_p = Path(f"results/inloop_l3_{args.model_id}_hist.npz")
    meta_p = Path(f"results/inloop_l3_{args.model_id}.json")

    prev_hist = None
    prev_wall = 0.0
    prev_timing_solves = 0.0
    prev_timing_piters = 0.0
    if state_p.exists() and hist_p.exists():
        t_start = fsi.load_state(str(state_p))
        prev_hist = dict(np.load(hist_p))
        if meta_p.exists():
            old = json.loads(meta_p.read_text())
            prev_wall = float(old.get("wall_s", 0.0))
            prev_timing_solves = float(old.get("timing", {}).get("total_fluid_solves", 0.0))
            prev_timing_piters = prev_timing_solves * float(
                old.get("timing", {}).get("avg_pressure_iters", 0.0)
            )
        print(f"[{args.model_id} L3] Resumed at t={t_start:.3f}", flush=True)
    else:
        t_start = fsi.load_state(str(icfg["resume_ckpt"]))
        print(f"[{args.model_id} L3] Started from {icfg['resume_ckpt']} at t={t_start:.3f}", flush=True)

    t0 = time.perf_counter()
    hist = fsi.run(t_end=args.t_end, t_start=t_start, log_every=args.log_every, diag_every=20)
    wall = time.perf_counter() - t0
    fsi.save_state(str(state_p), args.t_end)
    arr = hist.to_arrays()
    if prev_hist is not None:
        arr = {k: np.concatenate([prev_hist[k], arr[k]]) for k in arr}
    np.savez(hist_p, **arr)

    ts = hist.timing_summary()
    tot_solves = prev_timing_solves + ts["total_fluid_solves"]
    tot_piters = prev_timing_piters + ts["total_fluid_solves"] * ts["avg_pressure_iters"]
    ts["total_fluid_solves"] = tot_solves
    ts["avg_pressure_iters"] = tot_piters / max(tot_solves, 1.0)

    ref_full = dict(np.load("results/inloop_ref_arr.npz"))
    m_ref = ref_full["t"] <= args.t_end + 1e-9
    ref_slice = {k: v[m_ref] for k, v in ref_full.items()}

    summ = summarize_inloop_run(arr, ref_arr=ref_slice, t_stats_start=args.t_stats_start)
    summ["label"] = f"{args.model_id}_L3_fcg"
    summ["crashed"] = False
    summ["t_start"] = 12.5
    summ["l3_t_end"] = args.t_end
    summ["fcg_rtol"] = args.fcg_rtol
    summ["fcg_hybrid_smooth"] = args.hybrid_smooth
    summ["wall_s"] = prev_wall + wall
    summ["timing"] = ts
    meta_p.write_text(json.dumps(summ, indent=2))
    print(
        f"[{args.model_id} L3] DONE t={args.t_end:.3f} | chunk={wall:.1f}s total={summ['wall_s']:.1f}s | "
        f"uy={summ['periodic'].get('uy')} | traj={summ.get('uy_traj_rel_l2', float('nan')):.3e} | "
        f"avg_p_it={ts['avg_pressure_iters']:.1f} | max_p_res={ts['max_pressure_rel_res']:.2e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
