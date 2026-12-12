"""Resumable chunked Turek-Hron FSI2 verification runner (avoids long single-command timeouts)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fsilp.common.benchmark import check_in_band, fsi2_primary_band, load_benchmark, periodic_stats
from fsilp.fsi_solver.fsi import PartitionedFSISolver
from fsilp.fsi_solver.meshes import build_turek_hron_meshes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--h-flag", type=float, required=True)
    ap.add_argument("--h-cyl", type=float, required=True)
    ap.add_argument("--h-far", type=float, required=True)
    ap.add_argument("--dt", type=float, default=0.004)
    ap.add_argument("--t-end", type=float, required=True)
    ap.add_argument("--t-stats-start", type=float, default=11.0)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{args.name}_state.npz"
    hist_path = out_dir / f"{args.name}_hist.npz"
    json_path = out_dir / f"{args.name}.json"

    bench = load_benchmark()
    c = bench["cases"]["FSI2"]
    band = fsi2_primary_band(bench)
    coupled = build_turek_hron_meshes(h_flag=args.h_flag, h_cyl=args.h_cyl, h_far=args.h_far)

    fsi = PartitionedFSISolver(
        coupled,
        rho_f=c["rho_f"],
        nu_f=c["nu_f"],
        rho_s=c["rho_s"],
        mu_s=c["mu_s"],
        nu_s=c["nu_s"],
        Ubar=c["Ubar"],
        dt=args.dt,
        ramp_time=2.0,
        coupling_method="iqn_ils",
        omega_init=0.25,
        q_reuse=2,
        coupling_rtol=1e-5,
        coupling_atol=1e-8,
        pressure_backend="petsc_lu",
    )

    t_start = 0.0
    prev_hist: dict[str, np.ndarray] | None = None
    if ckpt_path.exists():
        t_start = fsi.load_state(str(ckpt_path))
        if hist_path.exists():
            prev_hist = dict(np.load(hist_path))
        print(f"[{args.name}] Resumed from {ckpt_path} at t={t_start:.3f}", flush=True)

    if args.t_end > t_start + 1e-9:
        t0 = time.perf_counter()
        hist = fsi.run(
            t_end=args.t_end,
            t_start=t_start,
            log_every=args.log_every,
            diag_every=25,
        )
        wall = time.perf_counter() - t0
        fsi.save_state(str(ckpt_path), args.t_end)
        arr = hist.to_arrays()
        if prev_hist is not None:
            arr = {k: np.concatenate([prev_hist[k], arr[k]]) for k in arr}
        np.savez(hist_path, **arr)
        timing = hist.timing_summary()
    else:
        assert prev_hist is not None
        arr = prev_hist
        wall = 0.0
        timing = {}

    stats = {}
    in_band = {}
    if float(arr["t"][-1]) >= args.t_stats_start + 1.0:
        for q in ("ux", "uy", "drag", "lift"):
            try:
                st = periodic_stats(arr["t"], arr[q], t_start=args.t_stats_start)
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

    res = {
        "name": args.name,
        "h_flag": args.h_flag,
        "h_cyl": args.h_cyl,
        "h_far": args.h_far,
        "n_p_dofs": fsi.fluid.Q.dofmap.index_map.size_local,
        "n_v_dofs": fsi.fluid.V.dofmap.index_map.size_local * 2,
        "n_s_dofs": fsi.solid.n_dofs,
        "dt": args.dt,
        "t_end": float(arr["t"][-1]),
        "t_stats_start": args.t_stats_start,
        "chunk_wall_s": wall,
        "min_cell_area_overall": float(np.min(arr["min_cell_area"])),
        "max_abs_uy_mm": float(1e3 * np.max(np.abs(arr["uy"]))),
        "stats": stats,
        "primary_band": band,
        "in_primary_band": in_band,
        "last_chunk_timing": timing,
    }
    json_path.write_text(json.dumps(res, indent=2))
    print(
        f"[{args.name}] Saved state @ t={arr['t'][-1]:.3f} "
        f"(chunk wall={wall:.1f}s, max|uy|={res['max_abs_uy_mm']:.2f}mm)",
        flush=True,
    )
    if stats:
        print(f"[{args.name}] STATS: {json.dumps(stats, indent=2)}", flush=True)
        print(f"[{args.name}] IN_BAND: {json.dumps(in_band, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
