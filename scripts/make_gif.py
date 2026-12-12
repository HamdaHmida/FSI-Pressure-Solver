"""Generate a real-physics animated GIF of the verified Turek–Hron FSI2 limit cycle.

Resumes from the verified medium-mesh limit-cycle checkpoint (results/fsi2_med_t12p5_state.npz)
for one complete oscillation period (~0.52 s), rendering:
  - Top panel: fluid velocity magnitude |v(x, y, t)| on the deforming ALE mesh +
    rigid cylinder + large-deformation SVK elastic beam (+/-82 mm flapping) + wake vortices
  - Bottom panel: synchronized tip displacement u_y(t) and lift force F_L(t) with time cursor

Output: assets/fsi2_simulation.gif
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from dolfinx import fem
from matplotlib.patches import Circle
from PIL import Image

from fsilp.common.benchmark import load_benchmark
from fsilp.fsi_solver.fsi import PartitionedFSISolver
from fsilp.fsi_solver.meshes import build_turek_hron_meshes


def main() -> None:
    out_gif = Path("assets/fsi2_simulation.gif")
    out_gif.parent.mkdir(parents=True, exist_ok=True)

    bench = load_benchmark()
    c = bench["cases"]["FSI2"]
    coupled = build_turek_hron_meshes(h_flag=0.0085, h_cyl=0.014, h_far=0.060)
    fsi = PartitionedFSISolver(
        coupled,
        rho_f=c["rho_f"],
        nu_f=c["nu_f"],
        rho_s=c["rho_s"],
        mu_s=c["mu_s"],
        nu_s=c["nu_s"],
        Ubar=c["Ubar"],
        dt=0.004,
        ramp_time=2.0,
        coupling_method="iqn_ils",
        omega_init=0.25,
        q_reuse=2,
        coupling_rtol=1e-5,
        coupling_atol=1e-8,
        pressure_backend="petsc_lu",
    )

    t0 = fsi.load_state("results/fsi2_med_t12p5_state.npz")
    # Prepare P1 interpolation spaces on fluid and solid meshes for exact vertex plotting
    V_f_p1 = fem.functionspace(coupled.fluid.domain, ("Lagrange", 1, (2,)))
    v_f_p1 = fem.Function(V_f_p1)
    V_s_p1 = fem.functionspace(coupled.solid.domain, ("Lagrange", 1, (2,)))
    u_s_p1 = fem.Function(V_s_p1)

    # DOF -> geometry vertex permutations (exact on reference coords)
    from scipy.spatial import cKDTree

    # V_f_p1 has identical element/DOF layout to mover.V_mesh
    f_d2g = fsi.mover._dof_to_geom
    f_g2d = np.argsort(f_d2g)
    f_tris = fsi.mover._cells_geom.copy()

    s_geom_ref = coupled.solid.domain.geometry.x[:, :2].copy()
    s_dofs_ref = V_s_p1.tabulate_dof_coordinates()[:, :2]
    _, s_g2d = cKDTree(s_dofs_ref).query(s_geom_ref)
    s_tris = coupled.solid.domain.geometry.dofmaps[0].copy()

    # Advance 1 full oscillation period (~0.52 s = 130 steps) and record snapshots every 3 steps
    n_steps = 130
    stride = 3
    frames_data: list[dict] = []
    t_trace, uy_trace, fl_trace = [], [], []

    t_curr = t0
    for step in range(1, n_steps + 1):
        t_next = t0 + step * 0.004
        hist = fsi.run(t_end=t_next, t_start=t_curr, log_every=0, diag_every=100)
        t_curr = t_next
        t_trace.append(t_curr - t0)
        uy_trace.append(hist.uy[-1] * 1e3)
        fl_trace.append(hist.lift[-1])

        if step % stride == 0 or step == 1:
            v_f_p1.interpolate(fsi.fluid.v)
            v_arr = v_f_p1.x.array.reshape(-1, 2)[f_g2d]
            vmag = np.linalg.norm(v_arr, axis=1)
            f_xy = coupled.fluid.domain.geometry.x[:, :2].copy()

            u_s_p1.interpolate(fsi.solid.u)
            u_s_arr = u_s_p1.x.array.reshape(-1, 2)[s_g2d]
            s_xy = s_geom_ref + u_s_arr

            frames_data.append(
                {
                    "idx": step - 1,
                    "t_rel": t_curr - t0,
                    "f_xy": f_xy,
                    "vmag": vmag,
                    "s_xy": s_xy,
                    "uy_mm": hist.uy[-1] * 1e3,
                    "drag": hist.drag[-1],
                    "lift": hist.lift[-1],
                }
            )
            if len(frames_data) % 10 == 0:
                print(
                    f"Captured frame {len(frames_data):2d} "
                    f"(t_rel={t_curr - t0:.3f}s, uy={hist.uy[-1] * 1e3:+.1f}mm)",
                    flush=True,
                )

    t_arr = np.asarray(t_trace)
    uy_arr = np.asarray(uy_trace)
    fl_arr = np.asarray(fl_trace)
    vmax = float(np.percentile([np.max(f["vmag"]) for f in frames_data], 95))
    vmax = min(max(vmax, 1.8), 2.3)

    # Render frames into PIL images
    pil_frames: list[Image.Image] = []
    for fr in frames_data:
        fig = plt.figure(figsize=(9.2, 4.3), dpi=105, facecolor="white")
        gs = fig.add_gridspec(2, 1, height_ratios=[2.35, 1.0], hspace=0.34)

        ax0 = fig.add_subplot(gs[0])
        tri_f = mtri.Triangulation(fr["f_xy"][:, 0], fr["f_xy"][:, 1], f_tris)
        tcf = ax0.tricontourf(
            tri_f, fr["vmag"], levels=np.linspace(0.0, vmax, 36), cmap="turbo", extend="max"
        )
        # Draw subtle ALE mesh wireframe near beam & wake
        ax0.triplot(tri_f, color="white", lw=0.14, alpha=0.18)
        # Draw deformed elastic beam
        tri_s = mtri.Triangulation(fr["s_xy"][:, 0], fr["s_xy"][:, 1], s_tris)
        ax0.tripcolor(
            tri_s,
            np.zeros(fr["s_xy"].shape[0]),
            cmap="Greys",
            vmin=-1.0,
            vmax=0.2,
            edgecolors="#111111",
            linewidth=0.35,
            zorder=5,
        )
        # Rigid cylinder
        ax0.add_patch(Circle((0.2, 0.2), 0.05, facecolor="#2b2d42", edgecolor="white", lw=1.0, zorder=6))
        ax0.set_xlim(0.0, 2.2)
        ax0.set_ylim(0.0, 0.41)
        ax0.set_aspect("equal")
        ax0.set_ylabel("y [m]", fontsize=9)
        ax0.set_title(
            f"Turek–Hron FSI2 (ALE P2/P1 + SVK P2 + IQN-ILS)   |   "
            f"$t - t_0 = {fr['t_rel']:.3f}$ s   |   "
            f"$u_y = {fr['uy_mm']:+6.1f}$ mm   |   $F_D = {fr['drag']:5.1f}$",
            fontsize=9.5,
            fontweight="bold",
        )
        cbar = fig.colorbar(tcf, ax=ax0, fraction=0.022, pad=0.015)
        cbar.set_label(r"$|\mathbf{v}|$ [m/s]", fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)

        ax1 = fig.add_subplot(gs[1])
        ax1.plot(t_arr, uy_arr, color="#1d4ed8", lw=1.7, label=r"Tip $u_y$ [mm]")
        ax1.axvline(fr["t_rel"], color="#dc2626", lw=1.2, ls="--")
        ax1.scatter([fr["t_rel"]], [fr["uy_mm"]], color="#dc2626", s=34, zorder=5)
        ax1.set_xlim(0.0, t_arr[-1])
        ax1.set_ylim(-95, 95)
        ax1.set_xlabel("Cycle time $t - t_0$ [s] (1 full FSI2 period, $f = 1.93$ Hz)", fontsize=9)
        ax1.set_ylabel("$u_y$ [mm]", color="#1d4ed8", fontsize=9)
        ax1.tick_params(axis="y", labelcolor="#1d4ed8", labelsize=8)
        ax1.grid(True, alpha=0.25)

        ax1r = ax1.twinx()
        ax1r.plot(t_arr, fl_arr, color="#059669", lw=1.2, alpha=0.75, label=r"Lift $F_L$")
        ax1r.scatter([fr["t_rel"]], [fr["lift"]], color="#059669", s=24, zorder=4)
        ax1r.set_ylim(-275, 275)
        ax1r.set_ylabel("Lift $F_L$", color="#059669", fontsize=9)
        ax1r.tick_params(axis="y", labelcolor="#059669", labelsize=8)

        fig.subplots_adjust(left=0.075, right=0.90, top=0.91, bottom=0.13)
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
        pil_frames.append(img)

    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=55,  # ~18 fps, smooth ~2.4s loop per FSI2 period
        loop=0,
        optimize=True,
    )
    size_kb = out_gif.stat().st_size / 1024.0
    print(f"Saved {out_gif} ({len(pil_frames)} frames, {size_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
