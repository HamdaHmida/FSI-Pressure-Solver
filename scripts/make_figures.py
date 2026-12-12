"""Generate publication-quality matplotlib figures from benchmark and experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_fsi2_trajectory(results_dir: Path, fig_dir: Path) -> None:
    c_path = results_dir / "fsi2_coarse_hist.npz"
    m_path = results_dir / "fsi2_med_hist.npz"
    if not c_path.exists() or not m_path.exists():
        return
    hc = np.load(c_path)
    hm = np.load(m_path)

    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.2), sharex=True)
    axes[0].plot(hc["t"], hc["uy"] * 1e3, lw=1.0, alpha=0.8, label="Coarse (10.7k DOFs, Np=1158)")
    axes[0].plot(hm["t"], hm["uy"] * 1e3, lw=1.1, label="Medium (17.8k DOFs, Np=1910)")
    axes[0].axhline(1.23 + 80.6, color="k", ls="--", lw=0.9, label="TH06 L4 ref (+1.23 ± 80.6 mm)")
    axes[0].axhline(1.23 - 80.6, color="k", ls="--", lw=0.9)
    axes[0].set_ylabel("Tip $u_y$ [mm]")
    axes[0].set_title("Turek–Hron FSI2 Self-Excited Limit Cycle Verification")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")

    axes[1].plot(hc["t"], hc["ux"] * 1e3, lw=1.0, alpha=0.8, label="Coarse")
    axes[1].plot(hm["t"], hm["ux"] * 1e3, lw=1.1, label="Medium")
    axes[1].axhline(-14.58 + 12.44, color="k", ls="--", lw=0.9, label="TH06 L4 ref (-14.58 ± 12.44 mm)")
    axes[1].axhline(-14.58 - 12.44, color="k", ls="--", lw=0.9)
    axes[1].set_xlabel("Time $t$ [s]")
    axes[1].set_ylabel("Tip $u_x$ [mm]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(fig_dir / "fsi2_trajectory.png", dpi=160)
    plt.close(fig)


def plot_solver_profiling(prof_path: Path, fig_dir: Path) -> None:
    if not prof_path.exists():
        return
    data = json.loads(prof_path.read_text())["profiles"]
    meshes = [m for m in ("coarse", "medium", "fine") if any(r["mesh"] == m for r in data)]
    fig, axes = plt.subplots(1, len(meshes), figsize=(4.8 * len(meshes), 4.0), sharey=True)
    if len(meshes) == 1:
        axes = [axes]

    for ax, m in zip(axes, meshes, strict=True):
        rows = [r for r in data if r["mesh"] == m]
        labels = [r["backend"].replace("petsc_", "") for r in rows]
        p_asm = [r["t_pressure_assemble_s"] / r["t_total_s"] * 100 for r in rows]
        p_set = [r["t_pressure_setup_s"] / r["t_total_s"] * 100 for r in rows]
        p_sol = [r["t_pressure_solve_s"] / r["t_total_s"] * 100 for r in rows]
        v_all = [(r["t_fluid_step1_s"] + r["t_fluid_step3_s"]) / r["t_total_s"] * 100 for r in rows]
        other = [100.0 - a - b - c - d for a, b, c, d in zip(p_asm, p_set, p_sol, v_all, strict=True)]

        x = np.arange(len(labels))
        ax.bar(x, p_asm, label="P assemble")
        ax.bar(x, p_set, bottom=p_asm, label="P setup")
        b2 = np.array(p_asm) + np.array(p_set)
        ax.bar(x, p_sol, bottom=b2, label="P solve")
        b3 = b2 + np.array(p_sol)
        ax.bar(x, v_all, bottom=b3, label="Velocity Steps 1+3")
        ax.bar(x, other, bottom=b3 + np.array(v_all), label="Mesh/Solid/Forces")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20)
        ax.set_title(f"Mesh: {m} (Np={rows[0]['n_p_dofs']})")
        ax.set_ylabel("Share of FSI step runtime (%)")
        ax.set_ylim(0, 105)
    axes[-1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "solver_profiling.png", dpi=160)
    plt.close(fig)


def plot_apriori_hypotheses(res_path: Path, fig_dir: Path) -> None:
    if not res_path.exists():
        return
    res = json.loads(res_path.read_text())

    # 1. H1: Depth vs Graph Diameter (clean identical-physics 4-mesh sweep)
    h1 = res.get("phase6_h1_depth_vs_diameter", {})
    if h1:
        depths = sorted(int(k) for k in h1.keys())
        mesh_order = [
            ("xcoarse", "Extra-coarse"),
            ("coarse", "Coarse"),
            ("medium", "Medium"),
            ("fine", "Fine"),
        ]
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        for mesh_key, lbl in mesh_order:
            if mesh_key not in h1[str(depths[0])]:
                continue
            diam = h1[str(depths[0])][mesh_key]["diameter"]
            ys = [h1[str(d)][mesh_key]["median_energy_err"] for d in depths]
            ax.plot(depths, ys, marker="o", lw=1.8, label=f"{lbl} (diam={diam})")
        ax.set_xlabel("Plain Matrix-Graph GNN depth $L$ (message-passing hops)")
        ax.set_ylabel("Median relative $A$-energy error")
        ax.set_title("H1: Plain GNN Degrades Monotonically with Graph Diameter (Identical Physics)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "h1_depth_diameter.png", dpi=160)
        plt.close(fig)

    # 2. H2: Spectral-band errors across models (L1 standalone & L2 +3 SSOR side by side)
    models = res.get("phase5_6_models", {})
    mnames = [m for m in ("m0_ff", "m0_rec", "m1_hier", "m2_gino", "m2_gino_rf") if m in models]
    if mnames:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=False)
        for ax, lv, title in [
            (axes[0], "L1_standalone", "Level 1: Standalone Neural Prediction"),
            (axes[1], "L2_ssor3", "Level 2: Neural + 3 SSOR Sweeps"),
        ]:
            lo, mid, hi = [], [], []
            for mname in mnames:
                sp = models[mname]["ladder"]["test_param"][lv]["spectral"]
                lo.append(sp["low_freq_rel_err"])
                mid.append(sp["mid_freq_rel_err"])
                hi.append(sp["high_freq_rel_err"])
            x = np.arange(len(mnames))
            w = 0.25
            ax.bar(x - w, lo, width=w, label="Low-freq (bottom 10% eigs)")
            ax.bar(x, mid, width=w, label="Mid-freq (10–50%)")
            ax.bar(x + w, hi, width=w, label="High-freq (top 50%)")
            ax.set_xticks(x)
            ax.set_xticklabels(mnames, rotation=18)
            ax.set_ylabel("Relative spectral error")
            ax.set_title(title)
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("H1, H2 & H3: Eigenmode Error Breakdown on Held-Out FSI Mesh (test_param)")
        fig.tight_layout()
        fig.savefig(fig_dir / "h2_spectral_bands.png", dpi=160)
        plt.close(fig)


def plot_inloop_sensitivity(p7_path: Path, fig_dir: Path) -> None:
    if not p7_path.exists():
        return
    res = json.loads(p7_path.read_text())
    h4 = res.get("h4_error_injection", {})
    if not h4:
        return

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    labels = {
        "interface_biased": "Symmetric smooth bias (sin)",
        "antisym_lift_bias": "Antisymmetric lift bias (cos)",
        "random_hf": "High-frequency nodal noise",
        "scale_underpred": "Multiplicative under-prediction $(1-\\alpha)\\phi^*$",
    }
    for mode, entries in h4.items():
        eps_list, traj_err = [], []
        for eps_str, val in entries.items():
            if not val.get("crashed") and "uy_traj_rel_l2" in val:
                eps_list.append(float(eps_str))
                traj_err.append(val["uy_traj_rel_l2"] * 100.0)
        if eps_list:
            order = np.argsort(eps_list)
            ax.loglog(
                np.array(eps_list)[order],
                np.array(traj_err)[order],
                marker="o",
                lw=1.8,
                label=labels.get(mode, mode),
            )

    # Overlay survived L2 neural runs + PyAMG-CG reference line
    amg = res.get("classical_amg_cg", {})
    if "uy_traj_rel_l2" in amg:
        ax.axhline(amg["uy_traj_rel_l2"] * 100.0, color="gray", ls=":", lw=1.2, label="PyAMG-CG ($10^{-7}$)")
    gl = res.get("guarantee_ladder", {})
    for mid, col in [("m1_hier", "tab:purple"), ("m0_ff", "tab:brown")]:
        v = gl.get(mid, {}).get("L2_ssor3", {})
        if not v.get("crashed") and "uy_traj_rel_l2" in v:
            ax.axhline(
                v["uy_traj_rel_l2"] * 100.0,
                color=col,
                ls="--",
                lw=1.3,
                label=f"{mid} L2 (+3 SSOR): {v['uy_traj_rel_l2'] * 100:.2f}%",
            )

    ax.set_xlabel(r"Injected relative pressure-increment error $\varepsilon$")
    ax.set_ylabel("5-period FSI2 tip $u_y$ trajectory rel. $L^2$ error (%)")
    ax.set_title("H4: Coupled FSI2 Trajectory Drift Under Controlled & Learned Pressure Errors")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "h4_error_sensitivity.png", dpi=160)
    plt.close(fig)


def main() -> None:
    results_dir = Path("results")
    fig_dir = Path("assets")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_fsi2_trajectory(results_dir, fig_dir)
    plot_solver_profiling(results_dir / "profiling.json", fig_dir)
    plot_apriori_hypotheses(results_dir / "apriori_results.json", fig_dir)
    plot_inloop_sensitivity(results_dir / "inloop_results.json", fig_dir)
    print(f"Figures written to {fig_dir}")


if __name__ == "__main__":
    main()
