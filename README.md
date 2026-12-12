# Learned Pressure Solvers for Partitioned ALE FSI (Turek–Hron Benchmark)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![FEniCSx 0.11](https://img.shields.io/badge/FEniCSx-dolfinx%200.11-green.svg)](https://fenicsproject.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Ruff](https://img.shields.io/badge/lint-ruff-purple.svg)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Research Question:** *Can a graph or neural-operator pressure solver on a moving unstructured mesh reduce the cost of the pressure Poisson step in a strongly coupled fluid–structure interaction (FSI) simulation while preserving benchmark physical quantities, and what convergence guarantee level is required?*

<p align="center">
  <img src="assets/fsi2_simulation.gif" alt="Turek-Hron FSI2 ALE simulation: fluid velocity magnitude, deforming mesh, flapping SVK beam, and tip displacement/lift trace" width="880"/>
</p>
<p align="center">
  <em>2D Turek–Hron FSI2 limit cycle (17,848 DOFs, Re = 100, ±81.7 mm beam oscillation at 1.93 Hz) computed with the partitioned ALE IPCS (P2/P1) + Total Lagrangian SVK (P2) + IQN-ILS solver.</em>
</p>

---

## Overview & Key Results

Full experimental methodology, tables, and analysis are documented in [`Report/final_report.md`](Report/final_report.md).

### 1. Moving-Mesh Profiling & Amdahl Bound
- In 2D Taylor–Hood $P_2/P_1$ IPCS ($N_v \approx 7.8 N_p$), the pressure Poisson step accounts for **3.5%–9.4%** of total FSI runtime (`1.2%–7.2%` setup + solve) at $N_p \le 4{,}265$, imposing a **$\le 1.08\times$ end-to-end FSI speedup bound** in this 2D discretization.
- Because the ALE mesh deforms on every coupling sub-iteration, linear solver setup does not amortize: factorization and hierarchy setup consume **89%–93%** of `petsc_lu` time and **50%–52%** of Hypre BoomerAMG time.
- On 2D CPU ($N_p = 1{,}158\text{--}1{,}839$), sparse direct LU (`5.22–8.44 ms`) and warm-started PyAMG-CG (`21.3–26.5 ms`, `9–11` iterations) remain faster on wall-clock than eager PyTorch CPU neural solvers (`23.9–76.2 ms` standalone; `1.43–3.51 s` for Level-3 FCG). Moving to a GPU accelerates neural inference by **up to `15.8×`** (see Section 4 below), though host-side moving-mesh geometry rebuilds and Krylov round-trips still prevent net end-to-end speedup at 2D $N_p \le 11{,}313$.

### 2. Hypotheses Summary (H1–H4)

| Hypothesis | Outcome | Quantitative Summary |
|---|---|---|
| **H1 (Receptive-field limit)** — Plain mesh GNN degrades with graph diameter | **Confirmed** | Identical-physics sweep ($L \in \{2,4,8,12\}$, diameters $D \in \{25,36,50,63\}$): energy error increases monotonically with $D$ at every depth (`0.9574 → 0.9630 → 0.9677 → 0.9692` at $L=12$); **99.90%** of `m0_ff` error energy sits in the lowest 10% eigenmodes (`low_freq_err = 0.979`). |
| **H2 (GINO spectral tradeoff)** — Better low-freq, worse high-freq & near walls | **Spectral confirmed; near-wall nuanced** | `m2_gino` reduces low-freq error **2.3×** vs. `m0_ff` (`0.419` vs. `0.979`) with **4.2× higher high-freq error** (`2.652` vs. `0.635`) and residual (`0.999` vs. `0.384`). Adding 2 mesh-refinement layers (`m2_gino_rf`) cuts $L^2$ error 3.2× (`0.429 → 0.133`, energy `0.213`); SDF keeps near-wall/bulk $L^2$ ratio near `0.96–0.99`, while aliasing manifests as high-frequency traction spikes. |
| **H3 (Guarantee ladder)** — Preconditioning or smoothing restores convergence | **Confirmed (Level 3 required)** | All three Level-1 standalone models diverge in-loop (`7.3–55.5 s`, SVK Newton failure). Level 2 (`+3 SSOR`) is architecture-dependent: `m2_gino_rf` (best a-priori energy error `0.144`) still diverges (`38.1 s`), `m1_hier` (`0.838`) survives (`1.02%` trajectory error), and `m0_ff` drifts (`8.84%`). Level 3 (FCG, `rtol=1e-6`) stabilizes every model and recovers reference physics (`< 0.025%` amplitude error, `0.001%` frequency error). |
| **H4 (Coupled feedback)** — Pressure errors bias interface force and FSI response | **Confirmed with IPCS nuance** | Smooth perturbations to the IPCS increment $\phi$ ($\varepsilon \le 2\%$ symmetric, $\le 20\%$ antisymmetric lift bias) are largely self-corrected by $p^{n+1} = p^n + \phi^{n+1}$ (`traj ≈ 1–3×10⁻⁴`). High-frequency noise (`5%`) increases IQN-ILS sub-iterations by **+60%** (`3.08 → 4.92`), multiplicative under-prediction causes monotone drift, and `m0_ff L2` errors inflate fluid kinetic energy (`+3.5%`), lift amplitude (`+5.0%`), and tip trajectory error (`8.84%`). |

### 3. A-Priori Accuracy vs. In-Loop FSI2 Stability

| Solver (In-Loop FSI2, $N_p=1{,}158$, $\Delta t=0.004$) | A-Priori `test_param` Energy Err | Status | Tip $u_y$ Amp [mm] (Ref `82.231`) | Freq [Hz] (Ref `1.92902`) | `uy` Traj. Rel. $L^2$ Err | Fluid KE (Ref `694.00`) |
|---|---:|---|---:|---:|---:|---:|
| **`ref_direct_lu`** | `0` | Stable (5 cyc) | `82.231` | `1.92902` | `0` | `694.00` |
| **`amg_cg_warm` (`1e-7`)** | `~1e-7` | Stable (5 cyc) | `82.229` | `1.92902` | `9.85e-5` | `693.99` |
| `m0_ff` / `m1_hier` / `m2_gino_rf` (**L1 standalone**) | `0.917` / `0.845` / `0.213` | Diverged (`7–56 s`) | — | — | — | — |
| `m2_gino_rf` (**L2 +3 SSOR**) | **`0.144`** | Diverged (`38.1 s`) | — | — | — | — |
| `m0_ff` (**L2 +3 SSOR**) | `0.910` | Drifts (5 cyc) | `83.340` (`+1.35%`) | `1.93237` | `8.84e-2` | `718.31` (`+3.5%`) |
| `m1_hier` (**L2 +3 SSOR**) | `0.838` | Mild drift (5 cyc) | `82.515` (`+0.35%`) | `1.92982` | `1.02e-2` | `698.76` (`+0.7%`) |
| **`m1_hier` (L3 FCG `1e-6`)** | `6.5e-8` | **Exact (2.7 cyc)** | **`82.251`** (`+0.025%`) | **`1.92901`** | **`6.15e-5`** | **`694.00`** |
| **`m2_gino_rf` (L3 FCG `1e-6`)** | `4.0e-7` | **Exact (2.7 cyc)** | **`82.245`** (`+0.017%`) | **`1.92901`** | **`8.43e-5`** | **`694.01`** |

<p align="center">
  <img src="assets/h2_spectral_bands.png" alt="Spectral error breakdown across models M0, M1, M2" width="840"/>
</p>

### 4. CPU vs. GPU Speedup Analysis (Core i5-10300H vs. GTX 1650)

All classical solvers (`PETSc` LU / GAMG / BoomerAMG / ICC, `SciPy` SuperLU / CG / IC-CG, `PyAMG`) and all five neural architectures were benchmarked on CPU (1-thread & 4-thread Intel Core i5-10300H) vs. GPU (NVIDIA GeForce GTX 1650, 4 GB) across four moving-mesh FSI2 scales up to `xfine` ($N_p = 11{,}313$). Full breakdown in [`Report/cpu_vs_gpu_report.md`](Report/cpu_vs_gpu_report.md).

| Method | Device | `coarse` ($1{,}158$) [ms] | `xfine` ($11{,}313$) [ms] | GPU Speedup vs. 1T / 4T CPU (`xfine`) |
|---|---|---:|---:|---:|
| **`petsc_lu`** | CPU | **`0.59`** | `23.61` | — |
| **`petsc_cg_gamg`** (`1e-7`) | CPU | `1.38` | **`12.50`** | — |
| `amg_cg_warm` (PyAMG, `1e-7`) | CPU | `10.95` | `48.92` | — |
| `m2_gino` (pure NN forward) | GPU | `3.00` | **`9.15`** | **15.2× / 10.1×** |
| `m2_gino_rf` (pure NN forward) | GPU | `3.92` | `13.00` | **12.6× / 9.9×** |
| `m0_ff` (L1 standalone, end-to-end) | GPU | `4.85` | **`22.70`** | **6.5× / 5.4×** |
| `m2_gino_rf` (L1 standalone, end-to-end) | GPU | `17.20` | `124.03` | **2.5× / 1.9×** |
| `m1_hier` (L3 FCG, `1e-6`) | GPU | `243.1` | `699.3` | **12.3× / 8.9×** |
| `m2_gino_rf` (L3 FCG, `1e-6`) | GPU | `164.7` | `922.4` | **13.1× / 8.7×** |

**Key Speedup Insights:**
- **Raw GPU compute wins clearly at larger meshes**: Pure GPU inference reaches **12.4×–15.8×** speedup over 1-thread CPU (**9.3×–10.1×** vs. 4-thread CPU) on `xfine`—and up to **26.9×** on wider GINO models (`hidden=128`, grid `96×32`)—making `m2_gino`'s forward pass (`9.15 ms`) faster than `petsc_lu` (`23.61 ms`) and competitive with `petsc_cg_gamg` (`12.50 ms`). Per-epoch training is also **1.7×–3.2× faster** on GPU even at `coarse` batch size 1.
- **GINO's end-to-end bottleneck is CPU geometry rebuild, not neural inference**: On `xfine`, rebuilding GINO's moving-mesh radius graph and SDF on CPU (`build_gino_geometry()`) takes **`108–110 ms`** (`~89%` of GPU L1 runtime), erasing the GPU forward-pass gain (`124.0 ms` vs. `12.50 ms` for `petsc_cg_gamg`). Without that KD-tree overhead, plain `m0_ff` L1 on GPU (`22.70 ms`) slightly beats `petsc_lu` (`23.61 ms`), though standalone L1 diverges in-loop.
- **Guaranteed Level-3 FCG remains host-roundtrip bound**: GPU cuts Level-3 FCG time by **8.0×–15.4×** on `xfine` (`12.1 s → 0.92 s` for `m2_gino_rf`), yet 30–60 outer Krylov iterations with CPU↔GPU residual transfers and CPU SSOR sweeps still trail `petsc_cg_gamg` by **56×–74×**.
- **Path to net GPU speedup**: Pull GINO back to the fixed ALE reference mesh $\Omega_f^0$ (building the radius graph once instead of every sub-iteration, or using a GPU neighbor search), move the Krylov + smoother loop entirely onto GPU, and target 3D / $N_p \ge 10^5$ meshes where classical setup costs grow steeply.

<p align="center">
  <img src="assets/cpu_vs_gpu_speedup.png" alt="CPU vs GPU pressure-solver speedup benchmark across moving-mesh ALE FSI2 scales" width="880"/>
</p>

---

## Installation

Create the conda-forge environment from [`environment.yml`](environment.yml) (or install the required `conda-forge` packages into an existing Python 3.11+ environment), then install `fsilp` in editable mode:

```bash
conda env create -f environment.yml
conda activate fsilp
make install   # python -m pip install --no-deps --no-build-isolation -e .
make check     # ruff check . && python -m pytest -v
```

An explicit lockfile is tracked in [`environment.lock.txt`](environment.lock.txt).

---

## Usage

### Inference & FSI Simulation (`scripts/run_fsi.py`)

Run any benchmark case (`FSI1`, `FSI2`, `FSI3`), mesh preset (`coarse`, `medium`, `fine`), and classical or learned pressure solver:

```bash
# Reference PETSc Direct LU
python scripts/run_fsi.py --case FSI2 --solver petsc_lu --mesh coarse --t-end 2.0

# Classical iterative solvers (PETSc BoomerAMG / GAMG / ICC, or Python CG / IC-CG / PyAMG-CG)
python scripts/run_fsi.py --case FSI2 --solver petsc_hypre --mesh coarse --t-end 2.0 --rtol 1e-7
python scripts/run_fsi.py --case FSI2 --solver amg_cg      --mesh coarse --t-end 2.0 --rtol 1e-7

# Learned-preconditioned Flexible CG (Guarantee Level 3)
python scripts/run_fsi.py --case FSI2 --solver m1_fcg --mesh coarse --t-end 1.0 --rtol 1e-6 \
    --checkpoint results/checkpoints/m1_hier_best.pt

python scripts/run_fsi.py --case FSI2 --solver m2_fcg --mesh coarse --t-end 1.0 --rtol 1e-6 \
    --checkpoint results/checkpoints/m2_gino_rf_best.pt

# One-shot learned warm-start into classical CG
python scripts/run_fsi.py --case FSI2 --solver m2_warmstart_cg --mesh coarse --t-end 1.0 --rtol 1e-7 \
    --checkpoint results/checkpoints/m2_gino_rf_best.pt

# Level 1 (standalone) or Level 2 (+k SSOR sweeps)
python scripts/run_fsi.py --case FSI2 --solver m1_ssor --k-smooth 3 --mesh coarse --t-end 1.0
```

Run `python scripts/run_fsi.py --help` for all options (`--resume-ckpt`, `--save-state`, `--save-history`, `--out-json`, `--hybrid-smooth`, custom mesh sizing, `--device cuda`).

### Training, Evaluation & Reproduction (`scripts/`)

```bash
# 1. Sub-solver verification ladder (Taylor-Green, CSM1/2, DFG 2D-1, CFD1, FSI1) & FSI2 convergence
python -m fsilp.fsi_solver.verify --step ladder --out results/verification_ladder.json
python scripts/verify_fsi2.py --name fsi2_coarse --h-flag 0.011 --h-cyl 0.018 --h-far 0.075 --t-end 15.0

# 2. Moving-mesh profiling & zero-leakage HDF5 pressure dataset
python scripts/generate_dataset.py --config configs/experiments.yaml

# 3. Classical baselines, loss ablation, 3-seed model training (M0/M1/M2), spectral & H1 sweep
python scripts/train.py --config configs/experiments.yaml

# 4. In-loop FSI2 guarantee ladder (L1/L2/L3) & H4 controlled error injection
python scripts/evaluate_inloop.py --config configs/experiments.yaml

# 5. CPU vs. GPU solver benchmark across mesh scales (coarse -> xfine)
python scripts/benchmark_cpu_vs_gpu.py --stage all

# 6. Figures & FSI2 limit-cycle animation
python scripts/make_figures.py
python scripts/make_gif.py
```

---

## Repository Structure

```text
├── src/fsilp/
│   ├── fsi_solver/    # Partitioned ALE IPCS (P2/P1) fluid, SVK (P2) solid, elastic ALE mover, IQN-ILS/Aitken
│   ├── data/          # HDF5 pressure-system extraction & zero-leakage simulation/parameter split checks
│   ├── graphs/        # Resolution-invariant FEM L2 RHS scaling, matrix-graph & GINO SDF/grid builders
│   ├── baselines/     # Direct LU, Jacobi, CG, IC-CG, PyAMG-CG, Flexible CG (setup + solve timing)
│   ├── models/        # M0 (FF & recurrent GNN), M1 (AMG-coarsened U-Net), M2 (GINO+SDF+refine), L1–L3 wrapper
│   ├── train/         # Volume-weighted losses (supervised, residual, energy, grad_consistency) & trainer
│   ├── eval/          # A-priori spectral/diameter/near-wall eval & in-loop FSI2 + H4 injection harness
│   └── common/        # Config inheritance, seeding, Turek–Hron benchmark statistics & provenance helpers
├── scripts/           # Training (train.py), inference CLI (run_fsi.py), dataset, evaluation & plotting scripts
├── configs/           # Experiment YAML & Turek–Hron / Schäfer–Turek reference tables
├── assets/            # Figures and FSI2 simulation GIF
├── Report/            # Research report, verification/profiling reports, dataset card, literature & theory notes
├── results/           # JSON outputs from verification, profiling, a-priori and in-loop benchmarks
└── tests/             # Unit and verification test suite (pytest)
```

---

## Documentation & Reports

All written documentation and technical reports live in [`Report/`](Report/):

- **Research Report**: [`Report/final_report.md`](Report/final_report.md)
- **CPU vs. GPU Speedup Benchmark**: [`Report/cpu_vs_gpu_report.md`](Report/cpu_vs_gpu_report.md)
- **Solver Verification Report (FSI1 & FSI2 convergence)**: [`Report/verification_report.md`](Report/verification_report.md)
- **Moving-Mesh Profiling & Speedup Ceiling**: [`Report/profiling_report.md`](Report/profiling_report.md)
- **Dataset Card**: [`Report/dataset_card.md`](Report/dataset_card.md)
- **Mathematical Formulation of the ALE FSI Solver**: [`Report/solver_scheme.md`](Report/solver_scheme.md)
- **Literature Review**: [`Report/literature_note.md`](Report/literature_note.md)
- **Theory Notes ([`Report/theory/`](Report/theory/))**:
  1. [Projection Method & Helmholtz–Hodge Decomposition](Report/theory/01_projection_helmholtz_hodge.md)
  2. [Pressure BC on a Moving Wall & RHS Structure](Report/theory/02_moving_wall_pressure_bc.md)
  3. [Spectrum & Conditioning on Deformed ALE Meshes](Report/theory/03_deformed_mesh_conditioning.md)
  4. [Added-Mass Effect & Partitioned Coupling Stability](Report/theory/04_added_mass_coupling_stability.md)
  5. [Message Passing as Smoothing & the Receptive-Field Limit (H1)](Report/theory/05_message_passing_receptive_field.md)
  6. [Low-Pass Behaviour of a Truncated Latent Fourier Grid (GINO, H2)](Report/theory/06_gino_spectral_lowpass.md)
  7. [Algebraic Pressure Residual Equals Post-Correction Divergence](Report/theory/07_residual_equals_divergence.md)

---

## References

- Turek & Hron (2006), *Proposal for numerical benchmarking of FSI between an elastic object and laminar incompressible flow*, LNCSE 53, Springer.
- Turek, Hron, Razzaq, Wobker & Schäfer (2010), *Numerical benchmarking of FSI: a comparison of different discretization and solution approaches*, LNCSE 73, Springer.
- Causin, Gerbeau & Nobile (2005), *Added-mass effect in the design of partitioned algorithms for FSI*, CMAME 194.
- Degroote, Bathe & Vierendeels (2009), *Performance of a new partitioned procedure versus a monolithic procedure in FSI (IQN-ILS)*, Computers & Structures 87.
- Tompson et al. (ICML 2017); Hsieh et al. (ICLR 2019); Um et al. (NeurIPS 2020); Li et al. (ICML 2023, NeurIPS 2023 GINO); Haeusner et al. (TMLR 2024); Zhang et al. (HINTS, Nature Machine Intelligence 2024); Rudikov et al. (FCG-NO).
