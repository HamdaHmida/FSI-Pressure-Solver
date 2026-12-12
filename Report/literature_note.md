# Literature Note: Anchor Papers and Novelty Check

> **Verification & Honesty Statement**
> Every bibliographic entry and claim below was checked against an accessible primary page
> (proceedings page, arXiv abstract/HTML, OpenReview, or journal PDF) on 2026-12-10.
> Where full-text experimental tables could not be fetched (only abstract/proceedings metadata
> was read), specific baseline details or numbers are explicitly marked **UNVERIFIED**.
> Weaknesses are labeled **[Author-stated]** vs. **[Our analysis for moving-mesh FSI]**.

---

## 1. Verification Table (Anchor References)

| Key | Verified Title | Authors | Venue / Year | Identifier / Checked URL |
|---|---|---|---|---|
| **TH06** | Proposal for Numerical Benchmarking of Fluid–Structure Interaction Between an Elastic Object and Laminar Incompressible Flow | S. Turek, J. Hron | LNCSE 53, Springer, 2006 (pp. 371–385) | Checked via Scribd PDF copy (note: non-publisher pagination) |
| **T10** | Numerical Benchmarking of Fluid-Structure Interaction: A Comparison of Different Discretization and Solution Approaches | S. Turek, J. Hron, M. Razzaq, H. Wobker, M. Schäfer | LNCSE 73, Springer, 2010 (pp. 413–424) | `scispace.com/pdf/numerical-benchmarking-of-fluid-structure-interaction-a-1bpprijkof.pdf` |
| **ST96** | Benchmark Computations of Laminar Flow Around a Cylinder | M. Schäfer, S. Turek (with F. Durst, E. Krause, R. Rannacher) | Notes on Numerical Fluid Mechanics 52, Vieweg, 1996 | `karlin.mff.cuni.cz/~hron/NMMO403/dfg_benchmark_results.pdf` |
| **CGN05** | Added-mass effect in the design of partitioned algorithms for fluid-structure problems | P. Causin, J.-F. Gerbeau, F. Nobile | *Comput. Methods Appl. Mech. Engrg.* 194(42–44):4506–4527, 2005 | `inria.hal.science/inria-00071499v1/document` |
| **Tompson17** | Accelerating Eulerian Fluid Simulation With Convolutional Networks | J. Tompson, K. Schlachter, P. Sprechmann, K. Perlin | ICML 2017, PMLR 70:3424–3433 | `proceedings.mlr.press/v70/tompson17a.html`, `arXiv:1607.03597` |
| **Hsieh19** | Learning Neural PDE Solvers with Convergence Guarantees | J.-T. Hsieh, S. Zhao, S. Eismann, L. Mirabella, S. Ermon | ICLR 2019 | `openreview.net/forum?id=rklaWn0qK7`, `arXiv:1906.01200` |
| **Rahaman19** | On the Spectral Bias of Neural Networks | N. Rahaman, A. Baratin, D. Arpit, F. Draxler, M. Lin, F. A. Hamprecht, Y. Bengio, A. Courville | ICML 2019, PMLR 97:5301–5310 | `proceedings.mlr.press/v97/rahaman19a.html`, `arXiv:1806.08734` |
| **Um20** | Solver-in-the-Loop: Learning from Differentiable Physics to Interact with Iterative PDE-Solvers | K. Um, R. Brand, Y. (R.) Fei, P. Holl, N. Thuerey | NeurIPS 2020 | `proceedings.neurips.cc/paper/2020/hash/43e4e6a6f341e00671e123714de019a8-Abstract.html`, `arXiv:2007.00016` |
| **Li23-PCG** | Learning Preconditioners for Conjugate Gradient PDE Solvers | Y. Li, P. Y. Chen, T. Du, W. Matusik | ICML 2023 | `openreview.net/forum?id=3XeVnDFcFk`, `arXiv:2305.16432` |
| **Li23-GINO** | Geometry-Informed Neural Operator for Large-Scale 3D PDEs | Z. Li, N. B. Kovachki, C. Choy, B. Li, J. Kossaifi, S. Otta, M. A. Nabian, M. Stadler, C. Hundt, K. Azizzadenesheli, A. Anandkumar | NeurIPS 2023 (Vol. 36) | `arxiv.org/abs/2309.00583`, `openreview.net/forum?id=86dXbqT5Ua` |
| **Haeusner24** | Neural Incomplete Factorization: Learning Preconditioners for the Conjugate Gradient Method | P. Häusner, O. Öktem, J. Sjölund | TMLR 2024 (Oct 2024; LoG 2024 Journal Track) | `openreview.net/forum?id=FozLrZ3CI5`, `arXiv:2305.16368` |
| **Rudikov24** | Neural Operators Meet Conjugate Gradients: The FCG-NO Method for Efficient PDE Solving | A. Rudikov, V. Fanaskov, E. Muravleva, Y. M. Laevsky, I. Oseledets | ICML 2024, PMLR 235 | `proceedings.mlr.press/v235/rudikov24a.html`, `arXiv:2402.05598` |
| **Zhang24-HINTS** | Blending Neural Operators and Relaxation Methods in PDE Numerical Solvers (HINTS) | E. Zhang, A. Kahana, A. Kopaničáková, E. Turkel, R. Ranade, J. Pathak, G. E. Karniadakis | *Nature Machine Intelligence* 6(11):1303–1313, 2024 | `arxiv.org/abs/2208.13273` (author list beyond first two: verified on arXiv/NMI metadata; exact middle-author ordering UNVERIFIED from PDF) |

---

## 2. Per-Paper Summaries (Claim, Baseline, Weakness for Moving-Mesh FSI)

### 2.1 Tompson et al. (ICML 2017) — *Accelerating Eulerian Fluid Simulation With Convolutional Networks*
- **Claim**: Replaces the pressure projection linear solve in an operator-splitting Eulerian incompressible Euler solver (2D/3D graphics smoke/fluid) with a tailored CNN trained with an unsupervised/semi-supervised divergence-minimization loss, yielding fixed latency and real-time visually realistic simulations.
- **Baselines**: Classical iterative Poisson solvers on regular grids (Jacobi / PCG — exact solver details in experimental tables: UNVERIFIED from full PDF).
- **Weaknesses**:
  - **[Our analysis]** Strictly regular Cartesian grid with fixed stencil; cannot handle unstructured body-fitted moving ALE meshes where matrix entries change every sub-iteration.
  - **[Our analysis]** Standalone CNN gives no convergence guarantee; evaluated on visual realism and long-term divergence in graphics rather than quantitative physical forces (drag/lift) or coupled FSI stability.

### 2.2 Hsieh et al. (ICLR 2019) — *Learning Neural PDE Solvers with Convergence Guarantees*
- **Claim**: Learns a neural modification to an existing linear iterative PDE solver (stationary splitting / relaxation) that provably preserves convergence to the exact discrete solution (fixed-point consistency + spectral radius control) while accelerating convergence on target PDE families.
- **Baselines**: Hand-crafted iterative linear solvers (Jacobi / Gauss-Seidel / multigrid-style baselines — exact table entries: UNVERIFIED from full PDF).
- **Weaknesses**:
  - **[Our analysis]** Designed around structured grids / fixed operator families; extending a stationary linear iterator to an unstructured moving-mesh matrix $A(t)$ that changes at every FSI sub-iteration requires either conditioning on $A(t)$ (graph input) or wrapping inside a flexible Krylov method.

### 2.3 Li, Chen, Du, Matusik (ICML 2023) — *Learning Preconditioners for Conjugate Gradient PDE Solvers*
- **Claim**: Uses a GNN operating on the sparse matrix graph to predict a lower-triangular factor $L$ (same sparsity pattern as $A$) forming an SPD preconditioner $M^{-1} = (L L^T)^{-1}$ for PCG on 2D/3D linear second-order elliptic PDEs, trained with a PDE-data-informed loss rewriting classical preconditioner metrics.
- **Baselines**: Classical PCG preconditioners (Jacobi, IC(0), AMG — exact wall-clock setup-vs-solve breakdown in tables: UNVERIFIED from full PDF).
- **Weaknesses**:
  - **[Our analysis]** Because $L$ preserves $A$'s sparsity pattern, triangular solves remain local and cannot capture global low-frequency Green's function modes on meshes with large graph diameter (directly relates to our H1).
  - **[Our analysis]** Evaluated on static elliptic PDE problems, not coupled moving-mesh FSI where matrix assembly, graph extraction, and GNN inference must amortize within a single time step (or sub-iteration) against fast sparse direct / AMG-CG solves.

### 2.4 Häusner, Öktem, Sjölund (TMLR 2024) — *Neural Incomplete Factorization (NeuralIF)*
- **Claim**: Replaces hand-engineered incomplete Cholesky factorizations with a GNN that maps a sparse SPD matrix $A$ directly to a lower-triangular factor $L$ for PCG, trained via a stochastic Frobenius-norm approximation requiring only sparse matrix-vector products (no ground-truth solutions needed).
- **Baselines**: Classical IC(0) and other standard CG preconditioners (exact wall-clock tables: UNVERIFIED from full PDF).
- **Weaknesses**:
  - **[Our analysis]** Same sparsity-pattern locality limit as Li et al. (2023) for large-diameter unstructured channel meshes.
  - **[Our analysis]** Generating $L$ via GNN inference has a per-matrix setup cost; in ALE FSI where $A$ changes at every coupling sub-iteration, setup + triangular solve cost must beat classical IC(0)/AMG setup + solve on identical hardware.

### 2.5 Rudikov et al. (ICML 2024) — *Neural Operators Meet Conjugate Gradients (FCG-NO)*
- **Claim**: Uses a discretization-invariant neural operator as a *nonlinear* preconditioner inside Flexible Conjugate Gradients (FCG), exploiting FCG theory so the preconditioner needs neither linearity nor SPD matrix form, runs in $O(N)$ operations, and transfers across resolutions.
- **Baselines**: Classical preconditioners for CG on elliptic PDE benchmarks (exact baseline list & timings: UNVERIFIED from full PDF).
- **Weaknesses**:
  - **[Our analysis]** Evaluated on regular-grid / static-geometry elliptic PDEs; unstructured moving meshes with thin elastic obstacles (sharp pressure jumps across the flag, narrow gaps near channel walls) challenge Fourier-based neural operators (directly motivates our H2 and H3).
  - **[Our analysis]** FCG requires orthogonalization against previous search directions ($m_{\text{trunc}}$) and calls the neural operator at *every* Krylov iteration; if one neural forward pass is expensive compared to a sparse SpMV + AMG V-cycle, wall-clock break-even is hard to reach.

### 2.6 Zhang et al. (*Nature Machine Intelligence* 2024) — *HINTS*
- **Claim**: Alternates a pretrained neural operator (DeepONet), which exploits spectral bias to damp low-frequency errors globally, with classical relaxation (Jacobi, Gauss-Seidel, ILU, or MG), which damps high-frequency errors locally, yielding uniform eigenmode convergence rates and transferability across discretizations and domains; can also precondition Krylov methods.
- **Baselines**: Standalone relaxation (Jacobi, Gauss-Seidel, ILU, multigrid) and standalone DeepONet on 1D/2D Poisson and Helmholtz problems.
- **Weaknesses**:
  - **[Our analysis]** Evaluated on static domains / fixed PDE families. In moving-mesh ALE FSI, the domain geometry $\Omega_f(t)$ deforms significantly (FSI2 tip displacement $\pm 80.6\text{ mm}$ in a $410\text{ mm}$ channel), so the operator must accept changing geometry/matrix $A(t)$ rather than a fixed branch/trunk domain.
  - **[Our analysis]** Wall-clock comparison on modest 2D unstructured meshes against optimized C/C++ AMG (PyAMG / Hypre) must account for all Python/ML overhead.

### 2.7 Li et al. (NeurIPS 2023) — *Geometry-Informed Neural Operator (GINO)*
- **Claim**: Combines a local Graph Neural Operator (GNO) encoder/decoder (radius graph mapping between irregular mesh points and a regular latent grid) with an FNO processor on the latent grid (augmented with signed distance function channels), achieving discretization convergence and large speedups predicting 3D aerodynamic surface pressure.
- **Baselines**: Deep neural networks (GNN/PointNet-style baselines) and GPU CFD solver for steady 3D car aerodynamics.
- **Weaknesses**:
  - **[Our analysis]** Designed as a standalone end-to-end field surrogate for steady aerodynamics, not as a linear-system solver with residual/divergence guarantees inside a time-marching projection loop.
  - **[Our analysis]** Latent regular grid + truncated Fourier modes act as a spatial low-pass filter, losing accuracy on high-frequency modes and thin geometric features like the $h = 0.02\text{ m}$ elastic flag and near-wall boundary layers (directly our H2).

### 2.8 Um, Brand, Fei, Holl, Thuerey (NeurIPS 2020) — *Solver-in-the-Loop (SOL)*
- **Claim**: Demonstrates that models trained strictly offline on unaltered reference trajectories (NON) suffer distribution shift and compounding error when deployed inside iterative PDE time steppers; training *through* a differentiable solver over multiple steps (SOL) lets the network correct solver discretization errors on the states it actually visits.
- **Baselines**: Supervised non-interacting (NON) and pre-computed correction (PRE) baselines on 2D wake flow, Burgers, and smoke/CG tasks.
- **Weaknesses**:
  - **[Our analysis]** Requires a fully differentiable physics solver for end-to-end rollout backpropagation; for strongly coupled partitioned ALE FSI with implicit sub-iterations, differentiating through the whole coupled solver is costly and non-trivial. Even without SOL training, this paper directly warns us that a-priori accuracy does not predict in-loop FSI stability (our H4).

### 2.9 Rahaman et al. (ICML 2019) — *On the Spectral Bias of Neural Networks*
- **Claim**: Shows theoretically and empirically via Fourier analysis that deep ReLU networks exhibit a strong spectral bias, learning low-frequency functions much faster than high-frequency ones.
- **Baselines**: Analytical/synthetic frequency-sweep benchmarks (not a PDE solver paper).
- **Relevance**: Explains why neural operators/GNNs naturally complement local smoothers (H2, H3, HINTS), while also warning that high-frequency pressure gradients near the moving interface may be under-resolved by standalone networks.

---

## 3. Novelty Search: Learned Pressure Solvers in Moving-Mesh ALE FSI

**Queries executed (2026-12-10)**:
1. `learned pressure solver OR neural preconditioner "fluid-structure interaction" OR "ALE" moving mesh Poisson`
2. `"pressure Poisson" "graph neural network" OR "neural operator" "moving mesh" OR "ALE" OR "fluid-structure"`
3. `"Learning algebraic multigrid" Luz ICML 2020 OR "Neural Preconditioning Operator" 2502.01337`

**Closest prior work found**:
1. **Learning Mesh Motion Techniques with Application to Fluid-Structure Interaction** (`arXiv:2206.02217`, 2022/2024): Uses a neural network to accelerate/replace the *ALE mesh-motion extension PDE* inside a monolithic FSI benchmark, not the fluid pressure Poisson solve.
2. **GNN-supported ISPH for wave-structure interaction / free-surface flows** (ISOPE 2024, `openaccess.city.ac.uk/id/eprint/33943/`; ResearchGate May 2024): Uses a GNN to replace the pressure Poisson equation in *meshless* Lagrangian ISPH for wave interaction with *fixed* structures (not boundary-fitted moving-mesh ALE FSI with an elastic structure, and no convergence-guarantee ladder).
3. **AeTHERON** (`arXiv:2604.13369`, Apr 2026): Autoregressive heterogeneous graph neural operator as a *full end-to-end surrogate* for immersed-boundary FSI (flapping fin), not a learned pressure linear solver inside a classical partitioned solver.
4. **Neural inference of FSI from sparse off-body measurements** (`arXiv:2506.23480`, Phys. Rev. 2026): PINN-based *inverse/data-assimilation* reconstruction of FSI fields from particle tracks, not a forward pressure solver.
5. **Recent survey: *An overview of machine learning-enhanced iterative methods for linear systems*** (`arXiv:2610.07211`, Oct 2026) and **Neural Preconditioning Operator** (`arXiv:2502.01337`, Feb 2025): Cover ML-preconditioned Krylov / HINTS / learned AMG on static elliptic/PDE linear systems, without moving-mesh partitioned FSI evaluation.

**Honest novelty verdict**:
- **Gap claim status: Supported (with search caveats).**
- Closest prior work either (a) replaces the pressure solve in *fixed-grid* or *meshless fixed-structure* flows (Tompson 2017; ISPH-GNN 2024), (b) learns *preconditioners/smoothers* on static meshes without coupled fluid-structure feedback (Li 2023; Häusner 2024; Rudikov 2024; Zhang 2024), (c) learns the *mesh-motion PDE* rather than the pressure solve in FSI (`arXiv:2206.02217`), or (d) builds a full end-to-end FSI surrogate (`arXiv:2604.13369`).
- **Caveat**: Our search was limited to public web/arXiv indices on 2026-12-10; closed-access conference/journal papers (e.g., behind IEEE/Elsevier paywalls without arXiv preprints) could exist and should be checked via Scopus/Web of Science before manuscript submission.

---

## 4. Unverified Items to Check Against Publisher Copies
- Full experimental baseline tables and wall-clock numbers of Tompson (2017), Hsieh (2019), Li (2023 PCG), Häusner (2024), Rudikov (2024).
- Exact middle-author list of Zhang et al. (2024, *Nature Machine Intelligence*) from the published PDF.
- Official Springer print copies of Turek & Hron (2006) and Turek et al. (2010), and the live Featflow FSI webpage (`featflow.de` was unreachable from this VM).
