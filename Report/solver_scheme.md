# Reference Partitioned ALE FSI Solver Scheme

## 1. Framework Choice & Justification
We implement a thin partitioned ALE FSI solver directly on top of **FEniCSx (`dolfinx 0.11.0`) + PETSc (real `float64`) + Gmsh**:
- **Why not a black-box FSI framework (e.g. OpenFOAM + preCICE)?**
  1. Our core scientific goal requires intercepting the exact discrete pressure Poisson matrix $A(t) \in \mathbb{R}^{N_p \times N_p}$ and right-hand side $b(t)$ at every time step and every coupling sub-iteration, replacing ONLY the pressure solve with baselines or ML models across a convergence-guarantee ladder, and auditing exact residuals and wall-clock costs.
  2. Finite-element P2/P1 Taylor-Hood gives a strictly symmetric positive definite (SPD) pressure Laplacian $A$, exact variational force conservation across the conforming fluid–solid interface, and superconvergent drag/lift evaluation.
- **Why not pure NumPy/SciPy from scratch?**
  DOLFINx provides verified C++/FFCx finite-element assembly, Gmsh I/O, PETSc LU/AMG baselines, and exact automatic UFL Jacobians for large-deformation St. Venant–Kirchhoff elasticity.

## 2. Geometry & Conforming Interface Mesh (`src/fsilp/fsi_solver/meshes.py`)
- Dimensions follow Turek & Hron (2006) Sec. 2.4 (`configs/benchmark/turek_hron.yaml`): channel $[0, 2.5] \times [0, 0.41]$, rigid cylinder centered at $(0.2, 0.2)$ with $r = 0.05$, elastic flag attached to the cylinder arc with right-bottom corner $(0.6, 0.19)$ and height $h = 0.02$.
- Fluid $\Omega_f^0$ and solid $\Omega_s^0$ are Boolean-fragmented in Gmsh OpenCASCADE and split via `dolfinx.mesh.create_submesh`, guaranteeing 1-to-1 conforming P2 nodes and facets along $\Gamma^0$.

## 3. Fluid Solver: ALE IPCS P2/P1 (`src/fsilp/fsi_solver/fluid.py`)
On the deformed fluid mesh $\Omega_f^{n+1} = \Omega_f^0 + \mathbf{d}_f^{n+1}$ with mesh velocity $\mathbf{w}^{n+1} = (\alpha_0 \mathbf{d}_f^{n+1} + \alpha_1 \mathbf{d}_f^n + \alpha_2 \mathbf{d}_f^{n-1})/\Delta t$ (BDF1 on step 1, BDF2 thereafter):
1. **Tentative velocity $\tilde{\mathbf{v}} \in V_h$ (P2)**:
   $$\int_{\Omega_f^{n+1}} \rho_f \frac{\alpha_0 \tilde{\mathbf{v}} + \alpha_1 \mathbf{v}^n + \alpha_2 \mathbf{v}^{n-1}}{\Delta t} \cdot \boldsymbol{\psi} \, dx + \int_{\Omega_f^{n+1}} \rho_f ((\mathbf{v}_{\text{adv}} \cdot \nabla) \tilde{\mathbf{v}}) \cdot \boldsymbol{\psi} \, dx + \int_{\Omega_f^{n+1}} 2\mu_f \boldsymbol{\varepsilon}(\tilde{\mathbf{v}}) : \boldsymbol{\varepsilon}(\boldsymbol{\psi}) \, dx - \int_{\Omega_f^{n+1}} p^n \nabla \cdot \boldsymbol{\psi} \, dx = 0,$$
   with semi-implicit convecting velocity $\mathbf{v}_{\text{adv}} = 2\mathbf{v}^n - \mathbf{v}^{n-1} - \mathbf{w}^{n+1}$ (BDF2), no-slip on walls/cylinder, $\tilde{\mathbf{v}} = \mathbf{v}_{\text{in}}(t^{n+1})$ on inlet, and $\tilde{\mathbf{v}} = \dot{\mathbf{u}}_s^{n+1}$ on $\Gamma$.
2. **Pressure correction $\phi = p^{n+1} - p^n \in Q_h$ (P1)**:
   $$\int_{\Omega_f^{n+1}} \nabla \phi \cdot \nabla q \, dx = -\frac{\alpha_0 \rho_f}{\Delta t} \int_{\Omega_f^{n+1}} (\nabla \cdot \tilde{\mathbf{v}}) \, q \, dx, \qquad \phi|_{\Gamma_{\text{out}}} = 0.$$
   Symmetric elimination of Dirichlet DOFs produces a strictly SPD matrix $A(t^{n+1}, k)$ that changes at every step and coupling sub-iteration.
3. **Velocity projection $\mathbf{v}^{n+1} \in V_h$ (P2)**:
   $$\int_{\Omega_f^{n+1}} \mathbf{v}^{n+1} \cdot \boldsymbol{\psi} \, dx = \int_{\Omega_f^{n+1}} \tilde{\mathbf{v}} \cdot \boldsymbol{\psi} \, dx - \frac{\Delta t}{\alpha_0 \rho_f} \int_{\Omega_f^{n+1}} \nabla \phi \cdot \boldsymbol{\psi} \, dx,$$
   with Dirichlet velocity BCs enforced.
4. **Consistent forces & interface loads**: Evaluated via the negative discrete momentum residual $-R_f(\boldsymbol{\psi})$ on cylinder + interface P2 DOFs (exact virtual-work duality with the conforming solid).

## 4. Structure Solver: Total Lagrangian SVK P2 (`src/fsilp/fsi_solver/structure.py`)
- St. Venant–Kirchhoff law $\mathbf{S} = \lambda_s \operatorname{tr}(\mathbf{E})\mathbf{I} + 2\mu_s \mathbf{E}$, $\mathbf{P} = \mathbf{F}\mathbf{S}$ on $\Omega_s^0$.
- Generalized-$\alpha$ time integration ($\rho_\infty = 0.8$ default) solved by exact UFL Newton–Raphson to relative tolerance $10^{-10}$.

## 5. ALE Mesh Motion (`src/fsilp/fsi_solver/mesh_motion.py`)
- Reference-configuration Jacobian-stiffened harmonic extension $-\nabla \cdot (k(\hat{\mathbf{x}})\nabla \mathbf{d}_f) = \mathbf{0}$ with $k(\hat{\mathbf{x}}) = (|K|/\overline{|K|})^{-1}$ (Shamanskiy & Simeon 2021). Factorized once at $t=0$, zero accumulated distortion, bijectivity verified via $\min_K \operatorname{area}(K) > 0$.

## 6. Strong Partitioned Coupling (`src/fsilp/fsi_solver/coupling.py`, `src/fsilp/fsi_solver/fsi.py`)
- Dirichlet–Neumann fixed-point iteration per time step with 2nd-order displacement extrapolation, accelerated by **IQN-ILS** (Degroote et al. 2009, QR1 filtering, $q=4$ past-step reuse) or **Aitken** dynamic relaxation until $\|\mathbf{d}_{\tilde{s}} - \mathbf{d}\| \le \epsilon_{\text{abs}} + \epsilon_{\text{rel}}\|\mathbf{d}_{\tilde{s}}\|$.
