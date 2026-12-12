# Theory Note 4: Added-Mass Effect and Partitioned Coupling Stability

## Verified Reference
- **P. Causin, J.-F. Gerbeau, F. Nobile**, *"Added-mass effect in the design of partitioned algorithms for fluid-structure problems"*, *Computer Methods in Applied Mechanics and Engineering* **194**(42–44):4506–4527, 2005 (also INRIA RR-5084, `inria.hal.science/inria-00071499v1/document`).
- **U. Küttler & W. A. Wall**, *"Fixed-point fluid-structure interaction solvers with dynamic relaxation"*, *Computational Mechanics* **43**(1):61–72, 2008.
- **J. Degroote, K.-J. Bathe & J. Vierendeels**, *"Performance of a new partitioned procedure versus a monolithic procedure in fluid-structure interaction"*, *Computers & Structures* **87**(11–12):793–801, 2009.

## Claim
In incompressible fluid–structure interaction, the fluid pressure exerts an instantaneous inertial reaction proportional to the interface acceleration (the **added-mass operator** $\mathcal{M}_A$, governed by the inverse of the pressure Neumann-to-Dirichlet / Steklov–Poincaré operator). In partitioned Dirichlet–Neumann fixed-point iteration, the amplification factor scales with $\rho_f \mu_{\max}(\mathcal{M}_A) / (\rho_s h_s)$, independent of $\Delta t \to 0$ (and worsening for small $\Delta t$ in certain discretizations), making explicit coupling unconditionally unstable when $\rho_s / \rho_f$ is small and making interface pressure accuracy critical to both coupling convergence and physical amplitude/frequency (Hypothesis H4).

## Derivation
Following Causin, Gerbeau & Nobile (2005), consider a linearized inviscid incompressible fluid coupled to a slender elastic structure of density $\rho_s$, thickness $h_s$, and stiffness operator $\mathcal{L}_s$:
1. From momentum balance $\rho_f \partial_t \mathbf{v} + \nabla p = \mathbf{0}$ and $\nabla \cdot \mathbf{v} = 0$, the pressure satisfies:
   $$-\Delta p = 0 \quad \text{in } \Omega_f, \qquad \frac{\partial p}{\partial n_f} = -\rho_f \ddot{\mathbf{u}}_s \cdot \mathbf{n}_f \quad \text{on } \Gamma, \qquad p = 0 \quad \text{on } \Gamma_{\text{out}}.$$
2. Defining the linear Neumann-to-Dirichlet operator $\mathcal{M}_A : g \mapsto p|_{\Gamma}$ solving $-\Delta p = 0$ with $\partial_{n_f} p = g$ on $\Gamma$, the fluid pressure on the interface is $p|_{\Gamma} = -\rho_f \mathcal{M}_A (\ddot{\mathbf{u}}_s \cdot \mathbf{n}_f)$.
3. Substituting into the structure equation $\rho_s h_s \ddot{u}_n + \mathcal{L}_s u_n = p|_{\Gamma}$ yields the exact coupled dynamics:
   $$(\rho_s h_s \mathcal{I} + \rho_f \mathcal{M}_A) \ddot{u}_n + \mathcal{L}_s u_n = 0.$$
4. In a **partitioned Dirichlet–Neumann** iteration at time step $\Delta t$ (approximating $\ddot{u}_n \approx (u_n - 2u_n^k + u_n^{k-1})/\Delta t^2$), the fluid inertia $\rho_f \mathcal{M}_A \ddot{u}_n^{(k)}$ is lagged on the RHS while the solid inertia $\rho_s h_s \ddot{u}_n^{(k+1)}$ sits on the LHS. For an eigenmode $\mu_j$ of $\mathcal{M}_A$ with structural stiffness $\kappa_j$:
   $$\lambda_{\text{FP}, j} = -\frac{\rho_f \mu_j}{\rho_s h_s + \Delta t^2 \kappa_j}.$$
   - As $\Delta t \to 0$, $|\lambda_{\text{FP}, j}| \to \rho_f \mu_j / (\rho_s h_s)$: **reducing $\Delta t$ does NOT stabilize explicit coupling**!
   - When $\rho_f \mu_{\max} / (\rho_s h_s) > 1$ (e.g., FSI3 with $\rho_s/\rho_f = 1$, and even FSI2 with $\rho_s/\rho_f = 10$ for slender $h_s = 0.02\text{ m}$), fixed-point iteration diverges without strong under-relaxation (Aitken) or quasi-Newton Jacobian approximation (IQN-ILS).
   - **Connection to H4**: Because $\mathcal{M}_A$ IS the inverse of the pressure Poisson operator $A^{-1}$ restricted to $\Gamma$, a systematic error $\delta p = \varepsilon \tilde{p}$ in the learned pressure solver perturbs the effective added mass $\tilde{\mathcal{M}}_A$ and damping at the interface, directly shifting the coupled oscillation frequency $\omega = \sqrt{\kappa / (\rho_s h_s + \rho_f \tilde{\mu})}$ and limit-cycle amplitude!

## Linked Experiments
- IQN-ILS strong coupling (`src/fsilp/fsi_solver/coupling.py`, `src/fsilp/fsi_solver/fsi.py`) converges in `3.08` sub-iterations/step on reference FSI2 (`results/inloop_results.json`).
- **Explicit H4 study (`results/inloop_results.json`)**:
  - Smooth low-amplitude perturbations to the incremental pressure $\phi$ (`interface_biased` $\varepsilon \le 2\%$, `antisym_lift_bias` $\varepsilon \le 20\%$) are largely self-corrected by IPCS (`p^{n+1} = p^n + \phi^{n+1}`), keeping 5-period $u_y$ trajectory error at `1.2e-4–3.2e-4`.
  - High-frequency nodal noise (`random_hf`, $\varepsilon = 5\%$) disrupts the IQN-ILS interface Jacobian approximation, surging coupling sub-iterations by **+60%** (`3.08 -> 4.92` subiters/step, wall time `167.6 s -> 271.4 s`).
  - Systematic multiplicative under-prediction ($\phi = (1-\alpha)\phi^*$, perturbing effective added mass) produces monotone drift (`traj = 4.43e-4` at $\alpha=0.20$ $\to$ `1.59e-3` at $\alpha=0.50$).
  - Real neural pressure errors dramatically confirm the coupling sensitivity: all 3 standalone models (`L1`) and `m2_gino_rf L2_ssor3` trigger SVK Newton divergence (`7.3–55.5 s`), while `m0_ff L2_ssor3` inflates fluid kinetic energy by `+3.5%` (`694.0 -> 718.3`), lift amplitude by `+5.0%` (`240.6 -> 252.6`), and tip $u_y$ trajectory error to **`8.84%`** over 5 cycles. Level-3 FCG (`L3_fcg`, `rtol = 1e-6`) restores exact coupling stability (`sub = 3.11–3.14`), energy balance (`keF = 694.00–694.01`), and trajectory fidelity (`traj = 6.15e-5–8.43e-5`).
