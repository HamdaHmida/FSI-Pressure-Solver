# Theory Note 2: Pressure Boundary Condition on a Moving Wall and What Enters the RHS

## Claim
On the moving fluid–structure interface $\Gamma(t)$ with prescribed structure velocity $\mathbf{v}|_{\Gamma} = \dot{\mathbf{u}}_s$, the physical normal pressure gradient balances normal wall acceleration $\rho_f \ddot{\mathbf{u}}_s \cdot \mathbf{n}$ plus viscous terms, while in the discrete IPCS weak form $\int_{\Omega_f} \nabla \phi \cdot \nabla q \, dx = -\frac{\alpha_0 \rho_f}{\Delta t} \int_{\Omega_f} (\nabla \cdot \tilde{\mathbf{v}}) q \, dx$, **the moving-wall velocity and acceleration enter the pressure RHS through the Dirichlet constraint $\tilde{\mathbf{v}}|_{\Gamma} = \dot{\mathbf{u}}_s^{n+1}$** (via integration by parts).

## Derivation
Projecting the momentum equation onto the outward unit normal $\mathbf{n}_f$ on the moving no-slip interface $\Gamma(t)$ where $\mathbf{v} = \mathbf{w} = \dot{\mathbf{u}}_s$:
$$\rho_f \left(\left.\frac{\partial \mathbf{v}}{\partial t}\right|_{\hat{\mathbf{x}}} + (\mathbf{v} - \mathbf{w}) \cdot \nabla \mathbf{v}\right) \cdot \mathbf{n}_f = -\frac{\partial p}{\partial n_f} + \mu_f (\Delta \mathbf{v}) \cdot \mathbf{n}_f.$$
Since $\mathbf{v} - \mathbf{w} = \mathbf{0}$ on $\Gamma(t)$, the convective term vanishes identically on the interface and the exact physical Neumann condition for pressure is:
$$\frac{\partial p}{\partial n_f} = -\rho_f \ddot{\mathbf{u}}_s \cdot \mathbf{n}_f + \mu_f (\Delta \mathbf{v}) \cdot \mathbf{n}_f \qquad \text{on } \Gamma(t).$$

Now examine how IPCS discretizes this without explicitly assembling $\ddot{\mathbf{u}}_s \cdot \mathbf{n}_f$ on $\Gamma$:
1. In Step 1, $\tilde{\mathbf{v}}$ is strongly constrained to $\tilde{\mathbf{v}}|_{\Gamma} = \dot{\mathbf{u}}_s^{n+1}$.
2. In Step 2, integrating the RHS by parts on $\Omega_f^{n+1}$:
   $$b_i = -\frac{\alpha_0 \rho_f}{\Delta t} \int_{\Omega_f^{n+1}} (\nabla \cdot \tilde{\mathbf{v}}) \varphi_i \, dx = \frac{\alpha_0 \rho_f}{\Delta t} \int_{\Omega_f^{n+1}} \tilde{\mathbf{v}} \cdot \nabla \varphi_i \, dx - \frac{\alpha_0 \rho_f}{\Delta t} \int_{\Gamma(t)} (\dot{\mathbf{u}}_s^{n+1} \cdot \mathbf{n}_f) \varphi_i \, ds - \frac{\alpha_0 \rho_f}{\Delta t} \int_{\Gamma_{\text{in}}} (\mathbf{v}_{\text{in}} \cdot \mathbf{n}_f) \varphi_i \, ds.$$
3. Meanwhile, Step 1 already contains $\frac{\alpha_0 \rho_f}{\Delta t}(\tilde{\mathbf{v}} - \mathbf{v}^n) \approx \rho_f \ddot{\mathbf{u}}_s$ in the boundary layer adjacent to $\Gamma(t)$, and subtracting the Step 3 projection $\mathbf{v}^{n+1} = \tilde{\mathbf{v}} - \frac{\Delta t}{\alpha_0 \rho_f}\nabla \phi$ sets $\partial_{n_f} \phi = 0$ weakly, meaning $p^{n+1} = p^n + \phi$ updates the interior pressure so the interface pressure jump scales like $\Delta p \propto \rho_f L_{\text{eff}} (\ddot{\mathbf{u}}_s \cdot \mathbf{n}_f)$ — the physical origin of the **incompressible added-mass pressure load** (Note 4).

**Implication for learning**: Even though $A$ is a pure discrete Laplacian with natural homogeneous Neumann BC on $\Gamma$, the right-hand side $b$ concentrates sharp signed dipole sources along the upper and lower faces of the oscillating beam whenever $\ddot{\mathbf{u}}_s \cdot \mathbf{n}_f \ne 0$. Any learned model that smooths out the near-interface pressure jump across the $h = 0.02\text{ m}$ flag directly biases the integrated lift force $\int_{\Gamma} p \mathbf{n}_f \, ds$ (Hypothesis H2 & H4).

## Linked Experiments
- Extracted dataset (`Report/dataset_card.md`) records `iface_vel`, `iface_acc`, `bc_tags`, and `b` across 337 snapshots from 9 independent moving-mesh simulations spanning startup (`max|uy| = 0.3–0.4 mm`, RHS scale `s ≈ 3.1–4.6×10^2`) and full FSI2 periodic flapping (`max|uy| = 83.4 mm`, RHS scale `s ≈ 9.7×10^4` — a >200× jump driven by moving-wall acceleration).
- Near-wall vs. bulk $L^2$ error ratios (`0.96–1.01`) and high-frequency aliasing residuals (`0.997` for `m2_gino_rf` L1 vs. `0.384` for `m0_ff` L1) evaluated in `src/fsilp/eval/apriori.py` (`results/apriori_results.json`), explaining why near-interface high-frequency errors trigger SVK Newton divergence in-loop (`results/inloop_results.json`).
