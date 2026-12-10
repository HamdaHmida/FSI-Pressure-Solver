# Theory Note 7: Algebraic Pressure Residual Equals Post-Correction Divergence

## Claim
In the projection step, the algebraic residual $r = b - A \hat{\phi}$ of an approximate pressure solve $\hat{\phi}$ directly controls the post-correction discrete divergence of $\mathbf{v}^{n+1}$: specifically, in the weak (dual $Q_h'$) norm, the discrete divergence after velocity projection is **exactly proportional** to the algebraic pressure residual $r$, with scaling factor $\frac{\Delta t}{\alpha_0 \rho_f}$. Consequently, achieving strict divergence control requires driving $\|r\|$ to the solver's target tolerance (Guarantee Level 3 / FCG).

## Derivation
Recall IPCS Step 2 and Step 3 on $\Omega_f^{n+1}$:
- **Step 2 (exact weak form)**:
  $$a(\phi, q) := \int_{\Omega_f} \nabla \phi \cdot \nabla q \, dx = -\frac{\alpha_0 \rho_f}{\Delta t} \int_{\Omega_f} (\nabla \cdot \tilde{\mathbf{v}}) \, q \, dx =: \langle b, q \rangle \qquad \forall q \in Q_{h,0}.$$
- **Step 3 (strong/continuous projection)**:
  $$\mathbf{v}^{n+1}(\hat{\phi}) = \tilde{\mathbf{v}} - \frac{\Delta t}{\alpha_0 \rho_f} \nabla \hat{\phi}.$$

Now take the weak divergence of the projected velocity $\mathbf{v}^{n+1}(\hat{\phi})$ tested against any pressure test function $q \in Q_{h,0}$ (with $q|_{\Gamma_{\text{out}}} = 0$) and integrate the $\nabla \hat{\phi}$ term by parts:
$$\int_{\Omega_f} \left(\nabla \cdot \mathbf{v}^{n+1}(\hat{\phi})\right) q \, dx = \int_{\Omega_f} (\nabla \cdot \tilde{\mathbf{v}}) \, q \, dx - \frac{\Delta t}{\alpha_0 \rho_f} \int_{\Omega_f} \nabla \cdot (\nabla \hat{\phi}) \, q \, dx.$$
Wait — using the distributional identity (equivalently integrating $\int \mathbf{v}^{n+1} \cdot \nabla q \, dx$ by parts with $(\mathbf{v}^{n+1} - \tilde{\mathbf{v}}) \cdot \mathbf{n}|_{\Gamma_D} = 0$ and $q|_{\Gamma_{\text{out}}} = 0$):
$$\int_{\Omega_f} \left(\nabla \cdot \mathbf{v}^{n+1}(\hat{\phi})\right) q \, dx = \int_{\Omega_f} (\nabla \cdot \tilde{\mathbf{v}}) \, q \, dx + \frac{\Delta t}{\alpha_0 \rho_f} \int_{\Omega_f} \nabla \hat{\phi} \cdot \nabla q \, dx.$$
Substituting $-\frac{\Delta t}{\alpha_0 \rho_f} \langle b, q \rangle = \int_{\Omega_f} (\nabla \cdot \tilde{\mathbf{v}}) q \, dx$ yields the exact identity for every active basis function $q = \varphi_i$:
$$\boxed{\int_{\Omega_f} \left(\nabla \cdot \mathbf{v}^{n+1}(\hat{\phi})\right) \varphi_i \, dx = \frac{\Delta t}{\alpha_0 \rho_f} \left( (A \hat{\phi})_i - b_i \right) = -\frac{\Delta t}{\alpha_0 \rho_f} \, r_i.}$$

Moreover, for the FEM $P_2/P_1$ Step 3 where $\mathbf{v}^{n+1} \in V_h$ is the $L^2$-projection of $\tilde{\mathbf{v}} - \frac{\Delta t}{\alpha_0 \rho_f} \nabla \hat{\phi}$ onto $V_h$, let $\mathbf{e}_v = \mathbf{v}^{n+1}(\hat{\phi}) - \mathbf{v}^{n+1}(\phi^*)$ be the velocity error caused by the pressure error $e_\phi = \hat{\phi} - \phi^* = A^{-1} r$. By stability of the $L^2$-projection:
$$\|\mathbf{e}_v\|_{L^2(\Omega_f)} \le \frac{\Delta t}{\alpha_0 \rho_f} \|\nabla e_\phi\|_{L^2(\Omega_f)} = \frac{\Delta t}{\alpha_0 \rho_f} \|e_\phi\|_A = \frac{\Delta t}{\alpha_0 \rho_f} \sqrt{r^T A^{-1} r}.$$

**Two crucial consequences**:
1. **Why the energy norm $\|e_\phi\|_A$ matters physically**: The kinetic-energy / $L^2$ velocity error per step is bounded directly by the $A$-energy error $\|e_\phi\|_A$, NOT the unweighted Euclidean pressure error $\|\hat{\phi} - \phi^*\|_2$. This justifies using the variational **energy loss** (`models/losses.py`)!
2. **Why Level 3 (FCG) guarantees incompressibility**: A standalone network (Level 1) with relative residual $O(10^{-1})$ leaves an $O(10^{-1})$ violation of mass conservation at every step, accumulating in-loop drift. Wrapping the network inside FCG (Level 3) drives $\|r\|_2 / \|b\|_2 \le \text{rtol}$ (e.g., $10^{-7}$), restoring the exact baseline divergence norm!

## Linked Experiments
- **Phase 5a loss ablation (`reports/phase4_5_6_results.json`)**: Variational `energy` loss (minimizing $\|e_\phi\|_A^2$, which bounds velocity projection error $\|\mathbf{e}_v\|_{L^2}$) achieved the best validation energy error (`0.4174` vs. `0.8381` for pure $L^2$ `supervised`), while `residual` loss minimized algebraic residual (`0.0830`) at higher $L^2$ error (`0.9990`).
- **Phase 7 in-loop Guarantee Ladder (`reports/phase7_inloop.json`)**:
  - Level 1 (`standalone`, `rel_res ≈ 0.38–1.00`): 3/3 models (`m0_ff`, `m1_hier`, `m2_gino_rf`) crash in-loop (`7.3–55.5 s`).
  - Level 2 (`+3 SSOR`, `rel_res ≈ 0.12–0.20`): `m2_gino_rf` still crashes (`38.1 s`); `m0_ff` exhibits elevated mean divergence (`1.624` vs. `1.612`) and `8.84%` trajectory drift; `m1_hier` survives at `1.02%` trajectory drift.
  - Level 3 (`FCG`, `max_p_res ≤ 1.0e-6`): restores exact reference divergence (`1.611`), kinetic energy (`694.00–694.01`), and coupled trajectory fidelity (`6.15e-5` for `m1_hier`, `8.43e-5` for `m2_gino_rf`), matching warm-started PyAMG-CG (`9.85e-5`).
