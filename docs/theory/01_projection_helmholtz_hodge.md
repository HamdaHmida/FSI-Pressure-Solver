# Theory Note 1: Projection Method and Helmholtz–Hodge Decomposition

## Claim
In an incremental pressure-correction (IPCS) projection scheme on $\Omega_f(t)$, the pressure correction $\phi = p^{n+1} - p^n$ is the exact $L^2(\Omega_f)$-orthogonal Helmholtz–Hodge projection of the tentative velocity $\tilde{\mathbf{v}}$ onto the solenoidal subspace, with splitting error $O(\Delta t^2)$ in velocity and $O(\Delta t)$ (or $O(\Delta t^{3/2})$ in rotational form) in pressure.

## Derivation
Let $\mathbf{v} \in [L^2(\Omega_f)]^2$ be a vector field on a Lipschitz domain $\Omega_f$ with boundary partitioned into Dirichlet-velocity part $\Gamma_D = \Gamma_{\text{in}} \cup \Gamma_{\text{walls}} \cup \Gamma_{\text{cyl}} \cup \Gamma_{\text{fsi}}$ and stress-free outflow $\Gamma_{\text{out}}$. Define:
$$H(\operatorname{div}; \Omega_f) \supset \mathcal{H}_{\text{div},0} = \left\{ \mathbf{u} \in [L^2(\Omega_f)]^2 : \nabla \cdot \mathbf{u} = 0, \; \mathbf{u} \cdot \mathbf{n}|_{\Gamma_D} = 0 \right\}, \qquad \mathcal{G} = \left\{ \nabla \psi : \psi \in H^1_{\Gamma_{\text{out}}}(\Omega_f) \right\},$$
where $H^1_{\Gamma_{\text{out}}}(\Omega_f) = \{ q \in H^1(\Omega_f) : q|_{\Gamma_{\text{out}}} = 0 \}$.

By Green's identity, for any $\mathbf{u} \in \mathcal{H}_{\text{div},0}$ and $\psi \in H^1_{\Gamma_{\text{out}}}(\Omega_f)$:
$$\int_{\Omega_f} \mathbf{u} \cdot \nabla \psi \, dx = -\int_{\Omega_f} (\nabla \cdot \mathbf{u}) \psi \, dx + \int_{\partial \Omega_f} (\mathbf{u} \cdot \mathbf{n}) \psi \, ds = 0,$$
because $\mathbf{u} \cdot \mathbf{n} = 0$ on $\Gamma_D$ and $\psi = 0$ on $\Gamma_{\text{out}}$. Thus $[L^2(\Omega_f)]^2 = \mathcal{H}_{\text{div},0} \oplus_{\perp} \mathcal{G}$.

Applying this decomposition to the tentative velocity $\tilde{\mathbf{v}}$ from IPCS Step 1 (which satisfies $\tilde{\mathbf{v}}|_{\Gamma_D} = \mathbf{g}_D^{n+1}$):
$$\mathbf{v}^{n+1} = \tilde{\mathbf{v}} - \frac{\Delta t}{\alpha_0 \rho_f} \nabla \phi, \qquad \nabla \cdot \mathbf{v}^{n+1} = 0, \qquad (\mathbf{v}^{n+1} - \tilde{\mathbf{v}}) \cdot \mathbf{n}|_{\Gamma_D} = 0.$$
Testing the projection equation against $\nabla q$ for all $q \in H^1_{\Gamma_{\text{out}}}(\Omega_f)$ and integrating by parts yields the weak pressure Poisson equation (IPCS Step 2):
$$\int_{\Omega_f} \nabla \phi \cdot \nabla q \, dx = -\frac{\alpha_0 \rho_f}{\Delta t} \int_{\Omega_f} (\nabla \cdot \tilde{\mathbf{v}}) \, q \, dx \qquad \forall q \in H^1_{\Gamma_{\text{out}}}(\Omega_f),$$
whose bilinear form $a(\phi, q) = \int_{\Omega_f} \nabla \phi \cdot \nabla q \, dx$ is coercive on $H^1_{\Gamma_{\text{out}}}(\Omega_f)$ by Poincaré's inequality (since $|\Gamma_{\text{out}}| > 0$), making the discrete FEM stiffness matrix $A$ strictly symmetric positive definite (SPD).

For the discrete Taylor–Hood $P_2/P_1$ pair, the continuous splitting introduces an artificial homogeneous Neumann boundary condition $\partial_n \phi|_{\Gamma_D} = 0$ (implied naturally in the weak form), which limits standard incremental pressure accuracy near $\Gamma_D$ unless $\Delta t$ is small or rotational correction is used (Guermond, Minev & Shen, *CMAME* 2006).

## Linked Experiments
- SPD symmetry ($\|A - A^T\|/\|A\| < 10^{-14}$) and strict positive definiteness ($\lambda_{\min}(A) > 0$) verified on both undeformed and $60\text{ mm}$ deformed ALE meshes in [`test_pressure_matrix_spd_undeformed_and_deformed`](../../tests/test_phase1_verification.py).
- Spatial convergence order of IPCS $P_2/P_1$ on the exact 2D Taylor–Green vortex ($P_1$ pressure order `1.96, 1.93`; $P_2$ velocity order `> 2.5`) verified in [`run_taylor_green_convergence`](../../fsi_solver/verify.py) ([`reports/phase1_ladder.json`](../../reports/phase1_ladder.json)).
- Full FSI1 (`0.05%–0.91%` vs. TH06 ref, 4/4 in Turek et al. 2010 Table 2 spread) and FSI2 (`0.19%–2.09%` vs. TH06 L4 on medium mesh) documented in [`reports/phase1_verification_report.md`](../../reports/phase1_verification_report.md).
