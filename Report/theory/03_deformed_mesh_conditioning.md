# Theory Note 3: Spectrum and Conditioning of the Discrete Laplacian on Deformed Meshes

## Claim
On a deformed ALE triangle $K = \Phi(\hat{K})$ with affine Jacobian $F_K = \nabla_{\hat{\mathbf{x}}} \Phi$, the local P1 stiffness matrix transforms via the metric tensor $G_K = F_K^{-1} F_K^{-T}$, so the global condition number $\kappa(A(t))$ scales with both the inverse mesh spacing squared $O(h_{\min}^{-2})$ and the maximum element aspect ratio / singular-value distortion $\sigma_{\max}(F_K)/\sigma_{\min}(F_K)$ induced by large beam deflections.

## Derivation
Let $\hat{K}$ be the reference triangle and $K(t)$ be the deformed physical triangle at time $t$ with area $|K| = |\det F_K| |\hat{K}| > 0$. By the chain rule, $\nabla_x \varphi_i = F_K^{-T} \nabla_{\hat{x}} \hat{\varphi}_i$. Therefore the local pressure Laplacian stiffness entry is:
$$A_{ij}^{(K)}(t) = \int_{K(t)} \nabla_x \varphi_j \cdot \nabla_x \varphi_i \, dx = \int_{\hat{K}} \left(F_K^{-T} \nabla_{\hat{x}} \hat{\varphi}_j\right) \cdot \left(F_K^{-T} \nabla_{\hat{x}} \hat{\varphi}_i\right) |\det F_K| \, d\hat{x} = |\det F_K| \int_{\hat{K}} (\nabla_{\hat{x}} \hat{\varphi}_i)^T G_K (\nabla_{\hat{x}} \hat{\varphi}_j) \, d\hat{x}.$$

Let $\sigma_1 \ge \sigma_2 > 0$ be the singular values of $F_K$ (so $|\det F_K| = \sigma_1 \sigma_2$ and aspect-ratio distortion is $\gamma_K = \sigma_1 / \sigma_2 \ge 1$). Then the eigenvalues of $|\det F_K| G_K$ are $\gamma_K$ and $\gamma_K^{-1}$. By the Rayleigh quotient on $H^1_{\Gamma_{\text{out}}}(\Omega_f)$:
- The smallest eigenvalue $\lambda_{\min}(A)$ is governed by the global channel geometry (Poincaré constant $\sim \pi^2 / (4 L^2)$ weighted by $h^2$): $\lambda_{\min}(A) \sim c_1 h_{\text{avg}}^2 / L^2$.
- The largest eigenvalue $\lambda_{\max}(A)$ is bounded above by the worst-distorted element: $\lambda_{\max}(A) \sim c_2 \max_K \gamma_K$.
- Hence the spectral condition number scales as:
  $$\kappa(A(t)) = \frac{\lambda_{\max}(A(t))}{\lambda_{\min}(A(t))} \lesssim C \, \frac{L^2}{h_{\min}^2} \max_{K \in \mathcal{T}_h} \gamma_K(t).$$

Two direct consequences for our FSI study:
1. **Why Jacobian-stiffened ALE mesh motion matters**: Standard harmonic extension distorts small boundary-layer triangles near the beam tip ($\gamma_K \gg 1$), spiking $\kappa(A)$ and eventually inverting elements ($\det F_K \le 0$). Setting $k(\hat{x}) \propto |K_0|^{-1}$ shifts deformation to coarser outer cells, bounding $\max_K \gamma_K(t)$ across the $\pm 80.6\text{ mm}$ FSI2 oscillation.
2. **Why matrix entries change every sub-iteration**: Because $G_K(t)$ depends nonlinearly on the mesh displacement $\mathbf{d}_f^{(k)}$, $A(t)$ changes every FSI coupling sub-iteration, preventing amortization of classical LU/IC/AMG setup costs across time steps.

## Linked Experiments
- Dense spectral analysis (`results/apriori_results.json`) measures $\kappa(A) = 3.01 \times 10^4$ on the coarse FSI mesh ($N_p = 1{,}158$, `test_param`). On the unseen finer periodic mesh (`test_res`, $N_p = 1{,}839$, `max|uy| = 82.8 mm`), incomplete Cholesky (`ic_cg`) degrades sharply from `34` iterations (`14.7 ms`) to `104` iterations (`49.9 ms`), whereas PyAMG-CG stays mesh-robust (`9 -> 11` iters).
- Moving-mesh profiling (`Report/profiling_report.md`) confirms that non-amortized setup consumes `89%–93%` of `petsc_lu` time and `50%–52%` of Hypre BoomerAMG time on the moving mesh.
- Jacobian-stiffened reference-configuration elastic ALE (`p = 1.25`, `nu_m = 0.38`, `src/fsilp/fsi_solver/mesh_motion.py`) maintains strictly positive triangle areas (`min_cell_area > 0`) across `±83.5 mm` FSI2 flapping; exact reference lifting (`-A_raw @ d_bc`) was essential to prevent deformed-mesh feedback inversion.
