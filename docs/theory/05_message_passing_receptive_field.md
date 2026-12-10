# Theory Note 5: Message Passing as Smoothing and the Receptive-Field Limit (H1)

## Claim
An $L$-layer local message-passing GNN operating on the mesh graph $G(A)$ can only aggregate information within the $L$-hop neighborhood $\mathcal{N}_L(i)$ of each node $i$. Because the inverse of the discrete pressure Laplacian $A^{-1}$ is dense (the discrete Green's function decays only logarithmically in 2D and propagates globally to the outflow Dirichlet boundary $\Gamma_{\text{out}}$), any plain GNN with $L < \operatorname{diam}(G)$ is structurally unable to recover global low-frequency modes and degrades as mesh resolution increases (Hypothesis H1).

## Derivation
Let $G = (V, E)$ be the sparsity graph of $A$ with unweighted shortest-path distance $d_G(i, j)$ and diameter $D = \max_{i,j} d_G(i, j) \sim O(L_{\text{chan}} / h)$.
1. **Finite receptive field**: Each message-passing layer updates $h_i^{(\ell+1)} = \Psi_\ell(h_i^{(\ell)}, \{h_j^{(\ell)}, e_{ij}\}_{j \in \mathcal{N}_1(i)})$. By induction, after $L$ layers:
   $$\frac{\partial \hat{\phi}_i}{\partial b_j} = 0 \qquad \text{whenever } d_G(i, j) > L.$$
   In contrast, the exact pressure sensitivity is $\frac{\partial \phi_i}{\partial b_j} = (A^{-1})_{ij} = G_h(x_i, x_j) > 0$ for *every* pair of interior nodes $(i, j)$ (discrete maximum principle / M-matrix positivity!). In particular, in a channel of length $L_{\text{chan}} = 2.5\text{ m}$ pinned only at the outlet $x = 2.5$, a source near the cylinder ($x = 0.2$) must communicate across the entire channel length to satisfy $\phi(2.5, y) = 0$.
2. **Analogy to classical polynomial smoothers**: A linear $L$-layer GNN with matrix-proportional weights computes a matrix polynomial $\hat{\phi} = P_{L-1}(D^{-1}A) D^{-1} b$ of degree $L-1$. For the SPD Laplacian with eigenvalues $\lambda_1 \ll \lambda_N$, the optimal degree-$(L-1)$ Chebyshev polynomial reduces the error in eigenmode $\lambda_k$ by at most $2 \left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^L$. For $\lambda_k \approx \lambda_1 \sim h^2$, $L \ll \sqrt{\kappa} \sim D$ leaves low-frequency modes virtually untouched while efficiently damping high-frequency modes ($\lambda_k \sim \lambda_N$) — identically to Jacobi/Gauss–Seidel smoothing!
3. **Consequence for refinement**: Fixing depth $L$ while refining $h \to h/2$ doubles the graph diameter $D \to 2D$, shrinking the physical receptive field $L h$ by half and causing low-frequency error to grow sharply (tested directly by our depth-vs-diameter sweep and held-out resolution split `test_res`).
4. **Architectural remedies**: Hierarchical coarsening (M1: AMG V-cycle shrinks diameter exponentially by $\sim 2\times$–$3\times$ per level) or global spectral convolution (M2: GINO FNO) overcome the $L$-hop barrier in $O(N)$–$O(N \log N)$ work.

## Linked Experiments
- Clean identical-physics depth-vs-diameter sweep (`reports/phase4_5_6_results.json`, `phase6_h1_depth_vs_diameter`) across 4 meshes ($N_p \in \{285, 602, 1158, 1839\}$, diameters $D \in \{25, 36, 50, 63\}$) confirms **H1** monotonically along every row and column:
  - At $L = 2$: energy error grows `0.9684` ($D=25$) $\to$ `0.9722` ($D=36$) $\to$ `0.9736` ($D=50$) $\to$ `0.9737` ($D=63$).
  - At $L = 12$: energy error improves with depth (`0.9574` at $D=25$) but still degrades monotonically to `0.9630` ($D=36$) $\to$ `0.9677` ($D=50$) $\to$ `0.9692` ($D=63$) because $L/D \le 0.48 < 1$.
- Spectral decomposition on `test_param` (`reports/phase4_5_6_results.json`) shows **`99.90%`** of `m0_ff` error energy resides in the bottom 10% eigenmodes (`low_freq_rel_err = 0.979`), while mid-frequency error drops to `0.287` (`0.059` after 3 SSOR sweeps), directly confirming message passing acts as a local smoother.
- Architectural contrast: global latent FNO (`m2_gino_rf`) cuts `test_param` energy error 4.3× (`0.917 -> 0.213`) and low-frequency error 4.5× (`0.979 -> 0.219`).
