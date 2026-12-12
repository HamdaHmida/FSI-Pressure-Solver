# Theory Note 6: Low-Pass Behaviour of a Truncated Latent Fourier Grid (GINO, H2)

## Claim
A GINO-style architecture (local radius-graph encoder $\to$ 2D FNO with truncated Fourier modes $(K_x, K_y)$ on a regular latent grid $(N_x, N_y)$ $\to$ local decoder) captures global low-frequency Green's function modes across the full channel regardless of mesh diameter, but acts as a spatial low-pass filter that under-resolves high-frequency modes and sharp pressure discontinuities across the thin ($h = 0.02\text{ m}$) elastic flag and near walls (Hypothesis H2).

## Derivation
Consider the three stages of M2 (`src/fsilp/models/gino.py`):
1. **Latent grid sampling (aliasing & Nyquist limit)**: The regular latent grid over $[0, L] \times [0, H]$ has spacing $\Delta X = L / (N_x - 1)$ and $\Delta Y = H / (N_y - 1)$. Any pressure variation on the unstructured mesh with wavelength smaller than $2 \Delta Y$ — notably the pressure jump across the elastic beam of thickness $h_{\text{flag}} = 0.02\text{ m}$ when $\Delta Y \approx 0.03\text{ m}$ — falls above the latent grid's Nyquist frequency and is smeared by the radius-graph averaging kernel.
2. **Fourier mode truncation**: Each 2D FNO spectral layer applies a learnable linear multiplier only to Fourier wavenumbers $|k_x| < K_x$ and $|k_y| < K_y$, zeroing all higher spatial frequencies in the spectral branch:
   $$(\mathcal{K} v)(x) = \mathcal{F}^{-1}\!\left( R_k \cdot (\mathcal{F} v)_k \, \mathbf{1}_{|k_x|<K_x,\, |k_y|<K_y} \right)(x).$$
   Although the residual $1\times 1$ pointwise branch preserves local grid features, global propagation across the domain occurs *exclusively* through modes $|k_x| < K_x, |k_y| < K_y$.
3. **Near-wall & non-periodic boundary artifacts**: Discrete 2D FFT assumes periodicity on $[0, L] \times [0, H]$, whereas the physical pressure satisfies $\phi = 0$ at $x = L$, $\partial_n \phi = 0$ at $x = 0, y \in \{0, H\}$, and a moving-wall dipole jump across the curved interior obstacle $\Gamma(t)$ (encoded only approximately via the SDF channel). Truncated Fourier series exhibit Gibbs oscillations near non-periodic jumps and sharp corners (the flag trailing edge at $A(t)$).
4. **Why hybridizing with local mesh layers / smoothers works (H2 & H3)**: Because high-frequency and near-wall errors lie in the upper spectrum of $A$ ($\lambda_k \sim \lambda_{\max}$), either adding local mesh-edge GNN refinement layers (`m2_gino_rf`) or applying $k$ classical SSOR/Jacobi post-smoothing sweeps (Level 2) / FCG preconditioning (Level 3, HINTS principle) cleanly eliminates the high-frequency error left behind by the latent FNO!

## Linked Experiments
- Direct spectral comparison on held-out `test_param` (`results/apriori_results.json`) confirms **H2's spectral tradeoff**:
  - `m2_gino` (no mesh refinement) cuts low-frequency error **2.3×** vs. `m0_ff` (`0.419` vs. `0.979`), reducing $L^2$ error from `0.969` to `0.429`, but incurs **4.2× worse high-frequency error** (`2.652` vs. `0.635`) and worse residual (`0.999` vs. `0.384`).
  - Adding 2 mesh-edge refinement layers (`m2_gino_rf`) cuts low-frequency error further to `0.219`, $L^2$ error to `0.133`, and energy error from `0.460` to `0.213`, yet retains elevated standalone high-frequency error (`2.491`, residual `0.997`).
  - Adding 3 SSOR post-smoothing sweeps (`L2_ssor3`) slashes `m2_gino_rf` high-frequency error **16.6×** (`2.491 -> 0.150`), mid-frequency error **12.7×** (`1.127 -> 0.089`), and residual **8.4×** (`0.997 -> 0.119`), reaching `en = 0.144` while preserving `low_freq = 0.219`.
- **Nuance on near-wall $L^2$ error**: Relative near-wall-to-bulk $L^2$ error ratio stays near unity (`0.958` for `m2_gino`, `0.994` for `m2_gino_rf`) because the SDF channel captures wall geometry cleanly in $L^2$; the near-interface aliasing damage appears primarily in high-frequency residual/gradient errors, which still destabilize `m2_gino_rf L2_ssor3` in-loop (`results/inloop_results.json`) until wrapped in L3 FCG.
