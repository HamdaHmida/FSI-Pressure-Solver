# Dataset Card — Moving-Mesh ALE FSI Pressure Poisson Systems (v1)

## Provenance & Solver Settings
- **Generator**: Partitioned ALE IPCS ($P_2/P_1$) + Total Lagrangian SVK ($P_2$, generalized-$\alpha$ $\rho_\infty = 0.8$) + reference-configuration Jacobian-stiffened elastic ALE ($p=1.25$, $\nu_m=0.38$) + IQN-ILS strong coupling (`rtol=1e-5`, `atol=1e-8`).
- **Ground-truth labels**: PETSc direct LU (`preonly`/`lu`, rel. res. $< 10^{-14}$).
- **Normalization**: Resolution-invariant FEM $L^2$ RHS density norm $s = \sqrt{\sum_i b_i^2 / V_i}$; unnormalized systems stored in HDF5.
- **Split discipline**: Strictly **by simulation, parameter, and mesh resolution** (zero leakage; verified by `verify_simulation_splits`).

## Simulation Splits & Coverage

| Sim ID | Split | Regime | $\bar{U}$ | $\mu_s$ [MPa] | $\rho_s$ | $N_p$ | Diam | Snaps | $\max |u_y|$ [mm] |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `train_nom` | `train` | startup (`0..1.6 s`) | 1.00 | 0.50 | 10000 | 1158 | 50 | 35 | 0.34 |
| `train_periodic` | `train` | periodic (`12.5..13.7 s`) | 1.00 | 0.50 | 10000 | 1158 | 50 | 60 | 83.38 |
| `train_lowU` | `train` | startup (`0..1.6 s`) | 0.70 | 0.50 | 10000 | 1158 | 50 | 35 | 0.30 |
| `train_highU` | `train` | startup (`0..1.6 s`) | 1.25 | 0.65 | 10000 | 1158 | 50 | 35 | 0.40 |
| `train_stiff` | `train` | startup (`0..1.6 s`) | 1.00 | 0.80 | 8000 | 1158 | 50 | 35 | 0.30 |
| `val_mid` | `val` | startup (`0..1.6 s`) | 0.85 | 0.60 | 9000 | 1158 | 50 | 32 | 0.31 |
| `test_param` | `test_param` | startup (`0..1.6 s`) | 1.15 | 0.42 | 12000 | 1158 | 50 | 35 | 0.38 |
| `test_res` | `test_res` | periodic (`12.5..13.5 s`) | 1.00 | 0.50 | 10000 | 1839 | 63 | 40 | 82.83 |
| `test_coarse` | `test_diam_low` | startup (`0..1.2 s`) | 1.00 | 0.50 | 10000 | 602 | 36 | 30 | 0.31 |

**Total snapshots**: 337 across 9 independent moving-mesh simulations.
- **Held-out parameter transfer**: `test_param` ($\bar{U}=1.15$, $\mu_s=0.42$ MPa, $\rho_s=12000$).
- **Held-out finer resolution transfer**: `test_res` (unseen finer mesh, larger graph diameter).
- **Held-out coarser diameter**: `test_coarse` (smaller diameter for H1 sweep).
