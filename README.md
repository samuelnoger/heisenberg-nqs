# 2D $J_1\text{--}J_2$ Heisenberg Neural Quantum States (NQS)

A PyTorch and SciPy implementation of **Neural Quantum States** and **Variational Monte Carlo (VMC)** for finding the ground state of the frustrated 2D spin-$1/2$ $J_1\text{--}J_2$ Heisenberg model on a periodic square lattice. The project follows a three-stage validation ladder—from Exact Diagonalization, to exact-sum neural training, to matrix-free MCMC sampling—scaling from $4 \times 4$ ($12{,}870$ basis states) to $6 \times 6$ ($\approx 9.08 \times 10^{9}$ basis states in the $M_z = 0$ sector).

## Physics Model

We study the 2D $J_1\text{--}J_2$ Heisenberg model on an $L_x \times L_y$ periodic square lattice (flat torus) in Pauli units:

$$H = J_1 \sum_{\langle i, j \rangle} \left( X_i X_j + Y_i Y_j + \Delta Z_i Z_j \right) + J_2 \sum_{\langle\langle i, j \rangle\rangle} \left( X_i X_j + Y_i Y_j + \Delta Z_i Z_j \right)$$

*(Note: Energies in Pauli units differ from the standard $\mathbf{S}_i \cdot \mathbf{S}_j$ convention with $\mathbf{S} = \frac{1}{2}\boldsymbol{\sigma}$ by a factor of $4$: $E_{\text{Pauli}} = 4\,E_{\mathbf{S}\cdot\mathbf{S}}$.)*

- **Magnetic frustration & phase transition:** Competing nearest-neighbor ($J_1$) and next-nearest-neighbor diagonal ($J_2$) antiferromagnetic couplings drive the system from long-range Néel order peaked at $S(\pi, \pi)$ ($J_2 = 0$), through a strongly frustrated non-magnetic regime around $J_2 / J_1 \approx 0.5$, toward striped order peaked at $S(\pi, 0)$ ($J_2 / J_1 \gtrsim 0.6$).
- **Magnetization conservation:** Total magnetization $M_z = \sum_i Z_i$ commutes with $H$, allowing both Exact Diagonalization and MCMC sampling to operate strictly inside a fixed `sz_sector` ($M_z = 0$).
- **Marshall sign rotation:** On an even-by-even periodic square lattice (`marshall_sign=True`), applying the exact bipartite unitary rotation flips the nearest-neighbor off-diagonal coupling to $-2J_1$ while leaving diagonal $J_2$ bonds at $+2J_2$. At $J_2 = 0$ the ground state is strictly positive; at $J_2 = 0.5$ frustration breaks the Marshall sign rule, requiring the neural ansatz to learn non-Marshall sign corrections.

## Method & Architecture

### 1. Three-Stage Validation Pipeline
1. **Exact Diagonalization (`src/ed_solver.py`):** Assembles the sparse 2D $J_1\text{--}J_2$ Hamiltonian (`src/hamiltonian.py`) on $4 \times 4$ and computes exact ground states, low-lying spectra, static spin structure factors $S(\pi, \pi)$ and $S(\pi, 0)$, Marshall sign purity, and half-lattice von Neumann entanglement entropy $S(\rho_A)$.
2. **Exact Variational NQS (`src/exact_vmc.py`):** Trains `ResNet2DNQS` on $4 \times 4$ by directly minimizing $E(\theta) = \langle \psi_\theta \vert{} H \vert{} \psi_\theta \rangle / \langle \psi_\theta \vert{} \psi_\theta \rangle$ over all $12{,}870$ basis states via dense COO index contractions (CPU/CUDA/MPS-compatible), establishing the zero-noise expressivity ceiling of the architecture.
3. **Variational Monte Carlo (`src/vmc.py`):** Eliminates explicit basis enumeration and sparse matrices to scale beyond ED onto $6 \times 6$:
   - **2D Parallel MCMC:** Persistent vectorized Metropolis-Hastings chains mixing symmetric nearest-neighbor bond swaps (`nn_swap_prob=0.75`) with global up/down swaps, sampling from $\vert{}\psi_\theta(\sigma)\vert{}^2$.
   - **Matrix-free local energy:** Chunked batched evaluation of $E_{\text{loc}}(\sigma) = \langle \sigma \vert{} H \vert{} \psi_\theta \rangle / \psi_\theta(\sigma)$ over all $J_1$ and $J_2$ bonds.
   - **Stabilized score-function gradient:** Detached baseline-subtracted surrogate loss $\nabla_\theta E = 2\,\mathbb{E}_{\sigma \sim \vert{}\psi_\theta\vert{}^2}\!\left[(E_{\text{loc}}(\sigma) - \bar{E}_{\text{loc}})\,\nabla_\theta \log \vert{}\psi_\theta(\sigma)\vert{}\right]$ with median-absolute-deviation (MAD) outlier clipping and 2D correlation/structure-factor estimators.

### 2. Neural Ansatz (`src/nqs.py`)
`ResNet2DNQS` is a 2D pre-activation circular Residual Network (`channels=24`, `n_blocks=2`) that enforces exact 2D periodic translation invariance (via backend-safe circular padding) and $\mathbb{Z}_2$ spin-flip symmetry ($\psi(-\sigma) = \psi(\sigma)$). For real symmetric Hamiltonians, it parameterizes signed wavefunctions as:

$$\psi_\theta(\sigma) = \exp\!\big(a_\theta(\sigma)\big) \cdot \tanh\!\big(z_\theta(\sigma)\big)$$

- **`amp_head` ($a_\theta$):** Uses extensive sum pooling over $(x, y)$ so $\log\vert{}\psi_\theta\vert{}$ scales naturally with system size $N = L_x L_y$.
- **`sign_head` ($z_\theta$):** Enabled for frustrated $J_2 \neq 0$ runs; uses intensive mean pooling initialized with a positive bias (`+0.5`) so training starts in the Marshall sign basis while allowing smooth, barrier-free zero crossings.

## Benchmark Results

Energies per site $E_0 / N$ in Pauli units ($4 \times E_{\mathbf{S}\cdot\mathbf{S}}$). Exact $6 \times 6$ reference energies are from symmetry-reduced ED (Schulz et al., 1996).

| Lattice ($N$) | $J_2 / J_1$ | Exact ED / Ref | Stage 2 Exact NQS (Rel. Err) | Stage 3 VMC (Rel. Err) |
| :--- | :---: | :---: | :---: | :---: |
| **$4 \times 4$ ($16$)** | $0.0$ | $-2.80712$ | $-2.80710$ (`8.15e-06`, $F = 0.99999$) | $-2.80703 \pm 0.00025$ (`3.28e-05`) |
| **$4 \times 4$ ($16$)** | $0.5$ | $-2.11448$ | $-2.11430$ (`8.60e-05`, $F = 0.99988$) | $-2.06593 \pm 0.00192$ (`2.30e-02`) |
| **$6 \times 6$ ($36$)** | $0.0$ | $-2.71549$ | — | $-2.71451 \pm 0.00041$ (`3.59e-04`)\* |
| **$6 \times 6$ ($36$)** | $0.5$ | $-2.01524$ | — | $-1.99906 \pm 0.00118$ (`8.03e-03`) |

*\*Warm-starting $6 \times 6$ ($J_2 = 0.0$) from converged $4 \times 4$ convolutional weights reached $-2.71522 \pm 0.00040$ (`1.01e-04` relative error).*

**Note on frustrated VMC ($J_2 = 0.5$):** Stage 2 confirms that `ResNet2DNQS` accurately represents the frustrated non-Marshall sign structure (`8.60e-05` error on $4 \times 4$). Under Stage 3 MCMC training, first-order Adam combined with the signed `tanh` readout plateaus around $\sim 1\text{--}2\%$ due to near-node local-energy variance and ill-conditioned sign-landscape curvature. Replacing Adam + `tanh` with a nodeless complex phase ansatz trained via Minimum-norm Stochastic Reconfiguration (MinSR) is left as future work.

## Project Structure

```text
├── src/
│   ├── config.py        # J1J2Config dataclass
│   ├── hamiltonian.py   # 2D J1-J2 bonds, Marshall validation & sparse Hamiltonian
│   ├── ed_solver.py     # Exact diagonalization, structure factors S(q) & entanglement entropy
│   ├── nqs.py           # Device selector (CUDA/MPS/CPU), spin conversion & ResNet2DNQS
│   ├── exact_vmc.py     # Stage 2 exact-sum variational training (dense COO contraction)
│   └── vmc.py           # Stage 3 2D vectorized MCMC, local energy, VMC loop & checkpoints
└── notebooks/
    ├── exact_diag.ipynb # Stage 1 4x4 ED benchmarks & J2/J1 phase-transition sweep
    ├── exact_nqs.ipynb  # Stage 2 4x4 Exact NQS vs. ED validation (J2 = 0.0 and 0.5)
    └── vmc_nqs.ipynb    # Stage 3 4x4 validation, 6x6 scaling & centered 2D C(dx, dy) maps

```

## Installation & Usage

Requires Python 3.11+ (automatically accelerates on Apple Silicon `mps` or `cuda` when available):

```bash
pip install torch numpy scipy matplotlib tqdm jupyter

```

Run the notebooks in order to reproduce each stage:

1. `notebooks/exact_diag.ipynb` — Verifies $4 \times 4$ ED benchmarks and sweeps $J_2 / J_1$ across the Néel-to-striped transition.
2. `notebooks/exact_nqs.ipynb` — Trains `ResNet2DNQS` via exact summation on $4 \times 4$ ($J_2 = 0.0$ and $0.5$) and compares energy, fidelity, $S(\pi, \pi)$, and entanglement entropy against ED.
3. `notebooks/vmc_nqs.ipynb` — Validates 2D VMC against ED on $4 \times 4$, scales to $6 \times 6$, saves trained checkpoints, and plots convergence curves and centered 2D spin correlation maps $C(\Delta x, \Delta y)$.

## References

* H. J. Schulz, T. A. L. Ziman, and D. Poilblanc, *Magnetic order and disorder in the frustrated quantum Heisenberg antiferromagnet in two dimensions*, J. Phys. I France **6**, 675–703 (1996).
* G. Carleo and M. Troyer, *Solving the quantum many-body problem with artificial neural networks*, Science **355**, 602–606 (2017).
* K. Choo, T. Neupert, and G. Carleo, *Two-dimensional frustrated $J_1\text{--}J_2$ model studied with neural network quantum states*, Phys. Rev. B **100**, 125124 (2019).
* A. Chen and M. Heyl, *Empowering deep neural quantum states through efficient optimization*, Nature Physics **20**, 1476–1481 (2024).

## Development Methodology

Core PyTorch boilerplate and code scaffolding were developed with the assistance of AI coding tools. My primary contributions focus on the physical formulation, three-stage validation design, diagnosing frustrated sign-structure and VMC optimization bottlenecks (polar amplitude collapse, near-node variance, and periodic correlation geometry), and running the $4 \times 4$ and $6 \times 6$ benchmarks on Apple Silicon (MPS).