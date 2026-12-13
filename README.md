# 1D XXZ Neural Quantum States (NQS)

A PyTorch and SciPy implementation of **Neural Quantum States** and **Variational Monte Carlo (VMC)** for finding the ground state of the 1D spin-$1/2$ Heisenberg XXZ chain. The project follows a three-stage validation ladder—from Exact Diagonalization, to exact-sum neural training, to matrix-free MCMC sampling—scaling from $N = 10$ spins up to $N = 40$ ($\approx 1.38 \times 10^{11}$ basis states in the $M_z = 0$ sector).

## Physics Model

We study the 1D Heisenberg XXZ chain in Pauli units:

$$H = J \sum_{\langle i, j \rangle} \left( X_i X_j + Y_i Y_j + \Delta Z_i Z_j \right)$$

* **Magnetization conservation:** Total magnetization $M_z = \sum_i Z_i$ commutes with $H$, allowing both Exact Diagonalization and MCMC sampling to operate strictly inside a fixed `sz_sector` (e.g., $M_z = 0$ for the antiferromagnetic ground state).
* **Marshall sign rotation:** For open chains or even-$N$ periodic rings (`marshall_sign=True`), applying the exact unitary rotation $U = \prod_{i \text{ odd}} Z_i$ flips the off-diagonal coupling from $+2J$ to $-2J$. All eigenvalues, $\langle Z_i Z_j \rangle$ correlations, and entanglement entropies remain identical while the ground state becomes strictly positive.

## Method & Architecture

### 1. Three-Stage Validation Pipeline
1. **Exact Diagonalization (`src/ed_solver.py`):** Assembles the sparse Hamiltonian (`src/hamiltonian.py`) and computes exact ground states, spectral gaps, spin correlations $\langle Z_i Z_j \rangle$, and half-chain von Neumann entanglement entropy $S(\rho_A)$ via SVD, including a phase-diagram sweep across $\Delta \in [-2, 3.5]$.
2. **Exact Variational NQS (`src/exact_vmc.py`):** Trains the neural ansatz at small $N$ by directly minimizing $E(\theta) = \langle \psi_\theta \vert{} H \vert{} \psi_\theta \rangle / \langle \psi_\theta \vert{} \psi_\theta \rangle$ over all basis states—establishing the zero-noise accuracy ceiling of the architecture.
3. **Variational Monte Carlo (`src/vmc.py`):** Eliminates explicit basis enumeration and sparse matrices to scale beyond ED:
   * **Parallel MCMC:** Persistent vectorized Metropolis-Hastings chains using $M_z$-conserving random spin swaps.
   * **Matrix-free local energy:** Batched evaluation of $E_{\text{loc}}(\sigma) = \langle \sigma \vert{} H \vert{} \psi_\theta \rangle / \psi_\theta(\sigma)$ over connected bonds.
   * **Score-function gradient:** Detached baseline-subtracted surrogate loss implementing $\nabla_\theta E = 2\,\text{Re}\,\mathbb{E}_{\sigma \sim \vert{}\psi_\theta\vert{}^2}\!\left[(E_{\text{loc}}(\sigma) - \bar{E}_{\text{loc}})\,\nabla_\theta \log \psi_\theta^*(\sigma)\right]$.

### 2. Neural Ansatz (`src/nqs.py`)
`ConvRBM` implements a translation- and spin-flip-invariant Restricted Boltzmann Machine (Carleo & Troyer, 2017) using circular 1D convolution:

$$\log \psi_\theta(\sigma) = \sum_{f=1}^{\alpha} \sum_{j=0}^{N-1} \ln\big(2\cosh((W_f * \sigma)_j)\big)$$

Sharing filters across all $N$ periodic shifts reduces the model to just $\alpha N$ trainable parameters (40 weights at $N = 10$, 160 weights at $N = 40$).

## Benchmark Results ($\Delta = 1.0$, PBC, $M_z = 0$)

All NQS runs below use `ConvRBM` with $\alpha = 4$, `marshall_sign=True`, and 600 Adam steps (`CosineAnnealingLR`):

| System | Method | Energy ($E_0$ or $E_0/N$) | Rel. Error | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **$N = 10$** ($252$ states) | Exact Diag (ED) | $-18.061785$ | — | $\langle Z_0 Z_1 \rangle = -0.60206$, $S(\rho_A) = 1.12410$ |
| **$N = 10$** ($252$ states) | Exact NQS (`ConvRBM`) | $-18.059092$ | $1.49 \times 10^{-4}$ | Fidelity $0.999816$, $\langle Z_0 Z_1 \rangle = -0.60124$, $S(\rho_A) = 1.12461$ |
| **$N = 10$** ($252$ states) | VMC (512 chains) | $-18.058786 \pm 0.002677$ | $1.66 \times 10^{-4}$ | Matches Exact NQS within statistical error |
| **$N = 40$** ($1.38 \times 10^{11}$ states) | VMC (512 chains) | $-1.76836 \pm 0.00047$ / site | $3.5 \times 10^{-3}$ | CFT/DMRG $N=40$ ref: $-1.77464$; $N\to\infty$ Bethe Ansatz: $-1.77259$ |

## Project Structure

```text
├── src/
│   ├── config.py        # XXZConfig dataclass
│   ├── hamiltonian.py   # Fixed-Mz basis generation & sparse XXZ Hamiltonian
│   ├── ed_solver.py     # Exact diagonalization, <Z_i Z_j>, and entanglement entropy
│   ├── nqs.py           # Bitstring-to-spin conversion & ConvRBM ansatz
│   ├── exact_vmc.py     # Stage 2 exact-sum variational training
│   └── vmc.py           # Stage 3 vectorized MCMC, local energy, VMC loop, checkpoints
└── notebooks/
    ├── exact_diag.ipynb # Stage 1 analytical checks & Delta phase diagram
    ├── exact_nqs.ipynb  # Stage 2 Exact NQS vs. ED validation
    └── vmc_nqs.ipynb    # Stage 3 N=10 VMC check, N=40 scaling & <Z_0 Z_r> decay
```

## Installation & Usage

Requires Python 3.11+:

```bash
pip install torch numpy scipy matplotlib jupyter
```

Run the notebooks in order to reproduce each stage:
1. `notebooks/exact_diag.ipynb` — Verifies $N = 2, 4, 14$ benchmarks and plots the $N = 10$ XXZ phase diagram.
2. `notebooks/exact_nqs.ipynb` — Trains `ConvRBM` via exact summation at $N = 10$ and compares energy, fidelity, correlations, and entanglement entropy against ED.
3. `notebooks/vmc_nqs.ipynb` — Validates VMC against ED at $N = 10$, scales to $N = 40$, saves the trained checkpoint, and plots the antiferromagnetic correlation decay $\langle Z_0 Z_r \rangle$.

## Reference

* G. Carleo and M. Troyer, *Solving the quantum many-body problem with artificial neural networks*, Science **355**, 602–606 (2017).

## Development Methodology

Core PyTorch boilerplate and code scaffolding were developed with the assistance of AI coding tools. My primary contributions focus on the physical formulation, three-stage validation design, debugging VMC mode collapse and symmetry constraints, and running the scaling benchmarks.