from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.sparse.linalg import eigsh

from src.config import XXZConfig
from src.hamiltonian import build_xxz_hamiltonian

@dataclass
class EDResult:
    energies: np.ndarray        # Lowest k eigenvalues (sorted ascending)
    ground_energy: float        # E_0
    gap: float                  # E_1 - E_0
    ground_state: np.ndarray    # Ground-state eigenvector |psi_0>
    states: np.ndarray          # Integer bitstring basis

def solve_ed(cfg: XXZConfig) -> EDResult:
    """ Solve for the lowest eigenvalues and ground state of the 1D XXZ chain."""

    H, states = build_xxz_hamiltonian(cfg)
    dim = H.shape[0]
    k = min(cfg.n_eigenvalues, dim)

    if dim <= 64 or k >= dim - 1:
        evals, evecs = np.linalg.eigh(H.toarray())
        evals, evecs = evals[:k], evecs[:, :k]
    else:
        evals, evecs = eigsh(H, k=k, which='SA')
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]

    gap = float(evals[1] - evals[0]) if k > 1 else 0.0
    return EDResult(
        energies=evals,
        ground_energy=float(evals[0]),
        gap=gap,
        ground_state=evecs[:, 0],
        states=states,
    )

def zz_correlation(psi: np.ndarray, states: np.ndarray, i: int, j: int) -> float:
    """Compute <psi| Z_i Z_j |psi> in the computational basis."""
    probs = np.abs(psi) ** 2
    bit_i = (states >> i) & 1
    bit_j = (states >> j) & 1
    return float(np.dot(probs, np.where(bit_i == bit_j, 1.0, -1.0)))

def zz_correlation_profile(psi: np.ndarray, states: np.ndarray, n_sites: int, ref_site: int = 0) -> np.ndarray:
    """Compute <Z_{ref} Z_j> for all sites j = 0 .. N-1."""
    return np.array([zz_correlation(psi, states, ref_site, j) for j in range(n_sites)])

def entanglement_entropy(psi: np.ndarray, states: np.ndarray, n_sites: int, cut: Optional[int] = None) -> float:
    """
    Von Neumann entanglement entropy S(rho_A) = -sum_k s_k^2 ln(s_k^2)
    for a bipartition cutting the chain into sites [0..cut-1] and [cut..N-1].
    Works for both full-space and fixed-Sz wavefunctions.
    """
    n_right = n_sites // 2 if cut is None else cut
    n_left = n_sites - n_right

    psi_mat = np.zeros((1 << n_left, 1 << n_right), dtype=psi.dtype)
    left_idx = states >> n_right
    right_idx = states & ((1 << n_right) - 1)
    psi_mat[left_idx, right_idx] = psi

    singular_vals = np.linalg.svd(psi_mat, compute_uv=False)
    probs = singular_vals[singular_vals > 1e-12] ** 2
    return float(-np.sum(probs * np.log(probs)))