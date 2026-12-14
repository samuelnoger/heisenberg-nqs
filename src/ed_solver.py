from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.sparse.linalg import eigsh

from src.config import J1J2Config
from src.hamiltonian import build_j1j2_hamiltonian


@dataclass
class EDResult:
    energies: np.ndarray        # Lowest k eigenvalues (sorted ascending)
    ground_energy: float        # E_0
    gap: float                  # E_1 - E_0
    ground_state: np.ndarray    # Ground-state eigenvector |psi_0>
    states: np.ndarray          # Integer bitstring basis


def solve_ed(cfg: J1J2Config) -> EDResult:
    """Solve for the lowest eigenvalues and ground state of the 2D J1-J2 model."""
    H, states = build_j1j2_hamiltonian(cfg)
    dim = H.shape[0]
    k = min(cfg.n_eigenvalues, dim)

    if dim <= 64 or k >= dim - 1:
        evals, evecs = np.linalg.eigh(H.toarray())
        evals, evecs = evals[:k], evecs[:, :k]
    else:
        evals, evecs = eigsh(H, k=k, which="SA")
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
    """Compute <psi| Z_i Z_j |psi> for two flattened site indices i, j."""
    probs = np.abs(psi) ** 2
    bit_i = (states >> i) & 1
    bit_j = (states >> j) & 1
    return float(np.dot(probs, np.where(bit_i == bit_j, 1.0, -1.0)))


def zz_correlation_matrix(psi: np.ndarray, states: np.ndarray, n_sites: int) -> np.ndarray:
    """Compute the full N x N correlation matrix C[i, j] = <psi| Z_i Z_j |psi>."""
    probs = np.abs(psi) ** 2
    shifts = np.arange(n_sites, dtype=np.int64)
    bits = (states[:, None] >> shifts) & 1
    spins = np.where(bits == 0, 1.0, -1.0)
    return (spins * probs[:, None]).T @ spins


def zz_correlation_map(psi: np.ndarray, states: np.ndarray, cfg: J1J2Config) -> np.ndarray:
    """
    Compute the 2D spin correlation map C(dx, dy) of shape (lx, ly).
    Averages over all lattice origins when cfg.pbc=True; otherwise measures from (0, 0).
    """
    C = zz_correlation_matrix(psi, states, cfg.n_sites)
    lx, ly = cfg.lx, cfg.ly
    if not cfg.pbc:
        return C[0].reshape(lx, ly)

    corr_map = np.zeros((lx, ly), dtype=np.float64)
    for x in range(lx):
        for y in range(ly):
            i = x * ly + y
            for dx in range(lx):
                for dy in range(ly):
                    j = ((x + dx) % lx) * ly + ((y + dy) % ly)
                    corr_map[dx, dy] += C[i, j]
    return corr_map / cfg.n_sites


def structure_factor(
    psi: np.ndarray, states: np.ndarray, cfg: J1J2Config, qx: float, qy: float
) -> float:
    """
    Compute the 2D static spin structure factor:
        S(qx, qy) = (1 / N) * sum_{i, j} exp(i * q . (r_i - r_j)) <Z_i Z_j>.
    Key momenta: (pi, pi) for Neel order, (pi, 0) / (0, pi) for striped order.
    """
    C = zz_correlation_matrix(psi, states, cfg.n_sites)
    xs = np.arange(cfg.n_sites) // cfg.ly
    ys = np.arange(cfg.n_sites) % cfg.ly
    phase = np.exp(1j * (qx * xs + qy * ys))
    return float(np.real(np.conj(phase) @ C @ phase) / cfg.n_sites)


def entanglement_entropy(
    psi: np.ndarray, states: np.ndarray, n_sites: int, cut: Optional[int] = None
) -> float:
    """
    Von Neumann entanglement entropy S(rho_A) = -sum_k s_k^2 ln(s_k^2).
    With default cut = n_sites // 2 on an even-lx 2D grid, cuts the lattice
    cleanly into left and right halves along x.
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