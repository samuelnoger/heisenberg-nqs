from itertools import combinations
from typing import Optional, Tuple
import numpy as np
import scipy.sparse as sp

from src.config import XXZConfig


def get_basis_states(n_sites: int, sz_sector: Optional[int] = None) -> np.ndarray:
    """Returns sorted integer bitstrings spanning the Hilbert space (or fixed sz sector) of a spin-1/2 chain with n_sites."""
    if sz_sector is None:
        return np.arange(1 << n_sites, dtype=np.int64)

    if (n_sites - sz_sector) % 2 != 0 or abs(sz_sector) > n_sites:
        raise ValueError(f"Invalid sz_sector={sz_sector} for n_sites={n_sites}.")

    n_down = (n_sites - sz_sector) // 2
    states = [
        sum(1 << bit for bit in comb)
        for comb in combinations(range(n_sites), n_down)
    ]
    return np.sort(np.array(states, dtype=np.int64))


def build_xxz_hamiltonian(cfg: XXZConfig) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Assemble the sparse 1D Heisenberg XXZ Hamiltonian in Pauli units:
        H = J * sum_<i,j> (X_i X_j + Y_i Y_j + delta * Z_i Z_j)
    When cfg.marshall_sign=True, applies the exact Marshall sign rotation
    flipping the off-diagonal term from +2J to -2J.
    Returns (H_csr, basis_states).
    """
    n = cfg.n_sites
    if cfg.marshall_sign and cfg.pbc and n % 2 != 0:
        raise ValueError("Marshall sign rotation with PBC requires an even number of sites.")

    states = get_basis_states(n, cfg.sz_sector)
    dim = len(states)
    is_full_space = cfg.sz_sector is None
    bonds = [(i, i + 1) for i in range(n - 1)]
    if cfg.pbc and n > 2:
        bonds.append((n - 1, 0))

    off_diag = (-2.0 if cfg.marshall_sign else 2.0) * cfg.J
    diag = np.zeros(dim, dtype=np.float64)
    rows, cols, vals = [], [], []

    for i, j in bonds:
        bit_i = (states >> i) & 1
        bit_j = (states >> j) & 1
        same = bit_i == bit_j

        # Diagonal Z_i Z_j term
        diag += cfg.J * cfg.delta * np.where(same, 1.0, -1.0)

        # Off-diagonal (X_i X_j + Y_i Y_j) flip-flop term
        diff_idx = np.nonzero(~same)[0]
        if diff_idx.size > 0:
            flip_mask = (1 << i) | (1 << j)
            flipped = states[diff_idx] ^ flip_mask
            col_idx = flipped if is_full_space else np.searchsorted(states, flipped)

            rows.append(diff_idx)
            cols.append(col_idx)
            vals.append(np.full(diff_idx.size, off_diag, dtype=np.float64))

    all_rows = np.concatenate([np.arange(dim, dtype=np.int64), *rows])
    all_cols = np.concatenate([np.arange(dim, dtype=np.int64), *cols])
    all_vals = np.concatenate([diag, *vals])

    H = sp.coo_matrix((all_vals, (all_rows, all_cols)), shape=(dim, dim)).tocsr()
    return H, states