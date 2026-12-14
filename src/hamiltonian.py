from itertools import combinations
from typing import List, Optional, Tuple
import numpy as np
import scipy.sparse as sp

from src.config import J1J2Config


def get_basis_states(n_sites: int, sz_sector: Optional[int] = None) -> np.ndarray:
    """Return sorted integer bitstrings spanning the Hilbert space (or fixed M_z sector)."""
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


def validate_marshall_sign(cfg: J1J2Config) -> None:
    """Verify that the 2D checkerboard sublattice is compatible with periodic boundaries."""
    if cfg.marshall_sign and cfg.pbc:
        if (cfg.lx > 1 and cfg.lx % 2 != 0) or (cfg.ly > 1 and cfg.ly % 2 != 0):
            raise ValueError(
                f"Marshall sign rotation with PBC requires even lattice dimensions, "
                f"got ({cfg.lx}, {cfg.ly})."
            )


def get_bonds(cfg: J1J2Config) -> List[Tuple[int, int, float, bool]]:
    """
    Return unique 2D square-lattice bonds as (i, j, coupling, is_nn) tuples.
    Site (x, y) is flattened as index i = x * ly + y.
    """
    lx, ly = cfg.lx, cfg.ly
    bonds: List[Tuple[int, int, float, bool]] = []

    def idx(x: int, y: int) -> int:
        return x * ly + y

    # Nearest-neighbor (J1) bonds: horizontal (+x) and vertical (+y)
    if cfg.J1 != 0.0:
        seen_nn = set()
        for x in range(lx):
            for y in range(ly):
                u = idx(x, y)
                neighbors = []
                if x + 1 < lx:
                    neighbors.append(idx(x + 1, y))
                elif cfg.pbc and lx > 2:
                    neighbors.append(idx(0, y))

                if y + 1 < ly:
                    neighbors.append(idx(x, y + 1))
                elif cfg.pbc and ly > 2:
                    neighbors.append(idx(x, 0))

                for v in neighbors:
                    pair = (min(u, v), max(u, v))
                    if pair not in seen_nn:
                        seen_nn.add(pair)
                        bonds.append((pair[0], pair[1], cfg.J1, True))

    # Next-nearest-neighbor (J2) diagonal bonds: (+1, +1) and (+1, -1)
    if cfg.J2 != 0.0 and lx > 1 and ly > 1:
        seen_nnn = set()
        for x in range(lx):
            for y in range(ly):
                u = idx(x, y)
                for dx, dy in ((1, 1), (1, -1)):
                    nx, ny = x + dx, y + dy
                    if cfg.pbc:
                        nx %= lx
                        ny %= ly
                    elif not (0 <= nx < lx and 0 <= ny < ly):
                        continue
                    v = idx(nx, ny)
                    if u != v:
                        pair = (min(u, v), max(u, v))
                        if pair not in seen_nnn:
                            seen_nnn.add(pair)
                            bonds.append((pair[0], pair[1], cfg.J2, False))

    return bonds


def build_j1j2_hamiltonian(cfg: J1J2Config) -> Tuple[sp.csr_matrix, np.ndarray]:
    """
    Assemble the sparse 2D J1-J2 Heisenberg/XXZ Hamiltonian in Pauli units:
        H = sum_(i,j) J_ij * (X_i X_j + Y_i Y_j + delta * Z_i Z_j)
    When cfg.marshall_sign=True, applies the checkerboard rotation U = prod_{x+y odd} Z_{x,y},
    flipping NN off-diagonal terms (+2*J1 -> -2*J1) while leaving NNN terms (+2*J2) unchanged.
    """
    validate_marshall_sign(cfg)

    states = get_basis_states(cfg.n_sites, cfg.sz_sector)
    dim = len(states)
    is_full_space = cfg.sz_sector is None
    bonds = get_bonds(cfg)

    diag = np.zeros(dim, dtype=np.float64)
    rows, cols, vals = [], [], []

    for i, j, J_bond, is_nn in bonds:
        bit_i = (states >> i) & 1
        bit_j = (states >> j) & 1
        same = bit_i == bit_j

        # Diagonal Z_i Z_j term
        diag += J_bond * cfg.delta * np.where(same, 1.0, -1.0)

        # Off-diagonal (X_i X_j + Y_i Y_j) flip-flop term
        diff_idx = np.nonzero(~same)[0]
        if diff_idx.size > 0:
            flip_mask = (1 << i) | (1 << j)
            flipped = states[diff_idx] ^ flip_mask
            col_idx = flipped if is_full_space else np.searchsorted(states, flipped)

            off_diag = (-2.0 if (cfg.marshall_sign and is_nn) else 2.0) * J_bond
            rows.append(diff_idx)
            cols.append(col_idx)
            vals.append(np.full(diff_idx.size, off_diag, dtype=np.float64))

    all_rows = np.concatenate([np.arange(dim, dtype=np.int64), *rows])
    all_cols = np.concatenate([np.arange(dim, dtype=np.int64), *cols])
    all_vals = np.concatenate([diag, *vals])

    H = sp.coo_matrix((all_vals, (all_rows, all_cols)), shape=(dim, dim)).tocsr()
    return H, states