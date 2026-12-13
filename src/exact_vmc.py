from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import torch

from src.config import XXZConfig
from src.hamiltonian import build_xxz_hamiltonian
from src.nqs import ConvRBM, states_to_spins


@dataclass
class ExactNQSResult:
    model: ConvRBM
    energy_history: np.ndarray
    final_energy: float
    psi: np.ndarray       # Normalized complex wavefunction vector
    states: np.ndarray    # Integer bitstring basis


def _scipy_csr_to_torch_coo(H_csr: sp.csr_matrix) -> torch.Tensor:
    H_coo = H_csr.tocoo()
    indices = torch.tensor(np.vstack([H_coo.row, H_coo.col]), dtype=torch.long)
    values = torch.tensor(H_coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, size=H_coo.shape).coalesce()


def train_exact_nqs(
    cfg: XXZConfig,
    alpha: int = 4,
    steps: int = 1000,
    lr: float = 1e-2,
    seed: int = 0,
) -> ExactNQSResult:
    """
    Train a ConvRBM NQS by directly minimizing the exact variational energy
    E(theta) = <psi_theta | H | psi_theta> / <psi_theta | psi_theta>.
    """
    torch.manual_seed(seed)

    # Reuse the exact Stage 1 sparse Hamiltonian and basis
    H_csr, states = build_xxz_hamiltonian(cfg)
    H_torch = _scipy_csr_to_torch_coo(H_csr)
    spins = states_to_spins(states, cfg.n_sites)

    model = ConvRBM(n_sites=cfg.n_sites, alpha=alpha)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=lr * 0.1
    )

    energy_history = np.empty(steps, dtype=np.float64)

    for step in range(steps):
        optimizer.zero_grad()

        log_amp, phase = model(spins)
        # Shift log_amp for numerical stability before exp (cancels in ratio)
        amp = torch.exp(log_amp - log_amp.max().detach())
        psi_2col = torch.stack([amp * torch.cos(phase), amp * torch.sin(phase)], dim=1)

        H_psi = torch.sparse.mm(H_torch, psi_2col)
        energy = (psi_2col * H_psi).sum() / (psi_2col * psi_2col).sum()

        energy.backward()
        optimizer.step()
        scheduler.step()

        energy_history[step] = energy.item()

    # Extract final normalized complex wavefunction
    with torch.no_grad():
        log_amp, phase = model(spins)
        amp = torch.exp(log_amp - log_amp.max())
        psi = (amp * torch.cos(phase) + 1j * amp * torch.sin(phase)).numpy()
        psi = psi / np.linalg.norm(psi)

    return ExactNQSResult(
        model=model,
        energy_history=energy_history,
        final_energy=float(energy_history[-1]),
        psi=psi,
        states=states,
    )