from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import scipy.sparse as sp
import torch
from tqdm.auto import tqdm

from src.config import J1J2Config
from src.hamiltonian import build_j1j2_hamiltonian
from src.nqs import ResNet2DNQS, get_device, states_to_spins


@dataclass
class ExactNQSResult:
    model: ResNet2DNQS
    energy_history: np.ndarray
    final_energy: float
    psi: np.ndarray       # Normalized complex wavefunction vector (on CPU)
    states: np.ndarray    # Integer bitstring basis


def _scipy_csr_to_coo_tensors(
    H_csr: sp.csr_matrix, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert SciPy CSR matrix to dense COO index/value tensors on `device`."""
    H_coo = H_csr.tocoo()
    rows = torch.tensor(H_coo.row, dtype=torch.long, device=device)
    cols = torch.tensor(H_coo.col, dtype=torch.long, device=device)
    vals = torch.tensor(H_coo.data, dtype=torch.float32, device=device)
    return rows, cols, vals


def train_exact_nqs(
    cfg: J1J2Config,
    channels: int = 24,
    n_blocks: int = 2,
    use_sign: bool = True,
    spin_flip_sym: bool = True,
    steps: int = 400,
    lr: float = 3e-3,
    seed: int = 0,
    device: Optional[str] = "auto",
) -> ExactNQSResult:
    """
    Train a 2D ResNet NQS by directly minimizing the exact variational energy
    E(theta) = <psi_theta | H | psi_theta> / <psi_theta | psi_theta>.
    """
    torch.manual_seed(seed)
    dev = get_device(device)

    H_csr, states = build_j1j2_hamiltonian(cfg)
    H_rows, H_cols, H_vals = _scipy_csr_to_coo_tensors(H_csr, dev)
    spins = states_to_spins(states, cfg.n_sites, device=dev)

    model = ResNet2DNQS(
        lx=cfg.lx,
        ly=cfg.ly,
        channels=channels,
        n_blocks=n_blocks,
        pbc=cfg.pbc,
        use_sign=use_sign,
        spin_flip_sym=spin_flip_sym,
    ).to(dev)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=lr * 0.05
    )

    energy_history = np.empty(steps, dtype=np.float64)
    pbar = tqdm(range(steps), desc=f"Training NQS [{dev.type}]")

    for step in pbar:
        optimizer.zero_grad()

        log_amp, sign_val = model(spins)
        amp = torch.exp(log_amp - log_amp.max().detach())
        psi = amp * sign_val

        numer = (H_vals * psi[H_rows] * psi[H_cols]).sum()
        denom = (psi * psi).sum()
        energy = numer / denom

        energy.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        e_val = energy.item()
        energy_history[step] = e_val
        pbar.set_postfix(E=f"{e_val:.5f}", **{"E/N": f"{e_val / cfg.n_sites:.5f}"})

    with torch.no_grad():
        log_amp, sign_val = model(spins)
        amp = torch.exp(log_amp - log_amp.max())
        psi = (amp * sign_val).cpu().numpy()
        psi = psi / np.linalg.norm(psi)

    return ExactNQSResult(
        model=model,
        energy_history=energy_history,
        final_energy=float(energy_history[-1]),
        psi=psi,
        states=states,
    )