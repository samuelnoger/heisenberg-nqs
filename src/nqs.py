from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def states_to_spins(states: np.ndarray, n_sites: int) -> torch.Tensor:
    """
    Convert integer bitstrings (bit 0 = |up>, bit 1 = |down>)
    to a float32 tensor of spins in {+1.0, -1.0} of shape (dim, n_sites).
    """
    shifts = np.arange(n_sites, dtype=np.int64)
    bits = (states[:, None] >> shifts) & 1
    spins = np.where(bits == 0, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(spins)


class ConvRBM(nn.Module):
    """
    Translation- and spin-flip-invariant Restricted Boltzmann Machine (Carleo & Troyer 2017).
    Computes log psi(sigma) = sum_{f, j} log(2 * cosh((W_f * sigma)_j)) over all N
    periodic shifts. Designed for Marshall-rotated positive ground states (phase = 0).
    """

    def __init__(self, n_sites: int, alpha: int = 4):
        super().__init__()
        self.n_sites = n_sites
        self.alpha = alpha
        self.conv = nn.Conv1d(1, alpha, kernel_size=n_sites, bias=False)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.05)

    def forward(self, spins: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Circularly pad right by (N - 1) so Conv1d evaluates all N periodic shifts
        x = F.pad(spins.unsqueeze(1), (0, self.n_sites - 1), mode="circular")
        h = self.conv(x)  # (batch, alpha, n_sites)
        # Overflow-free log(2 * cosh(h)) = |h| + softplus(-2|h|)
        abs_h = torch.abs(h)
        log_amp = (abs_h + F.softplus(-2.0 * abs_h)).sum(dim=(1, 2))
        phase = torch.zeros_like(log_amp)
        return log_amp, phase