from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device(device: Optional[str] = None) -> torch.device:
    """Resolve 'auto'/None to CUDA -> MPS -> CPU, or use an explicit device string."""
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def states_to_spins(
    states: np.ndarray,
    n_sites: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Convert integer bitstrings (bit 0 = |up>, bit 1 = |down>)
    to a float32 tensor of spins in {+1.0, -1.0} of shape (dim, n_sites).
    """
    shifts = np.arange(n_sites, dtype=np.int64)
    bits = (states[:, None] >> shifts) & 1
    spins = np.where(bits == 0, 1.0, -1.0).astype(np.float32)
    t = torch.from_numpy(spins)
    return t.to(device) if device is not None else t


def _pad2d(x: torch.Tensor, pad: int, pbc: bool) -> torch.Tensor:
    """Backend-safe 2D periodic (circular) or zero padding for CPU, CUDA, and MPS."""
    if pad == 0:
        return x
    if pbc:
        x = torch.cat([x[..., -pad:, :], x, x[..., :pad, :]], dim=-2)
        x = torch.cat([x[..., :, -pad:], x, x[..., :, :pad]], dim=-1)
        return x
    return F.pad(x, (pad, pad, pad, pad), mode="constant", value=0.0)


class ResBlock2D(nn.Module):
    """Pre-activation 2D convolutional residual block with periodic or zero padding."""

    def __init__(self, channels: int, pbc: bool = True):
        super().__init__()
        self.pbc = pbc
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=0)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=0)
        nn.init.normal_(self.conv2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(_pad2d(F.gelu(x), 1, self.pbc))
        h = self.conv2(_pad2d(F.gelu(h), 1, self.pbc))
        return x + h



class ResNet2DNQS(nn.Module):
    def __init__(
        self,
        lx: int,
        ly: int,
        channels: int = 24,
        n_blocks: int = 2,
        pbc: bool = True,
        use_sign: bool = True,
        spin_flip_sym: bool = True,
    ):
        super().__init__()
        self.lx = lx
        self.ly = ly
        self.channels = channels
        self.n_blocks = n_blocks
        self.pbc = pbc
        self.use_sign = use_sign
        self.spin_flip_sym = spin_flip_sym

        self.stem = nn.Conv2d(1, channels, kernel_size=3, padding=0)
        self.blocks = nn.ModuleList(
            [ResBlock2D(channels, pbc=pbc) for _ in range(n_blocks)]
        )

        self.amp_head = nn.Linear(channels, 1, bias=False)
        nn.init.normal_(self.amp_head.weight, mean=0.0, std=0.05)

        if use_sign:
            self.sign_head = nn.Sequential(
                nn.Linear(channels, channels),
                nn.GELU(),
                nn.Linear(channels, 1),
            )
            nn.init.normal_(self.sign_head[-1].weight, mean=0.0, std=0.05)
            nn.init.constant_(self.sign_head[-1].bias, 0.5)
        else:
            self.sign_head = None

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(_pad2d(x, 1, self.pbc))
        for block in self.blocks:
            h = block(h)
        return F.gelu(h)

    def forward(self, spins: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = spins.reshape(-1, 1, self.lx, self.ly)
        if self.spin_flip_sym:
            b = x.shape[0]
            h = self._encode(torch.cat([x, -x], dim=0))
            h = 0.5 * (h[:b] + h[b:])
        else:
            h = self._encode(x)

        log_amp = self.amp_head(h.sum(dim=(-2, -1))).squeeze(-1)
        if self.sign_head is not None:
            sign_val = torch.tanh(self.sign_head(h.mean(dim=(-2, -1))).squeeze(-1))
        else:
            sign_val = torch.ones_like(log_amp)

        return log_amp, sign_val