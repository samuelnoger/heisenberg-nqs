from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from src.config import XXZConfig
from src.nqs import ConvRBM


@dataclass
class VMCResult:
    model: ConvRBM
    energy_history: np.ndarray       # Mean E_loc per optimization step
    energy_std_history: np.ndarray   # Std of E_loc per step (shrinks via zero-variance principle)
    accept_rate_history: np.ndarray  # MCMC acceptance rate per step
    final_energy: float              # High-statistics post-training energy estimate
    final_energy_err: float          # Standard error on final_energy
    samples: torch.Tensor            # Final MCMC spin samples, shape (n_eval_samples, n_sites)


def save_vmc(path: str, cfg: XXZConfig, res: VMCResult) -> None:
    """Save trained ConvRBM weights, config, and training summary."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "cfg": asdict(cfg),
            "alpha": res.model.alpha,
            "state_dict": res.model.state_dict(),
            "energy_history": res.energy_history,
            "energy_std_history": res.energy_std_history,
            "final_energy": res.final_energy,
            "final_energy_err": res.final_energy_err,
        },
        path,
    )


def load_vmc(path: str) -> Tuple[XXZConfig, ConvRBM, dict]:
    """Reload config, ConvRBM model, and saved metrics."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = XXZConfig(**ckpt["cfg"])
    model = ConvRBM(n_sites=cfg.n_sites, alpha=ckpt["alpha"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return cfg, model, ckpt


def _get_bonds(cfg: XXZConfig) -> list[Tuple[int, int]]:
    bonds = [(i, i + 1) for i in range(cfg.n_sites - 1)]
    if cfg.pbc and cfg.n_sites > 2:
        bonds.append((cfg.n_sites - 1, 0))
    return bonds


def init_spins(n_chains: int, cfg: XXZConfig) -> torch.Tensor:
    """Initialize n_chains random spin configurations in {-1, +1}^N."""
    n = cfg.n_sites
    if cfg.sz_sector is None:
        return torch.randint(0, 2, (n_chains, n), dtype=torch.float32) * 2.0 - 1.0

    if (n - cfg.sz_sector) % 2 != 0 or abs(cfg.sz_sector) > n:
        raise ValueError(f"Invalid sz_sector={cfg.sz_sector} for n_sites={n}.")

    n_down = (n - cfg.sz_sector) // 2
    spins = torch.ones((n_chains, n), dtype=torch.float32)
    if n_down > 0:
        perm = torch.argsort(torch.rand(n_chains, n), dim=1)
        spins.scatter_(1, perm[:, :n_down], -1.0)
    return spins


@torch.no_grad()
def mcmc_sweep(
    model: nn.Module,
    spins: torch.Tensor,
    cfg: XXZConfig,
    n_sweeps: int = 1,
) -> Tuple[torch.Tensor, float]:
    """
    Advance parallel Metropolis-Hastings chains by n_sweeps * n_sites proposals.
    Conserves sz_sector when set by swapping a random up/down pair; otherwise
    proposes single-spin flips.
    """
    n_chains, n_sites = spins.shape
    if cfg.sz_sector is not None and abs(cfg.sz_sector) == n_sites:
        return spins, 0.0

    row_idx = torch.arange(n_chains, device=spins.device)
    log_amp, _ = model(spins)
    n_proposals = max(1, n_sweeps * n_sites)
    accepted_total = 0.0

    for _ in range(n_proposals):
        proposal = spins.clone()
        if cfg.sz_sector is None:
            idx = torch.randint(0, n_sites, (n_chains,), device=spins.device)
            proposal[row_idx, idx] = -proposal[row_idx, idx]
        else:
            # Uniformly pick one up-spin and one down-spin -> symmetric & preserves M_z
            idx_up = torch.multinomial((spins > 0).float(), 1).squeeze(1)
            idx_down = torch.multinomial((spins < 0).float(), 1).squeeze(1)
            proposal[row_idx, idx_up] = -1.0
            proposal[row_idx, idx_down] = 1.0

        log_amp_prop, _ = model(proposal)
        log_accept = 2.0 * (log_amp_prop - log_amp)
        accept = torch.log(torch.rand(n_chains, device=spins.device)) < log_accept

        spins = torch.where(accept[:, None], proposal, spins)
        log_amp = torch.where(accept, log_amp_prop, log_amp)
        accepted_total += accept.float().mean().item()

    return spins, accepted_total / n_proposals


@torch.no_grad()
def compute_local_energy(
    model: nn.Module,
    spins: torch.Tensor,
    cfg: XXZConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Batched matrix-free local energy E_loc(sigma) = <sigma|H|psi> / psi(sigma)
    for the 1D XXZ Hamiltonian in Pauli units. Returns (e_real, e_imag).
    """
    if cfg.marshall_sign and cfg.pbc and cfg.n_sites % 2 != 0:
        raise ValueError("Marshall sign rotation with PBC requires an even number of sites.")

    bonds = _get_bonds(cfg)
    log_amp_0, phase_0 = model(spins)
    off_diag_sign = -1.0 if cfg.marshall_sign else 1.0

    e_real = torch.zeros(spins.shape[0], dtype=torch.float32, device=spins.device)
    e_imag = torch.zeros_like(e_real)

    flipped_batches = []
    row_indices = []

    for i, j in bonds:
        e_real += cfg.J * cfg.delta * (spins[:, i] * spins[:, j])

        diff_idx = torch.nonzero(spins[:, i] != spins[:, j], as_tuple=False).squeeze(1)
        if diff_idx.numel() > 0:
            flipped = spins[diff_idx].clone()
            flipped[:, i] = -flipped[:, i]
            flipped[:, j] = -flipped[:, j]
            flipped_batches.append(flipped)
            row_indices.append(diff_idx)

    if flipped_batches:
        all_flipped = torch.cat(flipped_batches, dim=0)
        all_rows = torch.cat(row_indices, dim=0)

        la_f, ph_f = model(all_flipped)
        d_la = torch.clamp(la_f - log_amp_0[all_rows], max=20.0)
        d_ph = ph_f - phase_0[all_rows]
        ratio = torch.exp(d_la)

        e_real.index_add_(0, all_rows, off_diag_sign * 2.0 * cfg.J * ratio * torch.cos(d_ph))
        e_imag.index_add_(0, all_rows, off_diag_sign * 2.0 * cfg.J * ratio * torch.sin(d_ph))

    return e_real, e_imag


def mc_zz_correlation(samples: torch.Tensor, i: int, j: int) -> Tuple[float, float]:
    """Estimate <Z_i Z_j> and its standard error from MCMC spin samples."""
    zz = samples[:, i] * samples[:, j]
    mean = zz.mean().item()
    err = zz.std(unbiased=True).item() / np.sqrt(len(zz))
    return mean, err


def train_vmc(
    cfg: XXZConfig,
    model: Optional[ConvRBM] = None,
    alpha: int = 4,
    n_chains: int = 512,
    n_sweeps: int = 1,
    burn_in: int = 10,
    steps: int = 500,
    lr: float = 1e-2,
    seed: int = 0,
    log_every: int = 100,
) -> VMCResult:
    """Train a ConvRBM Neural Quantum State with Variational Monte Carlo."""
    torch.manual_seed(seed)

    if model is None:
        model = ConvRBM(n_sites=cfg.n_sites, alpha=alpha)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=lr * 0.1
    )

    # Initialize persistent MCMC walkers and burn in
    spins = init_spins(n_chains, cfg)
    spins, _ = mcmc_sweep(model, spins, cfg, n_sweeps=burn_in)

    energy_history = np.empty(steps, dtype=np.float64)
    energy_std_history = np.empty(steps, dtype=np.float64)
    accept_rate_history = np.empty(steps, dtype=np.float64)

    for step in range(steps):
        # Sample spin configurations ~ |psi_theta|^2
        spins, acc_rate = mcmc_sweep(model, spins, cfg, n_sweeps=n_sweeps)

        # Compute detached local energies without building H
        e_real, e_imag = compute_local_energy(model, spins, cfg)

        # Score-function / policy-gradient VMC surrogate loss
        optimizer.zero_grad()
        log_amp, phase = model(spins)
        e_real_c = e_real - e_real.mean()
        e_imag_c = e_imag - e_imag.mean()
        loss = 2.0 * (e_real_c * log_amp + e_imag_c * phase).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        e_mean = e_real.mean().item()
        e_std = e_real.std().item()
        energy_history[step] = e_mean
        energy_std_history[step] = e_std
        accept_rate_history[step] = acc_rate

        if log_every and (step % log_every == 0 or step == steps - 1):
            print(
                f"Step {step:4d} | E = {e_mean:9.4f} "
                f"| E/N = {e_mean / cfg.n_sites:7.4f} "
                f"| std(E_loc) = {e_std:6.3f} "
                f"| acc = {acc_rate:.2f}"
            )

    # Final higher-statistics evaluation pass
    eval_energies, eval_samples = [], []
    for _ in range(8):
        spins, _ = mcmc_sweep(model, spins, cfg, n_sweeps=2)
        e_r, _ = compute_local_energy(model, spins, cfg)
        eval_energies.append(e_r)
        eval_samples.append(spins.clone())

    all_e = torch.cat(eval_energies)
    all_samples = torch.cat(eval_samples, dim=0)
    final_energy = all_e.mean().item()
    final_energy_err = all_e.std(unbiased=True).item() / np.sqrt(len(all_e))

    return VMCResult(
        model=model,
        energy_history=energy_history,
        energy_std_history=energy_std_history,
        accept_rate_history=accept_rate_history,
        final_energy=final_energy,
        final_energy_err=final_energy_err,
        samples=all_samples,
    )