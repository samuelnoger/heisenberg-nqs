from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from src.config import J1J2Config
from src.hamiltonian import get_bonds, validate_marshall_sign
from src.nqs import ResNet2DNQS, get_device


@dataclass
class VMCResult:
    model: ResNet2DNQS
    energy_history: np.ndarray       # Mean E_loc per optimization step
    energy_std_history: np.ndarray   # Std of E_loc per step (shrinks via zero-variance principle)
    accept_rate_history: np.ndarray  # MCMC acceptance rate per step
    final_energy: float              # High-statistics post-training energy estimate
    final_energy_err: float          # Standard error on final_energy
    samples: torch.Tensor            # Final MCMC spin samples on CPU, shape (n_eval_samples, n_sites)


def save_vmc(path: str, cfg: J1J2Config, res: VMCResult) -> None:
    """Save trained ResNet2DNQS weights, config, and training summary."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "cfg": asdict(cfg),
            "model_kwargs": {
                "lx": res.model.lx,
                "ly": res.model.ly,
                "channels": res.model.channels,
                "n_blocks": res.model.n_blocks,
                "pbc": res.model.pbc,
                "use_sign": res.model.use_sign,
                "spin_flip_sym": res.model.spin_flip_sym,
            },
            "state_dict": {k: v.cpu() for k, v in res.model.state_dict().items()},
            "energy_history": res.energy_history,
            "energy_std_history": res.energy_std_history,
            "final_energy": res.final_energy,
            "final_energy_err": res.final_energy_err,
        },
        path,
    )


def load_vmc(
    path: str, device: Optional[str] = "cpu"
) -> Tuple[J1J2Config, ResNet2DNQS, dict]:
    """Reload config, ResNet2DNQS model, and saved metrics."""
    dev = get_device(device)
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    cfg = J1J2Config(**ckpt["cfg"])
    model = ResNet2DNQS(**ckpt["model_kwargs"]).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return cfg, model, ckpt


def _log_abs_psi(model: nn.Module, spins: torch.Tensor) -> torch.Tensor:
    """Smooth log|psi(sigma)| = log_amp + 0.5 * log(sign_val^2 + eps)."""
    log_amp, sign_val = model(spins)
    return log_amp + 0.5 * torch.log(sign_val.pow(2) + 1e-6)


def init_spins(
    n_chains: int, cfg: J1J2Config, device: torch.device
) -> torch.Tensor:
    """Initialize n_chains random spin configurations in {-1, +1}^N on `device`."""
    n = cfg.n_sites
    if cfg.sz_sector is None:
        return torch.randint(0, 2, (n_chains, n), dtype=torch.float32, device=device) * 2.0 - 1.0

    if (n - cfg.sz_sector) % 2 != 0 or abs(cfg.sz_sector) > n:
        raise ValueError(f"Invalid sz_sector={cfg.sz_sector} for n_sites={n}.")

    n_down = (n - cfg.sz_sector) // 2
    spins = torch.ones((n_chains, n), dtype=torch.float32, device=device)
    if n_down > 0:
        perm = torch.argsort(torch.rand(n_chains, n, device=device), dim=1)
        spins.scatter_(1, perm[:, :n_down], -1.0)
    return spins


@torch.no_grad()
def mcmc_sweep(
    model: nn.Module,
    spins: torch.Tensor,
    cfg: J1J2Config,
    n_sweeps: int = 1,
    nn_swap_prob: float = 0.75,
) -> Tuple[torch.Tensor, float]:
    """
    Advance parallel Metropolis-Hastings chains by n_sweeps * n_sites proposals
    sampling from |psi(sigma)|^2 = exp(2 * log_amp) * sign_val^2.
    When sz_sector is set, mixes symmetric nearest-neighbor bond swaps with
    global up/down swaps for high acceptance and ergodicity in 2D.
    """
    n_chains, n_sites = spins.shape
    device = spins.device
    if cfg.sz_sector is not None and abs(cfg.sz_sector) == n_sites:
        return spins, 0.0

    nn_pairs = [(i, j) for i, j, _, is_nn in get_bonds(cfg) if is_nn]
    if nn_pairs:
        nn_i = torch.tensor([p[0] for p in nn_pairs], dtype=torch.long, device=device)
        nn_j = torch.tensor([p[1] for p in nn_pairs], dtype=torch.long, device=device)
    else:
        nn_swap_prob = 0.0

    row_idx = torch.arange(n_chains, device=device)
    log_abs = _log_abs_psi(model, spins)
    n_proposals = max(1, n_sweeps * n_sites)
    accepted_moves = 0.0
    attempted_moves = 0.0

    for _ in range(n_proposals):
        if cfg.sz_sector is None:
            proposal = spins.clone()
            idx = torch.randint(0, n_sites, (n_chains,), device=device)
            proposal[row_idx, idx] = -proposal[row_idx, idx]
            active_idx = row_idx
        elif nn_swap_prob > 0.0 and torch.rand((), device=device).item() < nn_swap_prob:
            # Uniformly pick a nearest-neighbor bond -> exact symmetric proposal
            b_idx = torch.randint(0, len(nn_pairs), (n_chains,), device=device)
            i_idx = nn_i[b_idx]
            j_idx = nn_j[b_idx]
            diff = spins[row_idx, i_idx] != spins[row_idx, j_idx]
            active_idx = torch.nonzero(diff, as_tuple=False).squeeze(1)
            if active_idx.numel() == 0:
                continue
            proposal = spins[active_idx].clone()
            a_rows = torch.arange(active_idx.numel(), device=device)
            proposal[a_rows, i_idx[active_idx]] = -proposal[a_rows, i_idx[active_idx]]
            proposal[a_rows, j_idx[active_idx]] = -proposal[a_rows, j_idx[active_idx]]
        else:
            # Uniformly pick one up-spin and one down-spin -> exact symmetric global swap
            proposal = spins.clone()
            idx_up = torch.multinomial((spins > 0).float(), 1).squeeze(1)
            idx_down = torch.multinomial((spins < 0).float(), 1).squeeze(1)
            proposal[row_idx, idx_up] = -1.0
            proposal[row_idx, idx_down] = 1.0
            active_idx = row_idx

        log_abs_prop = _log_abs_psi(model, proposal)
        log_accept = 2.0 * (log_abs_prop - log_abs[active_idx])
        accept = torch.log(torch.rand(active_idx.numel(), device=device)) < log_accept

        if accept.any():
            acc_chains = active_idx[accept]
            spins[acc_chains] = proposal[accept]
            log_abs[acc_chains] = log_abs_prop[accept]

        accepted_moves += accept.float().sum().item()
        attempted_moves += float(active_idx.numel())

    acc_rate = accepted_moves / max(attempted_moves, 1.0)
    return spins, acc_rate


@torch.no_grad()
def compute_local_energy(
    model: nn.Module,
    spins: torch.Tensor,
    cfg: J1J2Config,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """
    Batched matrix-free local energy E_loc(sigma) = <sigma|H|psi> / psi(sigma)
    for the real 2D J1-J2 Hamiltonian in Pauli units.
    """
    validate_marshall_sign(cfg)
    bonds = get_bonds(cfg)
    device = spins.device

    log_amp_0, sign_0 = model(spins)
    inv_sign_0 = sign_0 / (sign_0.pow(2) + 1e-6)
    e_loc = torch.zeros(spins.shape[0], dtype=torch.float32, device=device)

    flipped_batches = []
    row_indices = []
    bond_weights = []

    for i, j, J_bond, is_nn in bonds:
        e_loc += (J_bond * cfg.delta) * (spins[:, i] * spins[:, j])

        diff_idx = torch.nonzero(spins[:, i] != spins[:, j], as_tuple=False).squeeze(1)
        if diff_idx.numel() > 0:
            flipped = spins[diff_idx].clone()
            flipped[:, i] = -flipped[:, i]
            flipped[:, j] = -flipped[:, j]
            off_diag = (-2.0 if (cfg.marshall_sign and is_nn) else 2.0) * J_bond

            flipped_batches.append(flipped)
            row_indices.append(diff_idx)
            bond_weights.append(
                torch.full((diff_idx.numel(),), off_diag, dtype=torch.float32, device=device)
            )

    if flipped_batches:
        all_flipped = torch.cat(flipped_batches, dim=0)
        all_rows = torch.cat(row_indices, dim=0)
        all_weights = torch.cat(bond_weights, dim=0)

        for start in range(0, all_flipped.shape[0], chunk_size):
            end = start + chunk_size
            rows_c = all_rows[start:end]
            la_f, sign_f = model(all_flipped[start:end])

            d_la = torch.clamp(la_f - log_amp_0[rows_c], max=15.0)
            contrib = all_weights[start:end] * torch.exp(d_la) * sign_f * inv_sign_0[rows_c]
            contrib = torch.clamp(contrib, min=-1e4, max=1e4)
            e_loc.index_add_(0, rows_c, contrib)

    return e_loc


def mc_zz_correlation(samples: torch.Tensor, i: int, j: int) -> Tuple[float, float]:
    """Estimate <Z_i Z_j> and its standard error from MCMC spin samples."""
    zz = samples[:, i] * samples[:, j]
    mean = zz.mean().item()
    err = zz.std(unbiased=True).item() / np.sqrt(len(zz))
    return mean, err


def mc_zz_correlation_map(samples: torch.Tensor, cfg: J1J2Config) -> np.ndarray:
    """
    Estimate the 2D spin correlation map C(dx, dy) of shape (lx, ly).
    Averages over all periodic lattice origins when cfg.pbc=True.
    """
    grids = samples.reshape(-1, cfg.lx, cfg.ly)
    corr_map = np.zeros((cfg.lx, cfg.ly), dtype=np.float64)
    for dx in range(cfg.lx):
        for dy in range(cfg.ly):
            if cfg.pbc:
                shifted = torch.roll(grids, shifts=(-dx, -dy), dims=(1, 2))
                corr_map[dx, dy] = (grids * shifted).mean().item()
            else:
                corr_map[dx, dy] = (grids[:, 0, 0] * grids[:, dx, dy]).mean().item()
    return corr_map


def mc_structure_factor(
    samples: torch.Tensor, cfg: J1J2Config, qx: float, qy: float
) -> Tuple[float, float]:
    """
    Estimate the 2D static spin structure factor S(qx, qy) and its standard error
    using S(q) = <(1/N) |sum_i exp(i q . r_i) Z_i|^2>.
    """
    xs = torch.arange(cfg.n_sites, dtype=torch.float32, device=samples.device) // cfg.ly
    ys = torch.arange(cfg.n_sites, dtype=torch.float32, device=samples.device) % cfg.ly
    arg = qx * xs + qy * ys
    re = (samples * torch.cos(arg)).sum(dim=1)
    im = (samples * torch.sin(arg)).sum(dim=1)
    sq = (re.pow(2) + im.pow(2)) / cfg.n_sites
    mean = sq.mean().item()
    err = sq.std(unbiased=True).item() / np.sqrt(len(sq))
    return mean, err


def train_vmc(
    cfg: J1J2Config,
    model: Optional[ResNet2DNQS] = None,
    channels: int = 24,
    n_blocks: int = 2,
    use_sign: Optional[bool] = None,
    spin_flip_sym: bool = True,
    n_chains: int = 512,
    n_sweeps: int = 1,
    burn_in: int = 15,
    nn_swap_prob: float = 0.75,
    steps: int = 500,
    lr: float = 3e-3,
    seed: int = 0,
    device: Optional[str] = "auto",
    log_every: int = 100,
) -> VMCResult:
    """Train a 2D ResNet2DNQS with Variational Monte Carlo."""
    torch.manual_seed(seed)
    dev = get_device(device)

    if model is None:
        if use_sign is None:
            use_sign = cfg.J2 != 0.0
        model = ResNet2DNQS(
            lx=cfg.lx,
            ly=cfg.ly,
            channels=channels,
            n_blocks=n_blocks,
            pbc=cfg.pbc,
            use_sign=use_sign,
            spin_flip_sym=spin_flip_sym,
        )
    model = model.to(dev)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=lr * 0.05
    )

    spins = init_spins(n_chains, cfg, device=dev)
    spins, _ = mcmc_sweep(model, spins, cfg, n_sweeps=burn_in, nn_swap_prob=nn_swap_prob)

    energy_history = np.empty(steps, dtype=np.float64)
    energy_std_history = np.empty(steps, dtype=np.float64)
    accept_rate_history = np.empty(steps, dtype=np.float64)

    pbar = tqdm(range(steps), desc=f"VMC {cfg.lx}x{cfg.ly} J2={cfg.J2} [{dev.type}]")

    for step in pbar:
        spins, acc_rate = mcmc_sweep(
            model, spins, cfg, n_sweeps=n_sweeps, nn_swap_prob=nn_swap_prob
        )
        e_loc = compute_local_energy(model, spins, cfg)

        optimizer.zero_grad()
        log_abs = _log_abs_psi(model, spins)
        # Clip rare near-node E_loc spikes before backprop (raw e_loc is still logged)
        e_med = e_loc.median()
        e_mad = (e_loc - e_med).abs().median().clamp(min=1e-2) * 1.4826
        e_grad = e_loc.clamp(e_med - 5.0 * e_mad, e_med + 5.0 * e_mad)
        e_centered = e_grad - e_grad.mean()
        loss = 2.0 * (e_centered * log_abs).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        e_mean = e_loc.mean().item()
        e_std = e_loc.std().item()
        energy_history[step] = e_mean
        energy_std_history[step] = e_std
        accept_rate_history[step] = acc_rate

        pbar.set_postfix(
            **{"E/N": f"{e_mean / cfg.n_sites:.4f}", "std": f"{e_std:.2f}", "acc": f"{acc_rate:.2f}"}
        )

    # Final higher-statistics evaluation pass
    model.eval()
    eval_energies, eval_samples = [], []
    for _ in range(8):
        spins, _ = mcmc_sweep(model, spins, cfg, n_sweeps=2, nn_swap_prob=nn_swap_prob)
        e_eval = compute_local_energy(model, spins, cfg)
        eval_energies.append(e_eval)
        eval_samples.append(spins.detach().cpu())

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