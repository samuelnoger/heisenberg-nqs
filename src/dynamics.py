from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy.sparse import spmatrix
from scipy.sparse.linalg import expm_multiply
import torch
import torch.nn as nn
from torch.func import functional_call, jacrev, vmap
from tqdm.auto import tqdm

from src.config import J1J2Config
from src.hamiltonian import get_bonds, validate_marshall_sign


@dataclass
class QuenchResult:
    times: np.ndarray            # (n_frames,)
    energies: np.ndarray         # (n_frames,) <H(t)> (must stay nearly constant)
    energy_errs: np.ndarray      # (n_frames,) MC std error (zeros for exact)
    corr_history: np.ndarray     # (n_frames, lx, ly) C(dx, dy, t)
    sq_history: np.ndarray       # (n_frames, lx, ly) full 2D structure factor S(qx, qy, t)
    s_neel: np.ndarray           # (n_frames,) S(pi, pi, t)
    s_stripe: np.ndarray         # (n_frames,) 0.5 * (S(pi, 0, t) + S(0, pi, t))
    tdvp_residuals: np.ndarray   # (n_frames,) relative TDVP error ||O dtheta - f|| / ||f||
    acc_rates: np.ndarray        # (n_frames,) MCMC acceptance rate


# ---------------------------------------------------------------------------
# Checkpoint & Parameter Utilities
# ---------------------------------------------------------------------------

def load_real_checkpoint_into_complex(
    checkpoint_path: str,
    model: nn.Module,
    device: torch.device,
) -> None:
    """
    Load a trained real (J2=0) ResNet2DNQS checkpoint into a complex (use_phase=True)
    model and zero-initialize `phase_head` so psi(t=0) matches the real ground state.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        state_dict = (
            ckpt.get("model_state_dict")
            or ckpt.get("model_state")
            or ckpt.get("state_dict")
            or ckpt
        )
    else:
        state_dict = ckpt

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if getattr(model, "phase_head", None) is not None:
        last = model.phase_head[-1] if isinstance(model.phase_head, nn.Sequential) else model.phase_head
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    print(f"Loaded checkpoint '{checkpoint_path}' | missing={missing} | unexpected={unexpected}")


def _get_flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


@torch.no_grad()
def _set_flat_params(model: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.copy_(flat[offset : offset + n].view_as(p))
        offset += n


# Complex MCMC Sampling (samples from |psi|^2 = exp(2 * log_amp))

def init_chains(
    n_chains: int,
    cfg: J1J2Config,
    device: torch.device,
    seed: int = 42,
) -> torch.Tensor:
    """Initialize random spin configurations (+1/-1) inside the fixed sz_sector."""
    n_sites = cfg.lx * cfg.ly
    n_up = (n_sites + cfg.sz_sector) // 2
    gen = torch.Generator(device="cpu").manual_seed(seed)

    spins = torch.full((n_chains, n_sites), -1.0, dtype=torch.float32)
    for b in range(n_chains):
        idx = torch.randperm(n_sites, generator=gen)[:n_up]
        spins[b, idx] = 1.0
    return spins.to(device)


@torch.no_grad()
def mcmc_sweep_complex(
    model: nn.Module,
    spins: torch.Tensor,
    cfg: J1J2Config,
    n_sweeps: int = 1,
    nn_swap_prob: float = 0.7,
) -> tuple[torch.Tensor, float]:
    """Sync-free fixed-shape Metropolis-Hastings sweep preserving M_z."""
    device = spins.device
    n_chains, n_sites = spins.shape

    nn_bonds = [(i, j) for i, j, _, is_nn in get_bonds(cfg) if is_nn]
    nn_i = torch.tensor([b[0] for b in nn_bonds], dtype=torch.long, device=device)
    nn_j = torch.tensor([b[1] for b in nn_bonds], dtype=torch.long, device=device)
    n_nn = nn_i.shape[0]

    log_amp, _ = model(spins)
    chain_arange = torch.arange(n_chains, device=device)

    acc_sum = torch.zeros((), dtype=torch.float32, device=device)
    diff_sum = torch.zeros((), dtype=torch.float32, device=device)
    n_proposals = max(1, n_sweeps * n_sites)

    for _ in range(n_proposals):
        use_nn = torch.rand(n_chains, device=device) < nn_swap_prob

        # Nearest-neighbor bond candidates
        b_idx = torch.randint(0, n_nn, (n_chains,), device=device)
        i_nn = nn_i[b_idx]
        j_nn = nn_j[b_idx]

        # Global distinct-pair candidates
        i_gl = torch.randint(0, n_sites, (n_chains,), device=device)
        j_gl = (i_gl + torch.randint(1, n_sites, (n_chains,), device=device)) % n_sites

        site_i = torch.where(use_nn, i_nn, i_gl)
        site_j = torch.where(use_nn, j_nn, j_gl)

        si = spins[chain_arange, site_i]
        sj = spins[chain_arange, site_j]
        is_diff = si != sj

        proposal = spins.clone()
        proposal[chain_arange, site_i] = sj
        proposal[chain_arange, site_j] = si

        log_amp_prop, _ = model(proposal)
        log_acc = 2.0 * (log_amp_prop - log_amp)
        u = torch.rand(n_chains, device=device).clamp_min(1e-12)
        accept = is_diff & (torch.log(u) < log_acc)

        spins = torch.where(accept.unsqueeze(1), proposal, spins)
        log_amp = torch.where(accept, log_amp_prop, log_amp)

        # Accumulate on GPU — zero CPU syncs inside the loop
        acc_sum += accept.sum()
        diff_sum += is_diff.sum()

    # Single sync at the very end
    acc_rate = float((acc_sum / diff_sum.clamp_min(1.0)).item())
    return spins, acc_rate


# Complex Local Energy

@torch.no_grad()
def compute_local_energy_complex(
    model: nn.Module,
    spins: torch.Tensor,
    cfg: J1J2Config,
    chunk_size: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized complex local energy with minimal CPU-MPS syncs."""
    device = spins.device
    bonds = get_bonds(cfg)

    bi = torch.tensor([b[0] for b in bonds], dtype=torch.long, device=device)
    bj = torch.tensor([b[1] for b in bonds], dtype=torch.long, device=device)
    j_diag = torch.tensor([b[2] * cfg.delta for b in bonds], dtype=torch.float32, device=device)
    off_diag = torch.tensor(
        [(-2.0 if (cfg.marshall_sign and b[3]) else 2.0) * b[2] for b in bonds],
        dtype=torch.float32,
        device=device,
    )

    log_amp_0, phase_0 = model(spins)

    # All diagonal Z_i Z_j terms in one matvec (no Python bond loop)
    e_real = (spins[:, bi] * spins[:, bj]) @ j_diag
    e_imag = torch.zeros_like(e_real)

    # Single nonzero call across all (chain, bond) pairs instead of 144 calls
    diff_mask = spins[:, bi] != spins[:, bj]
    all_rows, bond_idx = torch.nonzero(diff_mask, as_tuple=True)
    n_flips = all_rows.numel()

    # Flip and evaluate strictly in chunks (cuts peak MPS memory too)
    for start in range(0, n_flips, chunk_size):
        end = min(start + chunk_size, n_flips)
        rows_c = all_rows[start:end]
        b_c = bond_idx[start:end]
        i_c = bi[b_c]
        j_c = bj[b_c]

        flipped = spins[rows_c].clone()
        ar = torch.arange(end - start, device=device)
        flipped[ar, i_c] = -flipped[ar, i_c]
        flipped[ar, j_c] = -flipped[ar, j_c]

        la_f, ph_f = model(flipped)
        d_la = torch.clamp(la_f - log_amp_0[rows_c], max=15.0)
        d_ph = ph_f - phase_0[rows_c]
        ratio = off_diag[b_c] * torch.exp(d_la)

        c_real = torch.clamp(ratio * torch.cos(d_ph), min=-1e4, max=1e4)
        c_imag = torch.clamp(ratio * torch.sin(d_ph), min=-1e4, max=1e4)
        e_real.index_add_(0, rows_c, c_real)
        e_imag.index_add_(0, rows_c, c_imag)

    return e_real, e_imag



# MinSR-TDVP Velocity & Single RK2 (Heun) Timestep

def _per_sample_jacobian(
    model: nn.Module,
    spins: torch.Tensor,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-sample gradients d(log_amp)/dtheta and d(phase)/dtheta in chunks.
    Returns (O_amp, O_phase), each of shape (n_samples, n_params).
    """
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    param_names = list(params.keys())

    def single_out(p: dict[str, torch.Tensor], s_single: torch.Tensor) -> torch.Tensor:
        la, ph = functional_call(model, (p, buffers), (s_single.unsqueeze(0),))
        return torch.stack([la.squeeze(0), ph.squeeze(0)], dim=0)

    jac_fn = vmap(jacrev(single_out), in_dims=(None, 0))

    o_amp_chunks = []
    o_phase_chunks = []
    with torch.enable_grad():
        for start in range(0, spins.shape[0], chunk_size):
            s_chunk = spins[start : start + chunk_size]
            jac_dict = jac_fn(params, s_chunk)
            flat_list = [jac_dict[k].reshape(s_chunk.shape[0], 2, -1) for k in param_names]
            j_chunk = torch.cat(flat_list, dim=-1)  # (B_chunk, 2, P)
            o_amp_chunks.append(j_chunk[:, 0, :].detach())
            o_phase_chunks.append(j_chunk[:, 1, :].detach())

    return torch.cat(o_amp_chunks, dim=0), torch.cat(o_phase_chunks, dim=0)


def tdvp_velocity(
    model: nn.Module,
    spins: torch.Tensor,
    cfg: J1J2Config,
    diag_shift: float = 1e-3,
    rcond: float = 1e-6,
    chunk_size: int = 8192,
    jac_chunk_size: int = 128,
    precomputed_e: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, float]:
    """
        Real-time TDVP velocity dtheta/dt via the MinSR Gram-matrix identity:
            dtheta/dt = O_tilde^T (O_tilde O_tilde^T + shift * I)^(-1) f
        where O_tilde = [dA; dB] / sqrt(Ns) and f = [+dE_imag; -dE_real] / sqrt(Ns).
    
        Returns (dtheta, energy_mean, energy_err, rel_tdvp_residual).
        """
    n_samples = spins.shape[0]
    inv_sqrt_n = 1.0 / math.sqrt(n_samples)
    
    if precomputed_e is None:
        e_real, e_imag = compute_local_energy_complex(model, spins, cfg, chunk_size=chunk_size)
    else:
        e_real, e_imag = precomputed_e

    e_mean_r = e_real.mean()
    e_mean_i = e_imag.mean()
    e_err_r = e_real.std() * inv_sqrt_n

    de_r = e_real - e_mean_r
    de_i = e_imag - e_mean_i

    o_amp, o_phase = _per_sample_jacobian(model, spins, chunk_size=jac_chunk_size)
    o_amp = o_amp - o_amp.mean(dim=0, keepdim=True)
    o_phase = o_phase - o_phase.mean(dim=0, keepdim=True)

    o_tilde = torch.cat([o_amp, o_phase], dim=0) * inv_sqrt_n  # (2*Ns, P)
    f_vec = torch.cat([de_i, -de_r], dim=0) * inv_sqrt_n       # (2*Ns,)

    # Solve small (2*Ns x 2*Ns) symmetric Gram system on CPU in float64
    t_mat = (o_tilde @ o_tilde.T).detach().cpu().to(torch.float64)
    t_mat = 0.5 * (t_mat + t_mat.T)
    f_cpu = f_vec.detach().cpu().to(torch.float64)

    evals, evecs = torch.linalg.eigh(t_mat)
    evals = evals.clamp(min=0.0)
    shift = max(diag_shift, rcond * float(evals[-1].item()))
    inv_evals = 1.0 / (evals + shift)

    x_cpu = evecs @ (inv_evals * (evecs.T @ f_cpu))

    # Relative projection error ||O_tilde dtheta - f|| / ||f||
    resid = t_mat @ x_cpu - f_cpu
    rel_resid = float(resid.norm().item() / (f_cpu.norm().item() + 1e-12))

    x_dev = x_cpu.to(dtype=o_tilde.dtype).to(device=o_tilde.device)
    dtheta = o_tilde.T @ x_dev

    return dtheta, rel_resid


def tdvp_step(
    model: nn.Module,
    spins: torch.Tensor,
    cfg: J1J2Config,
    dt: float,
    n_sweeps: int = 2,
    n_sweeps_mid: int | None = 1,
    diag_shift: float = 1e-3,
    rcond: float = 1e-6,
    nn_swap_prob: float = 0.7,
    chunk_size: int = 8192,
    jac_chunk_size: int = 128,
    precomputed_e: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, float, float]:
    theta_0 = _get_flat_params(model)

    # reuse energy already computed for (theta_0, spins)
    v1, res1 = tdvp_velocity(
        model, spins, cfg,
        diag_shift=diag_shift, rcond=rcond,
        chunk_size=chunk_size, jac_chunk_size=jac_chunk_size,
        precomputed_e=precomputed_e,
    )

    # Trial Euler step + light mid-step sweep
    _set_flat_params(model, theta_0 + dt * v1)
    mid_sweeps = n_sweeps if n_sweeps_mid is None else n_sweeps_mid
    spins_mid, _ = mcmc_sweep_complex(
        model, spins.clone(), cfg, n_sweeps=mid_sweeps, nn_swap_prob=nn_swap_prob
    )

    # slope at trial point
    v2, res2 = tdvp_velocity(
        model, spins_mid, cfg,
        diag_shift=diag_shift, rcond=rcond,
        chunk_size=chunk_size, jac_chunk_size=jac_chunk_size,
    )

    # Commit RK2 update + full re-equilibration sweep
    _set_flat_params(model, theta_0 + 0.5 * dt * (v1 + v2))
    spins_next, acc_rate = mcmc_sweep_complex(
        model, spins_mid, cfg, n_sweeps=n_sweeps, nn_swap_prob=nn_swap_prob
    )
    return spins_next, acc_rate, 0.5 * (res1 + res2)


# Observables & Full Quench Runners

def mc_corr_and_sq(
    spins: torch.Tensor, cfg: J1J2Config
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute translation-averaged 2D correlation map C(dx, dy) and full 2D
    structure factor S(qx, qy) via 2D FFT (periodic lattice).
    """
    s_np = spins.detach().cpu().numpy().astype(np.float64).reshape(-1, cfg.lx, cfg.ly)
    n_sites = cfg.lx * cfg.ly
    f_q = np.fft.fft2(s_np, axes=(-2, -1))
    sq_map = np.mean(np.abs(f_q) ** 2, axis=0) / n_sites
    corr_map = np.real(np.fft.ifft2(sq_map))
    return corr_map, sq_map


def simulate_tvmc(
    model: nn.Module,
    cfg: J1J2Config,
    dt: float = 0.005,
    n_steps: int = 100,
    n_chains: int = 512,
    burn_in: int = 20,
    n_sweeps: int = 2,
    diag_shift: float = 1e-3,
    rcond: float = 1e-6,
    nn_swap_prob: float = 0.75,
    seed: int = 42,
    chunk_size: int = 4096,
    jac_chunk_size: int = 128,
) -> QuenchResult:
    """
    Matrix-free real-time quench simulation on any 2D periodic lattice (4x4, 6x6, 8x8, ...).
    Records observables at every timestep for animation.
    """
    device = next(model.parameters()).device
    n_frames = n_steps + 1
    hx, hy = cfg.lx // 2, cfg.ly // 2

    times = np.arange(n_frames, dtype=np.float64) * dt
    energies = np.empty(n_frames, dtype=np.float64)
    energy_errs = np.empty(n_frames, dtype=np.float64)
    corr_history = np.empty((n_frames, cfg.lx, cfg.ly), dtype=np.float64)
    sq_history = np.empty((n_frames, cfg.lx, cfg.ly), dtype=np.float64)
    s_neel = np.empty(n_frames, dtype=np.float64)
    s_stripe = np.empty(n_frames, dtype=np.float64)
    tdvp_residuals = np.zeros(n_frames, dtype=np.float64)
    acc_rates = np.zeros(n_frames, dtype=np.float64)

    # Equilibrate MCMC chains at t = 0
    spins = init_chains(n_chains, cfg, device=device, seed=seed)
    spins, acc0 = mcmc_sweep_complex(
        model, spins, cfg, n_sweeps=burn_in, nn_swap_prob=nn_swap_prob
    )
    acc_rates[0] = acc0

    pbar = tqdm(range(n_frames), desc=f"t-VMC {cfg.lx}x{cfg.ly} J2={cfg.J2:.2f}")

    e_real, e_imag = compute_local_energy_complex(model, spins, cfg, chunk_size=chunk_size)

    for step in pbar:
        if step > 0:
            spins, acc_rate, rel_res = tdvp_step(
                model, spins, cfg,
                dt=dt, n_sweeps=n_sweeps, 
                n_sweeps_mid=1,
                diag_shift=diag_shift, 
                nn_swap_prob=nn_swap_prob,
                chunk_size=chunk_size, 
                rcond=rcond,
                jac_chunk_size=jac_chunk_size,
                precomputed_e=(e_real, e_imag),
            )
            e_real, e_imag = compute_local_energy_complex(model, spins, cfg, chunk_size=chunk_size)
            tdvp_residuals[step] = rel_res
            acc_rates[step] = acc_rate

        energies[step] = float(e_real.mean().item())
        energy_errs[step] = float((e_real.std() / math.sqrt(n_chains)).item())

        corr_map, sq_map = mc_corr_and_sq(spins, cfg)
        corr_history[step] = corr_map
        sq_history[step] = sq_map
        s_neel[step] = sq_map[hx, hy]
        s_stripe[step] = 0.5 * (sq_map[hx, 0] + sq_map[0, hy])

        pbar.set_postfix(
            t=f"{times[step]:.3f}",
            E_N=f"{energies[step] / (cfg.lx * cfg.ly):.4f}",
            S_pi=f"{s_neel[step]:.2f}",
            res=f"{tdvp_residuals[step]:.2f}",
        )
        if device.type == "mps" and step > 0 and step % 10 == 0:
            torch.mps.empty_cache()

    return QuenchResult(
        times=times,
        energies=energies,
        energy_errs=energy_errs,
        corr_history=corr_history,
        sq_history=sq_history,
        s_neel=s_neel,
        s_stripe=s_stripe,
        tdvp_residuals=tdvp_residuals,
        acc_rates=acc_rates,
    )


def simulate_exact_quench(
    H: spmatrix,
    psi0: np.ndarray,
    states: np.ndarray,
    cfg: J1J2Config,
    dt: float = 0.005,
    n_steps: int = 100,
) -> QuenchResult:
    """
    Exact sparse-matrix real-time quench (4x4 validation benchmark for t-VMC).
    """
    psi = np.asarray(psi0, dtype=np.complex128)
    psi = psi / np.linalg.norm(psi)

    n_frames = n_steps + 1
    n_sites = cfg.lx * cfg.ly
    hx, hy = cfg.lx // 2, cfg.ly // 2

    # Precompute |F(q)|^2 / N for every basis state once
    dtype = states.dtype
    shifts = np.arange(n_sites, dtype=dtype)
    spin_grids = np.where(
        ((states[:, None] >> shifts[None, :]) & 1) != 0, 1.0, -1.0
    ).reshape(-1, cfg.lx, cfg.ly)
    sq_basis = (np.abs(np.fft.fft2(spin_grids, axes=(-2, -1))) ** 2) / n_sites

    times = np.arange(n_frames, dtype=np.float64) * dt
    energies = np.empty(n_frames, dtype=np.float64)
    corr_history = np.empty((n_frames, cfg.lx, cfg.ly), dtype=np.float64)
    sq_history = np.empty((n_frames, cfg.lx, cfg.ly), dtype=np.float64)
    s_neel = np.empty(n_frames, dtype=np.float64)
    s_stripe = np.empty(n_frames, dtype=np.float64)

    for step in range(n_frames):
        if step > 0:
            psi = expm_multiply((-1j * dt) * H, psi)

        probs = np.abs(psi) ** 2
        energies[step] = float(np.real(np.vdot(psi, H @ psi)))
        sq_map = np.tensordot(probs, sq_basis, axes=(0, 0))
        sq_history[step] = sq_map
        corr_history[step] = np.real(np.fft.ifft2(sq_map))
        s_neel[step] = sq_map[hx, hy]
        s_stripe[step] = 0.5 * (sq_map[hx, 0] + sq_map[0, hy])

    return QuenchResult(
        times=times,
        energies=energies,
        energy_errs=np.zeros(n_frames, dtype=np.float64),
        corr_history=corr_history,
        sq_history=sq_history,
        s_neel=s_neel,
        s_stripe=s_stripe,
        tdvp_residuals=np.zeros(n_frames, dtype=np.float64),
        acc_rates=np.ones(n_frames, dtype=np.float64),
    )