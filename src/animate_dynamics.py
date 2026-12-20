import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from IPython.display import HTML


def upsample_sq_periodic(corr_map: np.ndarray, out_size: int = 64) -> np.ndarray:
    """
    Exact periodic trigonometric interpolation of S(qx, qy) on [0, 2*pi)^2
    so the Neel peak (pi, pi) sits dead center and renders smoothly.
    """
    lx, ly = corr_map.shape
    hx, hy = lx // 2, ly // 2

    pad_x = np.zeros((out_size, ly), dtype=np.float64)
    pad_x[:hx, :] = corr_map[:hx, :]
    pad_x[out_size - hx + 1 :, :] = corr_map[hx + 1 :, :]
    pad_x[hx, :] = 0.5 * corr_map[hx, :]
    pad_x[out_size - hx, :] = 0.5 * corr_map[hx, :]

    pad_xy = np.zeros((out_size, out_size), dtype=np.float64)
    pad_xy[:, :hy] = pad_x[:, :hy]
    pad_xy[:, out_size - hy + 1 :] = pad_x[:, hy + 1 :]
    pad_xy[:, hy] = 0.5 * pad_x[:, hy]
    pad_xy[:, out_size - hy] = 0.5 * pad_x[:, hy]

    return np.real(np.fft.fft2(pad_xy))


def _symmetric_corr_grid(corr_map: np.ndarray) -> np.ndarray:
    """Shift (0, 0) to center and wrap one periodic edge for symmetric [-L/2, +L/2] display."""
    centered = np.fft.fftshift(corr_map)
    return np.pad(centered, ((0, 1), (0, 1)), mode="wrap")


def animate_quench(
    dyn,
    max_frame: int | None = None,
    fps: int = 20,
    save_path: str | None = None,
):
    n_frames = len(dyn.times) if max_frame is None else min(max_frame, len(dyn.times))
    lx, ly = dyn.corr_history.shape[1:]
    hx, hy = lx // 2, ly // 2

    # Precompute smooth momentum maps and fixed color range so colors never flicker
    sq_frames = np.array([upsample_sq_periodic(dyn.corr_history[f]) for f in range(n_frames)])
    sq_vmax = float(np.percentile(sq_frames, 99.5))

    # Build node coordinates for symmetric [-hx..hx, -hy..hy] grid
    dx_vals = np.arange(-hx, hx + 1)
    dy_vals = np.arange(-hy, hy + 1)
    DX, DY = np.meshgrid(dx_vals, dy_vals, indexing="ij")
    pts_x, pts_y = DX.ravel(), DY.ravel()

    plt.style.use("dark_background")
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.05, 1.1, 1.15]}
    )
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#0d1117")

    # --- Panel 1: Glowing circular spin-correlation lattice ---
    for x in dx_vals:
        ax1.plot([x, x], [-hy, hy], color="#30363d", lw=1.0, zorder=1)
    for y in dy_vals:
        ax1.plot([-hx, hx], [y, y], color="#30363d", lw=1.0, zorder=1)

    c0 = _symmetric_corr_grid(dyn.corr_history[0]).ravel()
    scat = ax1.scatter(
        pts_x, pts_y,
        c=c0, cmap="RdBu_r", vmin=-0.85, vmax=0.85,
        s=70 + 620 * np.abs(c0),
        edgecolors="#e6edf3", linewidths=0.7, zorder=3,
    )
    # Gold ring highlighting the origin (0, 0)
    ax1.scatter([0], [0], s=820, facecolors="none", edgecolors="#f2cc60", linewidths=2.0, zorder=4)
    ax1.set(
        title=r"Spin Correlations $C(\Delta x, \Delta y, t)$",
        xlabel=r"$\Delta x$", ylabel=r"$\Delta y$",
        xlim=(-hx - 0.65, hx + 0.65), ylim=(-hy - 0.65, hy + 0.65),
        xticks=dx_vals, yticks=dy_vals, aspect="equal",
    )
    for spine in ax1.spines.values():
        spine.set_visible(False)

    # --- Panel 2: Smooth 2D structure factor S(qx, qy, t) ---
    im = ax2.imshow(
        sq_frames[0].T,
        origin="lower",
        extent=[0, 2 * np.pi, 0, 2 * np.pi],
        cmap="magma",
        vmin=0.0,
        vmax=sq_vmax,
        interpolation="bilinear",
    )
    ticks = [0, np.pi, 2 * np.pi]
    tick_labels = ["0", r"$\pi$", r"$2\pi$"]
    ax2.set(
        title=r"Structure Factor $S(q_x, q_y, t)$",
        xlabel=r"$q_x$", ylabel=r"$q_y$",
        xticks=ticks, xticklabels=tick_labels,
        yticks=ticks, yticklabels=tick_labels,
    )
    ax2.scatter([np.pi], [np.pi], marker="+", s=90, color="#79c0ff", lw=1.5, label=r"$(\pi,\pi)$")
    ax2.scatter([np.pi, 0.0], [0.0, np.pi], marker="x", s=60, color="#7ee787", lw=1.5)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # --- Panel 3: Live order-parameter traces ---
    t_all = dyn.times[:n_frames]
    ax3.plot(t_all, dyn.s_neel[:n_frames], color="#ff7b72", alpha=0.25, lw=1.5)
    ax3.plot(t_all, dyn.s_stripe[:n_frames], color="#79c0ff", alpha=0.25, lw=1.5)
    line_neel, = ax3.plot([], [], color="#ff7b72", lw=2.3, label=r"Néel $S(\pi, \pi)$")
    line_stripe, = ax3.plot([], [], color="#79c0ff", lw=2.3, label=r"Stripe $S(\pi, 0)$")
    dot_neel, = ax3.plot([], [], "o", color="#ff7b72", ms=6)
    dot_stripe, = ax3.plot([], [], "o", color="#79c0ff", ms=6)
    cursor = ax3.axvline(t_all[0], color="#f2cc60", ls="--", lw=1.0, alpha=0.7)

    y_max = max(float(dyn.s_neel[:n_frames].max()), float(dyn.s_stripe[:n_frames].max())) * 1.12
    ax3.set(
        title="Order Parameters vs. Time",
        xlabel="Time t", ylabel="S(q)",
        xlim=(t_all[0], t_all[-1]), ylim=(0, y_max),
    )
    ax3.grid(color="#21262d", lw=0.8)
    ax3.legend(frameon=False, loc="upper right")

    suptitle = fig.suptitle("", fontsize=13, color="#e6edf3", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    def update(frame: int):
        c_vals = _symmetric_corr_grid(dyn.corr_history[frame]).ravel()
        scat.set_array(c_vals)
        scat.set_sizes(70 + 620 * np.abs(c_vals))

        im.set_data(sq_frames[frame].T)

        t_slice = t_all[: frame + 1]
        line_neel.set_data(t_slice, dyn.s_neel[: frame + 1])
        line_stripe.set_data(t_slice, dyn.s_stripe[: frame + 1])
        dot_neel.set_data([t_all[frame]], [dyn.s_neel[frame]])
        dot_stripe.set_data([t_all[frame]], [dyn.s_stripe[frame]])
        cursor.set_xdata([t_all[frame], t_all[frame]])

        e_per_site = dyn.energies[frame] / (lx * ly)
        suptitle.set_text(
            f"{lx}x{ly} Quantum Quench   |   t = {t_all[frame]:.3f}   |   "
            f"E/N = {e_per_site:.4f}   |   S(π,π) = {dyn.s_neel[frame]:.2f}"
        )
        return scat, im, line_neel, line_stripe, dot_neel, dot_stripe, cursor, suptitle

    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False)

    if save_path is not None:
        if save_path.endswith(".gif"):
            anim.save(save_path, writer=PillowWriter(fps=fps), dpi=130)
        else:
            anim.save(save_path, fps=fps, dpi=150)  # requires ffmpeg for .mp4
        print(f"Saved animation to {save_path}")

    plt.close(fig)  # prevent duplicate static frame in Jupyter
    return anim