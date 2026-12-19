"""Generate IEEE-ready visual demo and quantitative plots for Paper 2."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.otp import render_otp_image
from src.vc import rg_alg1, rg_alg3, stack_or, stack_xor

RESULTS_DIR = Path(__file__).resolve().parent / "results"
FIG_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"

# Okabe-Ito colorblind-safe palette
COLORS = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#56B4E9"]
MARKERS = ["o", "s", "^", "D"]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.8,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
)


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_visual_demo() -> None:
    secret = render_otp_image("287082")
    s1, s2 = rg_alg1(secret, block_size=1)
    or_rec = stack_or(s1, s2)
    xor_rec = stack_xor(s1, s2)
    s1_a3, s2_a3 = rg_alg3(secret, block_size=1)
    a3_rec = stack_or(s1_a3, s2_a3)

    panels = [
        ("(a) Plaintext TOTP (287082)", secret),
        ("(b) Share 1 (Public Screen)", s1),
        ("(c) Share 2 (User Device)", s2),
        ("(d) RG-Alg1 OR-Stack", or_rec),
        ("(e) RG-Alg1 XOR-Stack", xor_rec),
        ("(f) RG-Alg3 OR-Stack", a3_rec),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 2.7), constrained_layout=True)
    for ax, (title, img) in zip(axes.flat, panels):
        ax.imshow(1 - img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(FIG_DIR / "fig_visual_demo.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_visual_demo.png", dpi=300)
    plt.close(fig)


def plot_scheme_comparison() -> None:
    rows = _read_csv(RESULTS_DIR / "scheme_comparison.csv")
    short_map = {
        "RG-Alg1 (XOR)": "RG-Alg1\n(XOR)",
        "RG-Alg1 (OR)": "RG-Alg1\n(OR)",
        "RG-Alg2 (OR)": "RG-Alg2\n(OR)",
        "RG-Alg3 (OR)": "RG-Alg3\n(OR)",
        "Yang-ProbVSS (OR)": "ProbVSS\n(OR)",
        "Naor-Shamir (OR)": "NS (2,2)\n(OR)",
    }
    names = [short_map.get(r["scheme"], r["scheme"]) for r in rows]
    alphas = [float(r["alpha_mean"]) for r in rows]
    ssims = [float(r["stacked_ssim_mean"]) for r in rows]
    exps = [int(r["expansion"]) for r in rows]

    x = np.arange(len(rows))
    width = 0.36
    fig, ax = plt.subplots(figsize=(3.65, 2.5), constrained_layout=True)

    b1 = ax.bar(
        x - width / 2,
        alphas,
        width,
        label=r"Relative Contrast ($\alpha$)",
        color="#0072B2",
        edgecolor="black",
        linewidth=0.4,
    )
    b2 = ax.bar(
        x + width / 2,
        ssims,
        width,
        label="Stacked SSIM",
        color="#009E73",
        edgecolor="black",
        linewidth=0.4,
    )
    for bar, val in zip(b1, alphas):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.3,
        )
    for bar, exp in zip(b2, exps):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{exp}x",
            ha="center",
            va="bottom",
            fontsize=6.0,
            color="#333333",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.4)
    ax.set_ylabel("Score (Higher is Better)")
    ax.set_ylim(0, 1.18)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, loc="upper right")
    fig.savefig(FIG_DIR / "fig_scheme_comparison.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_scheme_comparison.png", dpi=300)
    plt.close(fig)


def plot_misalignment() -> None:
    rows = _read_csv(RESULTS_DIR / "misalignment.csv")
    or_rows = [r for r in rows if r["mode"] == "RG-Alg1 (OR)"]
    shifts = [0, 1, 2, 3, 4]
    block_sizes = [1, 2, 4, 8]

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), constrained_layout=True)
    for idx, b in enumerate(block_sizes):
        sub = [r for r in or_rows if int(r["block_size"]) == b]
        alphas = [float(next(r["alpha_mean"] for r in sub if int(r["shift_px"]) == d)) for d in shifts]
        accs = [float(next(r["otp_acc"] for r in sub if int(r["shift_px"]) == d)) * 100.0 for d in shifts]

        kw = dict(
            label=f"Block b={b}x{b}",
            color=COLORS[idx],
            marker=MARKERS[idx],
            linewidth=1.4,
            markersize=4.5,
        )
        axes[0].plot(shifts, alphas, **kw)
        axes[1].plot(shifts, accs, **kw)

    axes[0].set_title("(a) Stacked Contrast vs. Alignment Shift")
    axes[0].set_xlabel("Horizontal Shift (pixels)")
    axes[0].set_ylabel(r"Relative Contrast ($\alpha$)")
    axes[0].set_xticks(shifts)
    axes[0].set_ylim(-0.04, 0.56)
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].set_title("(b) 6-Digit OTP Recognition vs. Shift")
    axes[1].set_xlabel("Horizontal Shift (pixels)")
    axes[1].set_ylabel("Exact 6-Digit Accuracy (%)")
    axes[1].set_xticks(shifts)
    axes[1].set_ylim(-5, 108)
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(frameon=True, loc="lower left")

    fig.savefig(FIG_DIR / "fig_misalignment.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_misalignment.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_visual_demo()
    plot_scheme_comparison()
    plot_misalignment()
    print("Generated Paper 2 figures in", FIG_DIR)
