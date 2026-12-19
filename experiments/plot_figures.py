"""Generate IEEE-ready visual demo and quantitative Round-1 plots for Paper 2."""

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
MARKERS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.3,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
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
        ("(a) Plaintext Challenge (287082)", secret),
        ("(b) Share 1 (Channel 1)", s1),
        ("(c) Share 2 (Channel 2)", s2),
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
    nonoracle = [float(r["nonoracle_otp_acc"]) for r in rows]
    exps = [int(r["expansion"]) for r in rows]

    x = np.arange(len(rows))
    width = 0.27
    fig, ax = plt.subplots(figsize=(3.65, 2.75), constrained_layout=True)

    b1 = ax.bar(
        x - width,
        alphas,
        width,
        label=r"Contrast ($\alpha$)",
        color="#0072B2",
        edgecolor="black",
        linewidth=0.4,
    )
    b2 = ax.bar(
        x,
        ssims,
        width,
        label="Stacked SSIM",
        color="#009E73",
        edgecolor="black",
        linewidth=0.4,
    )
    b3 = ax.bar(
        x + width,
        nonoracle,
        width,
        label="Non-Oracle Acc.",
        color="#E69F00",
        edgecolor="black",
        linewidth=0.4,
    )
    for bar, val in zip(b1, alphas):
        ax.text(
            bar.get_x() + bar.get_width() / 2 - 0.02,
            val + 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.0,
        )
    for bar, exp in zip(b2, exps):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{exp}x",
            ha="center",
            va="bottom",
            fontsize=5.0,
            color="#333333",
        )
    for bar, val in zip(b3, nonoracle):
        ax.text(
            bar.get_x() + bar.get_width() / 2 + 0.03,
            val + 0.02,
            f"{val*100:.0f}%",
            ha="center",
            va="bottom",
            fontsize=5.0,
            color="#7A4B00",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6.4)
    ax.set_ylabel("Normalized Score (0 to 1)")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(
        frameon=True,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=6.0,
        handlelength=1.2,
        columnspacing=0.8,
    )
    fig.savefig(FIG_DIR / "fig_scheme_comparison.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_scheme_comparison.png", dpi=300)
    plt.close(fig)


def plot_misalignment() -> None:
    rows = _read_csv(RESULTS_DIR / "misalignment.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)

    # Panel (a): Equal-Area 16x (240x720 px) 1D horizontal shift contrast comparison across schemes
    ax0 = axes[0]
    shifts = [0, 1, 2, 3, 4]
    area16_schemes = [
        ("RG-Alg1 (XOR)", "RG-Alg1 (XOR, b=4)"),
        ("RG-Alg1 (OR)", "RG-Alg1 (OR, b=4)"),
        ("Yang-ProbVSS (OR)", "ProbVSS (OR, b=4)"),
        ("RG-Alg3 (OR)", "RG-Alg3 (OR, b=4)"),
        ("RG-Alg2 (OR)", "RG-Alg2 (OR, b=4)"),
        ("Naor-Shamir (OR)", "Naor-Shamir (b_blk=2)"),
    ]
    for idx, (mode, label) in enumerate(area16_schemes):
        sub = [
            r for r in rows
            if r["mode"] == mode and int(r["area_factor"]) == 16 and r["perturb_type"] == "1D_shift"
        ]
        vals = [float(next(r["alpha_mean"] for r in sub if int(r["dx_px"]) == d)) for d in shifts]
        ax0.plot(
            shifts,
            vals,
            label=label,
            color=COLORS[idx],
            marker=MARKERS[idx],
            linewidth=1.2,
            markersize=3.8,
        )
    ax0.set_title(r"(a) Equal-Area 16$\times$ Contrast vs. $\Delta x$")
    ax0.set_xlabel(r"Horizontal Shift $\Delta x$ (px)")
    ax0.set_ylabel(r"Relative Contrast ($\alpha$)")
    ax0.set_xticks(shifts)
    ax0.set_ylim(-0.10, 1.08)
    ax0.grid(True, linestyle=":", alpha=0.5)
    ax0.legend(frameon=True, loc="upper right", fontsize=5.8)

    # Panel (b): RG-Alg1 (OR) ZNCC (solid) vs. Non-Oracle Thresholded (dashed) across b in {2, 4, 8}
    ax1 = axes[1]
    for idx, (b, area) in enumerate([(2, 4), (4, 16), (8, 64)]):
        sub = [
            r for r in rows
            if r["mode"] == "RG-Alg1 (OR)" and int(r["block_size"]) == b and r["perturb_type"] == "1D_shift"
        ]
        sub_shifts = sorted(int(r["dx_px"]) for r in sub)
        zncc = [float(next(r["zncc_otp_acc"] for r in sub if int(r["dx_px"]) == d)) * 100.0 for d in sub_shifts]
        nonor = [float(next(r["nonoracle_otp_acc"] for r in sub if int(r["dx_px"]) == d)) * 100.0 for d in sub_shifts]
        ax1.plot(
            sub_shifts,
            zncc,
            label=f"b={b} ZNCC",
            color=COLORS[idx],
            marker=MARKERS[idx],
            linewidth=1.3,
            markersize=3.8,
        )
        ax1.plot(
            sub_shifts,
            nonor,
            label=f"b={b} Non-Oracle",
            color=COLORS[idx],
            marker=MARKERS[idx],
            linestyle="--",
            linewidth=1.1,
            markersize=3.4,
            alpha=0.85,
        )
    ax1.set_title(r"(b) ZNCC vs. Non-Oracle (RG-Alg1 OR)")
    ax1.set_xlabel(r"Horizontal Shift $\Delta x$ (px)")
    ax1.set_ylabel("6-Digit OTP Accuracy (%)")
    ax1.set_xticks(shifts)
    ax1.set_ylim(-5, 108)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(frameon=True, loc="lower left", fontsize=5.6, ncol=2)

    # Panel (c): 2D diagonal (dx=dy) & rotation sensitivity at 16x area
    ax2 = axes[2]
    diag_sub = [
        r for r in rows
        if r["mode"] == "RG-Alg1 (OR)" and int(r["block_size"]) == 4 and r["perturb_type"] == "2D_diag"
    ]
    diag_d = [0] + [int(r["dx_px"]) for r in diag_sub]
    base16_zncc = float(next(
        r["zncc_otp_acc"] for r in rows
        if r["mode"] == "RG-Alg1 (OR)" and int(r["block_size"]) == 4 and r["perturb_type"] == "1D_shift" and int(r["dx_px"]) == 0
    )) * 100.0
    base16_nonor = float(next(
        r["nonoracle_otp_acc"] for r in rows
        if r["mode"] == "RG-Alg1 (OR)" and int(r["block_size"]) == 4 and r["perturb_type"] == "1D_shift" and int(r["dx_px"]) == 0
    )) * 100.0
    diag_zncc = [base16_zncc] + [float(r["zncc_otp_acc"]) * 100.0 for r in diag_sub]
    diag_nonor = [base16_nonor] + [float(r["nonoracle_otp_acc"]) * 100.0 for r in diag_sub]

    ax2.plot(diag_d, diag_zncc, label=r"2D ($\Delta x=\Delta y$) ZNCC", color=COLORS[0], marker="o", linewidth=1.3, markersize=3.8)
    ax2.plot(diag_d, diag_nonor, label=r"2D ($\Delta x=\Delta y$) Non-Oracle", color=COLORS[0], marker="o", linestyle="--", linewidth=1.1, markersize=3.4)

    # Overlay rotation on twin x-axis? Better: inset-style secondary axis on top for angle_deg
    ax2_top = ax2.twiny()
    rot_sub = [
        r for r in rows
        if r["mode"] == "RG-Alg1 (OR)" and int(r["block_size"]) == 4 and r["perturb_type"] == "rotation"
    ]
    angs = [0.0] + [float(r["angle_deg"]) for r in rot_sub]
    rot_zncc = [base16_zncc] + [float(r["zncc_otp_acc"]) * 100.0 for r in rot_sub]
    rot_nonor = [base16_nonor] + [float(r["nonoracle_otp_acc"]) * 100.0 for r in rot_sub]
    ax2_top.plot(angs, rot_zncc, label=r"Rot. $\theta^\circ$ ZNCC", color=COLORS[3], marker="D", linewidth=1.3, markersize=3.8)
    ax2_top.plot(angs, rot_nonor, label=r"Rot. $\theta^\circ$ Non-Oracle", color=COLORS[3], marker="D", linestyle="--", linewidth=1.1, markersize=3.2, alpha=0.85)
    ax2_top.set_xlabel(r"In-Plane Rotation $\theta$ (deg)", color=COLORS[3], fontsize=7.5)
    ax2_top.tick_params(axis="x", colors=COLORS[3], labelsize=7.0)
    ax2_top.set_xlim(-0.2, 3.2)

    ax2.set_title(r"(c) 2D & Rotation Collapse ($b=4$)")
    ax2.set_xlabel(r"2D Shift $\Delta x = \Delta y$ (px)")
    ax2.set_xticks(shifts)
    ax2.set_ylim(-5, 108)
    ax2.grid(True, linestyle=":", alpha=0.5)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_top.get_legend_handles_labels()
    ax2.legend(
        lines1 + lines2,
        labels1 + labels2,
        frameon=True,
        loc="center right",
        bbox_to_anchor=(0.98, 0.56),
        fontsize=5.4,
    )

    fig.savefig(FIG_DIR / "fig_misalignment.pdf", dpi=300)
    fig.savefig(FIG_DIR / "fig_misalignment.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_visual_demo()
    plot_scheme_comparison()
    plot_misalignment()
    print("Generated Round-1 figures in", FIG_DIR)
