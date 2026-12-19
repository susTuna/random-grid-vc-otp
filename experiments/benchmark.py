"""Reproducible benchmarks for Random-Grid, Naor-Shamir, and Yang ProbVSS OTP protection."""

import csv
from pathlib import Path
import secrets
import statistics
import time

from src.metrics import black_ratio, relative_contrast, shannon_entropy, ssim_index
from src.otp import generate_totp, recognize_otp_digits, render_otp_image
from src.vc import (
    naor_shamir_2of2,
    rg_alg1,
    rg_alg2,
    rg_alg3,
    shift_share,
    stack_or,
    stack_xor,
    yang_prob_2of2,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

CONFIGS = [
    ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 1),
    ("RG-Alg1 (OR)", rg_alg1, stack_or, 1),
    ("RG-Alg2 (OR)", rg_alg2, stack_or, 1),
    ("RG-Alg3 (OR)", rg_alg3, stack_or, 1),
    ("Yang-ProbVSS (OR)", yang_prob_2of2, stack_or, 1),
    ("Naor-Shamir (OR)", naor_shamir_2of2, stack_or, 4),
]


def _make_totp_samples(count: int = 30) -> list[tuple[str, object]]:
    secret_key = secrets.token_bytes(20)
    samples = []
    for i in range(count):
        code = generate_totp(secret_key, timestamp=1_700_000_000 + i * 30)
        samples.append((code, render_otp_image(code)))
    return samples


def run_scheme_comparison(samples: list[tuple[str, object]]) -> None:
    rows = []
    for name, gen_fn, stack_fn, expansion in CONFIGS:
        densities, entropies, s1_ssims, s1_digit_hits = [], [], [], []
        alphas, stacked_ssims, otp_hits, times_ms = [], [], [], []

        # Warmup
        _ = gen_fn(samples[0][1], block_size=1)

        for code, secret in samples:
            t0 = time.perf_counter()
            s1, s2 = gen_fn(secret, block_size=1)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)

            densities.append(black_ratio(s1))
            entropies.append(shannon_entropy(s1))
            s1_ssims.append(ssim_index(secret, s1))
            guess_s1 = recognize_otp_digits(s1)
            s1_digit_hits.append(sum(a == b for a, b in zip(guess_s1, code)) / 6.0)

            stacked = stack_fn(s1, s2)
            alphas.append(relative_contrast(secret, stacked))
            stacked_ssims.append(ssim_index(secret, stacked))
            otp_hits.append(1.0 if recognize_otp_digits(stacked) == code else 0.0)

        row = {
            "scheme": name,
            "expansion": expansion,
            "s1_density_mean": statistics.mean(densities),
            "s1_entropy_mean": statistics.mean(entropies),
            "s1_ssim_mean": statistics.mean(s1_ssims),
            "s1_digit_acc": statistics.mean(s1_digit_hits),
            "alpha_mean": statistics.mean(alphas),
            "alpha_std": statistics.stdev(alphas),
            "stacked_ssim_mean": statistics.mean(stacked_ssims),
            "stacked_ssim_std": statistics.stdev(stacked_ssims),
            "stacked_otp_acc": statistics.mean(otp_hits),
            "gen_ms_mean": statistics.mean(times_ms),
            "gen_ms_std": statistics.stdev(times_ms),
        }
        rows.append(row)
        print(
            f"{name:18s} | exp={expansion}x | H={row['s1_entropy_mean']:.4f} | "
            f"s1_SSIM={row['s1_ssim_mean']:+.4f} | alpha={row['alpha_mean']:.4f} | "
            f"SSIM={row['stacked_ssim_mean']:.4f} | OTP_acc={row['stacked_otp_acc']*100:.1f}% | "
            f"t={row['gen_ms_mean']:.2f}ms"
        )

    out_path = RESULTS_DIR / "scheme_comparison.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_misalignment_study(samples: list[tuple[str, object]]) -> None:
    block_sizes = [1, 2, 4, 8]
    shifts = [0, 1, 2, 3, 4]
    rows = []

    for mode_name, stack_fn in [("RG-Alg1 (OR)", stack_or), ("RG-Alg1 (XOR)", stack_xor)]:
        for b in block_sizes:
            for dx in shifts:
                alphas, ssims, otp_hits = [], [], []
                for code, secret in samples:
                    s1, s2 = rg_alg1(secret, block_size=b)
                    stacked = stack_fn(s1, shift_share(s2, dx=dx, dy=0))
                    alphas.append(relative_contrast(secret, stacked))
                    ssims.append(ssim_index(secret, stacked))
                    otp_hits.append(1.0 if recognize_otp_digits(stacked) == code else 0.0)
                row = {
                    "mode": mode_name,
                    "block_size": b,
                    "shift_px": dx,
                    "alpha_mean": statistics.mean(alphas),
                    "alpha_std": statistics.stdev(alphas),
                    "ssim_mean": statistics.mean(ssims),
                    "otp_acc": statistics.mean(otp_hits),
                }
                rows.append(row)
                print(
                    f"[{mode_name:13s} b={b} dx={dx}px] "
                    f"alpha={row['alpha_mean']:.4f} | SSIM={row['ssim_mean']:.4f} | "
                    f"OTP_acc={row['otp_acc']*100:.1f}%"
                )

    out_path = RESULTS_DIR / "misalignment.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    samples = _make_totp_samples(30)
    run_scheme_comparison(samples)
    print("---")
    run_misalignment_study(samples)
