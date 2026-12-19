"""Reproducible Round-1 benchmarks for Random-Grid, Naor-Shamir, and Yang ProbVSS OTP protection."""

from collections import Counter
import csv
import hashlib
from pathlib import Path
import statistics
import time
import numpy as np

from src.metrics import (
    black_ratio,
    clopper_pearson_ci,
    relative_contrast,
    shannon_entropy,
    ssim_index,
    wcag_luminance_ratio,
)
from src.otp import (
    generate_totp,
    recognize_otp_threshold_nonoracle,
    recognize_otp_with_margins,
    render_otp_image,
)
from src.vc import (
    _random_bits,
    _random_indices,
    naor_shamir_2of2,
    rg_alg1,
    rg_alg2,
    rg_alg3,
    rotate_share,
    shift_share,
    stack_or,
    stack_xor,
    yang_prob_2of2,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
NUM_SAMPLES = 200
TOTP_SEED = hashlib.sha256(b"itb-rf6238-visual-crypto-eval-v1").digest()[:20]

SCHEMES = [
    ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 1),
    ("RG-Alg1 (OR)", rg_alg1, stack_or, 1),
    ("RG-Alg2 (OR)", rg_alg2, stack_or, 1),
    ("RG-Alg3 (OR)", rg_alg3, stack_or, 1),
    ("Yang-ProbVSS (OR)", yang_prob_2of2, stack_or, 1),
    ("Naor-Shamir (OR)", naor_shamir_2of2, stack_or, 4),
]

ALL_OR_GENERATORS = [
    ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 1),
    ("RG-Alg1 (OR)", rg_alg1, stack_or, 1),
    ("RG-Alg2 (OR)", rg_alg2, stack_or, 1),
    ("RG-Alg3 (OR)", rg_alg3, stack_or, 1),
    ("Yang-ProbVSS (OR)", yang_prob_2of2, stack_or, 1),
    ("Naor-Shamir (OR)", naor_shamir_2of2, stack_or, 4),
]


def _make_totp_samples(count: int = NUM_SAMPLES) -> list[tuple[str, np.ndarray]]:
    samples = []
    digit_counts: Counter[str] = Counter()
    for i in range(count):
        code = generate_totp(TOTP_SEED, timestamp=1_700_000_000 + i * 30)
        digit_counts.update(code)
        samples.append((code, render_otp_image(code)))
    counts_str = ", ".join(f"{d}:{digit_counts[d]}" for d in "0123456789")
    print(f"Generated {count} TOTP samples ({count * 6} digits); digit counts = {{{counts_str}}}")
    return samples


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_scheme_comparison(samples: list[tuple[str, np.ndarray]]) -> None:
    """Audit both S1 and S2 secrecy, reconstruction quality, ZNCC margins, and non-oracle accuracy."""
    rows = []
    total_codes = len(samples)
    total_digits = total_codes * 6

    for name, gen_fn, stack_fn, expansion in SCHEMES:
        s1_dens, s1_ent, s1_ssims = [], [], []
        s2_dens, s2_ent, s2_ssims = [], [], []
        s1_digit_hits = 0
        s2_digit_hits = 0
        alphas, wcag_ratios, stacked_ssims = [], [], []
        zncc_otp_hits = 0
        nonoracle_otp_hits = 0
        all_margins: list[float] = []
        confusions: Counter[tuple[str, str]] = Counter()

        for code, secret in samples:
            s1, s2 = gen_fn(secret, block_size=1)

            s1_dens.append(black_ratio(s1))
            s1_ent.append(shannon_entropy(s1))
            s1_ssims.append(ssim_index(secret, s1))
            g1, _ = recognize_otp_with_margins(s1)
            s1_digit_hits += sum(a == b for a, b in zip(g1, code))

            s2_dens.append(black_ratio(s2))
            s2_ent.append(shannon_entropy(s2))
            s2_ssims.append(ssim_index(secret, s2))
            g2, _ = recognize_otp_with_margins(s2)
            s2_digit_hits += sum(a == b for a, b in zip(g2, code))

            stacked = stack_fn(s1, s2)
            alphas.append(relative_contrast(secret, stacked))
            wcag_ratios.append(wcag_luminance_ratio(secret, stacked))
            stacked_ssims.append(ssim_index(secret, stacked))

            pred_zncc, margins = recognize_otp_with_margins(stacked)
            all_margins.extend(margins)
            if pred_zncc == code:
                zncc_otp_hits += 1
            else:
                for true_d, pred_d in zip(code, pred_zncc):
                    if true_d != pred_d:
                        confusions[(true_d, pred_d)] += 1

            pred_nonoracle = recognize_otp_threshold_nonoracle(stacked)
            if pred_nonoracle == code:
                nonoracle_otp_hits += 1

        s1_acc_ci = clopper_pearson_ci(s1_digit_hits, total_digits)
        s2_acc_ci = clopper_pearson_ci(s2_digit_hits, total_digits)
        zncc_ci = clopper_pearson_ci(zncc_otp_hits, total_codes)
        nonoracle_ci = clopper_pearson_ci(nonoracle_otp_hits, total_codes)
        top_conf = "; ".join(f"{t}->{p}:{c}" for (t, p), c in confusions.most_common(5)) or "none"

        row = {
            "scheme": name,
            "expansion": expansion,
            "n_samples": total_codes,
            "s1_density_mean": statistics.mean(s1_dens),
            "s1_density_std": statistics.stdev(s1_dens),
            "s1_entropy_mean": statistics.mean(s1_ent),
            "s1_entropy_std": statistics.stdev(s1_ent),
            "s1_ssim_mean": statistics.mean(s1_ssims),
            "s1_ssim_std": statistics.stdev(s1_ssims),
            "s1_digit_acc": s1_digit_hits / total_digits,
            "s1_digit_ci_lo": s1_acc_ci[0],
            "s1_digit_ci_hi": s1_acc_ci[1],
            "s2_density_mean": statistics.mean(s2_dens),
            "s2_density_std": statistics.stdev(s2_dens),
            "s2_entropy_mean": statistics.mean(s2_ent),
            "s2_entropy_std": statistics.stdev(s2_ent),
            "s2_ssim_mean": statistics.mean(s2_ssims),
            "s2_ssim_std": statistics.stdev(s2_ssims),
            "s2_digit_acc": s2_digit_hits / total_digits,
            "s2_digit_ci_lo": s2_acc_ci[0],
            "s2_digit_ci_hi": s2_acc_ci[1],
            "alpha_mean": statistics.mean(alphas),
            "alpha_std": statistics.stdev(alphas),
            "wcag_ratio_mean": statistics.mean(wcag_ratios),
            "stacked_ssim_mean": statistics.mean(stacked_ssims),
            "stacked_ssim_std": statistics.stdev(stacked_ssims),
            "zncc_otp_acc": zncc_otp_hits / total_codes,
            "zncc_ci_lo": zncc_ci[0],
            "zncc_ci_hi": zncc_ci[1],
            "zncc_margin_mean": statistics.mean(all_margins),
            "zncc_margin_std": statistics.stdev(all_margins),
            "nonoracle_otp_acc": nonoracle_otp_hits / total_codes,
            "nonoracle_ci_lo": nonoracle_ci[0],
            "nonoracle_ci_hi": nonoracle_ci[1],
            "zncc_confusions": top_conf,
        }
        rows.append(row)
        print(
            f"{name:18s} | S1_SSIM={row['s1_ssim_mean']:+.4f}±{row['s1_ssim_std']:.4f} | "
            f"S2_SSIM={row['s2_ssim_mean']:+.4f}±{row['s2_ssim_std']:.4f} | "
            f"alpha={row['alpha_mean']:.4f}±{row['alpha_std']:.4f} | WCAG={row['wcag_ratio_mean']:.2f}:1 | "
            f"ZNCC={row['zncc_otp_acc']*100:.1f}% [{zncc_ci[0]*100:.1f},{zncc_ci[1]*100:.1f}] "
            f"margin={row['zncc_margin_mean']:.3f} | Thresh={row['nonoracle_otp_acc']*100:.1f}% | conf={top_conf}"
        )

    _write_csv(RESULTS_DIR / "scheme_comparison.csv", rows)


def run_share_scaling_audit(samples: list[tuple[str, np.ndarray]]) -> None:
    """Verify S1 and S2 single-share secrecy holds identically across b in {1, 2, 4, 8}."""
    rows = []
    # Check all N=200 samples for density/entropy/digit accuracy, and N=50 at b=8 for SSIM speed
    for b in [1, 2, 4, 8]:
        s1_dens, s2_dens, s1_ent, s2_ent, s1_ssims, s2_ssims = [], [], [], [], [], []
        s1_hits, s2_hits = 0, 0
        ssim_limit = 50 if b == 8 else len(samples)
        for idx, (code, secret) in enumerate(samples):
            s1, s2 = rg_alg1(secret, block_size=b)
            s1_dens.append(black_ratio(s1))
            s2_dens.append(black_ratio(s2))
            s1_ent.append(shannon_entropy(s1))
            s2_ent.append(shannon_entropy(s2))
            if idx < ssim_limit:
                s1_ssims.append(ssim_index(secret, s1))
                s2_ssims.append(ssim_index(secret, s2))
            g1, _ = recognize_otp_with_margins(s1)
            g2, _ = recognize_otp_with_margins(s2)
            s1_hits += sum(x == y for x, y in zip(g1, code))
            s2_hits += sum(x == y for x, y in zip(g2, code))
        total_digits = len(samples) * 6
        rows.append(
            {
                "block_size": b,
                "area_factor": b * b,
                "s1_density_mean": statistics.mean(s1_dens),
                "s2_density_mean": statistics.mean(s2_dens),
                "s1_entropy_mean": statistics.mean(s1_ent),
                "s2_entropy_mean": statistics.mean(s2_ent),
                "s1_ssim_mean": statistics.mean(s1_ssims),
                "s2_ssim_mean": statistics.mean(s2_ssims),
                "s1_digit_acc": s1_hits / total_digits,
                "s2_digit_acc": s2_hits / total_digits,
            }
        )
        print(
            f"[Scaling Audit RG-Alg1 b={b}] S1_H={rows[-1]['s1_entropy_mean']:.4f}, S2_H={rows[-1]['s2_entropy_mean']:.4f}, "
            f"S1_SSIM={rows[-1]['s1_ssim_mean']:+.4f}, S2_SSIM={rows[-1]['s2_ssim_mean']:+.4f}, "
            f"S1_dig={rows[-1]['s1_digit_acc']*100:.1f}%, S2_dig={rows[-1]['s2_digit_acc']*100:.1f}%"
        )
    _write_csv(RESULTS_DIR / "share_scaling_audit.csv", rows)


def run_latency_benchmark(secret: np.ndarray, warmup: int = 50, repeats: int = 500) -> None:
    """Controlled timing harness across b in {1, 2, 4, 8} + CSPRNG vs mapping decomposition."""
    rows = []
    generators = [
        ("RG-Alg1", rg_alg1, 1),
        ("RG-Alg2", rg_alg2, 1),
        ("RG-Alg3", rg_alg3, 1),
        ("Yang-ProbVSS", yang_prob_2of2, 1),
        ("Naor-Shamir", naor_shamir_2of2, 4),
    ]
    for name, gen_fn, base_exp in generators:
        for b in [1, 2, 4, 8]:
            for _ in range(warmup):
                _ = gen_fn(secret, block_size=b)
            times_ms = []
            for _ in range(repeats):
                t0 = time.perf_counter_ns()
                _ = gen_fn(secret, block_size=b)
                times_ms.append((time.perf_counter_ns() - t0) / 1e6)
            qs = statistics.quantiles(times_ms, n=4)
            row = {
                "scheme": name,
                "block_size": b,
                "area_factor": base_exp * b * b,
                "warmup": warmup,
                "repeats": repeats,
                "median_ms": statistics.median(times_ms),
                "iqr_ms": qs[2] - qs[0],
                "mean_ms": statistics.mean(times_ms),
                "std_ms": statistics.stdev(times_ms),
            }
            rows.append(row)
            if b in (1, 4, 8):
                print(
                    f"[Latency {name:12s} b={b} ({row['area_factor']:2d}x)] "
                    f"med={row['median_ms']:.4f}ms (IQR={row['iqr_ms']:.4f}) | mean={row['mean_ms']:.4f}±{row['std_ms']:.4f}ms"
                )

    # Isolate pure CSPRNG draw cost at b=1: 10,800 random bits vs 10,800 mod-6 indices
    for label, fn in [("CSPRNG-1bit (RG-Alg1)", lambda: _random_bits(secret.shape)), ("CSPRNG-mod6 (Naor-Shamir)", lambda: _random_indices(secret.size, 6))]:
        for _ in range(warmup):
            _ = fn()
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            _ = fn()
            ts.append((time.perf_counter_ns() - t0) / 1e6)
        qs = statistics.quantiles(ts, n=4)
        rows.append(
            {
                "scheme": label,
                "block_size": 1,
                "area_factor": 1,
                "warmup": warmup,
                "repeats": repeats,
                "median_ms": statistics.median(ts),
                "iqr_ms": qs[2] - qs[0],
                "mean_ms": statistics.mean(ts),
                "std_ms": statistics.stdev(ts),
            }
        )
        print(f"[Component {label:25s}] med={statistics.median(ts):.4f}ms | mean={statistics.mean(ts):.4f}±{statistics.stdev(ts):.4f}ms")

    _write_csv(RESULTS_DIR / "latency_benchmark.csv", rows)


def _eval_perturbation(
    samples: list[tuple[str, np.ndarray]],
    mode_name: str,
    gen_fn,
    stack_fn,
    block_size: int,
    area_factor: int,
    perturb_type: str,
    dx: int = 0,
    dy: int = 0,
    angle_deg: float = 0.0,
) -> dict:
    alphas, wcag_ratios, margins_all = [], [], []
    zncc_hits, nonoracle_hits = 0, 0
    total = len(samples)
    for code, secret in samples:
        s1, s2 = gen_fn(secret, block_size=block_size)
        if angle_deg != 0.0:
            s2_p = rotate_share(s2, angle_deg)
        else:
            s2_p = shift_share(s2, dx=dx, dy=dy)
        stacked = stack_fn(s1, s2_p)
        alphas.append(relative_contrast(secret, stacked))
        wcag_ratios.append(wcag_luminance_ratio(secret, stacked))
        pred_z, margins = recognize_otp_with_margins(stacked)
        margins_all.extend(margins)
        if pred_z == code:
            zncc_hits += 1
        if recognize_otp_threshold_nonoracle(stacked) == code:
            nonoracle_hits += 1

    z_ci = clopper_pearson_ci(zncc_hits, total)
    n_ci = clopper_pearson_ci(nonoracle_hits, total)
    row = {
        "mode": mode_name,
        "block_size": block_size,
        "area_factor": area_factor,
        "perturb_type": perturb_type,
        "dx_px": dx,
        "dy_px": dy,
        "angle_deg": angle_deg,
        "n_samples": total,
        "alpha_mean": statistics.mean(alphas),
        "alpha_std": statistics.stdev(alphas),
        "wcag_ratio_mean": statistics.mean(wcag_ratios),
        "zncc_otp_acc": zncc_hits / total,
        "zncc_ci_lo": z_ci[0],
        "zncc_ci_hi": z_ci[1],
        "zncc_margin_mean": statistics.mean(margins_all),
        "nonoracle_otp_acc": nonoracle_hits / total,
        "nonoracle_ci_lo": n_ci[0],
        "nonoracle_ci_hi": n_ci[1],
    }
    return row


def run_misalignment_study(samples: list[tuple[str, np.ndarray]]) -> None:
    """Evaluate 1D horizontal, 2D diagonal, and rotational perturbations across equal-area baselines."""
    rows = []

    # 1) 1D horizontal shifts dx in {0..4} across equal-area configurations (4x, 16x, plus 1x and 64x for RG-Alg1)
    shift_specs = [
        ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 1, 1, [0, 1]),
        ("RG-Alg1 (OR)", rg_alg1, stack_or, 1, 1, [0, 1]),
        ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 2, 4, [0, 1, 2]),
        ("RG-Alg1 (OR)", rg_alg1, stack_or, 2, 4, [0, 1, 2]),
        ("RG-Alg2 (OR)", rg_alg2, stack_or, 2, 4, [0, 1, 2]),
        ("RG-Alg3 (OR)", rg_alg3, stack_or, 2, 4, [0, 1, 2]),
        ("Yang-ProbVSS (OR)", yang_prob_2of2, stack_or, 2, 4, [0, 1, 2]),
        ("Naor-Shamir (OR)", naor_shamir_2of2, stack_or, 1, 4, [0, 1, 2]),  # b_block=1 => 4x area!
        ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 4, 16, [0, 1, 2, 3, 4]),
        ("RG-Alg1 (OR)", rg_alg1, stack_or, 4, 16, [0, 1, 2, 3, 4]),
        ("RG-Alg2 (OR)", rg_alg2, stack_or, 4, 16, [0, 1, 2, 3, 4]),
        ("RG-Alg3 (OR)", rg_alg3, stack_or, 4, 16, [0, 1, 2, 3, 4]),
        ("Yang-ProbVSS (OR)", yang_prob_2of2, stack_or, 4, 16, [0, 1, 2, 3, 4]),
        ("Naor-Shamir (OR)", naor_shamir_2of2, stack_or, 2, 16, [0, 1, 2, 3, 4]),  # b_block=2 => 16x area!
        ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 8, 64, [0, 1, 2, 3, 4]),
        ("RG-Alg1 (OR)", rg_alg1, stack_or, 8, 64, [0, 1, 2, 3, 4]),
        ("Naor-Shamir (OR)", naor_shamir_2of2, stack_or, 4, 64, [0, 1, 2, 3, 4]),  # b_block=4 => 64x area!
    ]
    for mode_name, gen_fn, stack_fn, b, area, dxs in shift_specs:
        for dx in dxs:
            row = _eval_perturbation(samples, mode_name, gen_fn, stack_fn, b, area, "1D_shift", dx=dx)
            rows.append(row)
            print(
                f"[1D {mode_name:17s} area={area:2d}x dx={dx}] alpha={row['alpha_mean']:.4f} | "
                f"ZNCC={row['zncc_otp_acc']*100:.1f}% | NonOracle={row['nonoracle_otp_acc']*100:.1f}%"
            )

    # 2) 2D diagonal shifts (dx = dy) showing quadratic overlap (b - |dx|)(b - |dy|)/b^2
    diag_specs = [
        ("RG-Alg1 (OR)", rg_alg1, stack_or, 2, 4, [1, 2]),
        ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 2, 4, [1, 2]),
        ("Naor-Shamir (OR)", naor_shamir_2of2, stack_or, 1, 4, [1, 2]),
        ("RG-Alg1 (OR)", rg_alg1, stack_or, 4, 16, [1, 2, 3, 4]),
        ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 4, 16, [1, 2, 3, 4]),
        ("RG-Alg1 (OR)", rg_alg1, stack_or, 8, 64, [2, 4]),
        ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 8, 64, [2, 4]),
    ]
    for mode_name, gen_fn, stack_fn, b, area, dds in diag_specs:
        for d in dds:
            row = _eval_perturbation(samples, mode_name, gen_fn, stack_fn, b, area, "2D_diag", dx=d, dy=d)
            rows.append(row)
            print(
                f"[2D {mode_name:17s} area={area:2d}x dx=dy={d}] alpha={row['alpha_mean']:.4f} | "
                f"ZNCC={row['zncc_otp_acc']*100:.1f}% | NonOracle={row['nonoracle_otp_acc']*100:.1f}%"
            )

    # 3) In-plane rotation perturbations (0.5, 1.0, 2.0, 3.0 deg)
    rot_specs = [
        ("RG-Alg1 (OR)", rg_alg1, stack_or, 2, 4, [0.5, 1.0, 2.0]),
        ("RG-Alg1 (OR)", rg_alg1, stack_or, 4, 16, [0.5, 1.0, 2.0, 3.0]),
        ("RG-Alg1 (XOR)", rg_alg1, stack_xor, 4, 16, [0.5, 1.0, 2.0, 3.0]),
        ("RG-Alg1 (OR)", rg_alg1, stack_or, 8, 64, [0.5, 1.0, 2.0, 3.0]),
        ("Naor-Shamir (OR)", naor_shamir_2of2, stack_or, 2, 16, [0.5, 1.0, 2.0]),
    ]
    for mode_name, gen_fn, stack_fn, b, area, angles in rot_specs:
        for ang in angles:
            row = _eval_perturbation(samples, mode_name, gen_fn, stack_fn, b, area, "rotation", angle_deg=ang)
            rows.append(row)
            print(
                f"[Rot {mode_name:16s} area={area:2d}x ang={ang:.1f}deg] alpha={row['alpha_mean']:.4f} | "
                f"ZNCC={row['zncc_otp_acc']*100:.1f}% | NonOracle={row['nonoracle_otp_acc']*100:.1f}%"
            )

    _write_csv(RESULTS_DIR / "misalignment.csv", rows)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    samples = _make_totp_samples(NUM_SAMPLES)
    run_scheme_comparison(samples)
    print("---")
    run_share_scaling_audit(samples)
    print("---")
    run_latency_benchmark(samples[0][1])
    print("---")
    run_misalignment_study(samples)
