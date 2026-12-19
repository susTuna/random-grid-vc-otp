"""Visual cryptography security, contrast, and perceptual image quality metrics."""

import math
import numpy as np


def _gaussian_kernel_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(size) - (size // 2)
    kern = np.exp(-0.5 * (coords / sigma) ** 2)
    return kern / kern.sum()


_SSIM_KERNEL = _gaussian_kernel_1d(11, 1.5)


def _gaussian_blur(arr: np.ndarray) -> np.ndarray:
    """Separable 11x11 Gaussian filter (sigma=1.5) with reflect padding per Wang et al. (2004)."""
    pad = len(_SSIM_KERNEL) // 2
    h, w = arr.shape
    padded_x = np.pad(arr, ((0, 0), (pad, pad)), mode="reflect")
    horiz = np.zeros((h, w), dtype=np.float64)
    for i, weight in enumerate(_SSIM_KERNEL):
        horiz += weight * padded_x[:, i : i + w]
    padded_y = np.pad(horiz, ((pad, pad), (0, 0)), mode="reflect")
    out = np.zeros((h, w), dtype=np.float64)
    for i, weight in enumerate(_SSIM_KERNEL):
        out += weight * padded_y[i : i + h, :]
    return out


def black_ratio(img: np.ndarray) -> float:
    """Fraction of opaque (1) pixels in a binary share."""
    return float(np.mean(img))


def shannon_entropy(img: np.ndarray) -> float:
    """Binary Shannon entropy (bits/pixel; ideal random share = 1.0)."""
    p = black_ratio(img)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def match_secret_shape(secret: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbor expand secret to match stacked share shape (e.g., 2x or block_size)."""
    sh, sw = secret.shape
    th, tw = target_shape
    fh, fw = th // sh, tw // sw
    if fh * sh != th or fw * sw != tw:
        raise ValueError(f"Target shape {target_shape} is not an integer multiple of {secret.shape}")
    if fh == 1 and fw == 1:
        return secret
    return np.repeat(np.repeat(secret, fh, axis=0), fw, axis=1)


def relative_contrast(secret: np.ndarray, stacked: np.ndarray) -> float:
    """Shyu (2007) relative contrast alpha = (T(W) - T(B)) / (1 + T(B))."""
    ref = match_secret_shape(secret, stacked.shape)
    t_white = float(np.mean(1.0 - stacked[ref == 0]))
    t_black = float(np.mean(1.0 - stacked[ref == 1]))
    return (t_white - t_black) / (1.0 + t_black)


def wcag_luminance_ratio(secret: np.ndarray, stacked: np.ndarray) -> float:
    """Spatially averaged W3C WCAG luminance contrast ratio (L_w + 0.05) / (L_b + 0.05)."""
    ref = match_secret_shape(secret, stacked.shape)
    t_white = float(np.mean(1.0 - stacked[ref == 0]))
    t_black = float(np.mean(1.0 - stacked[ref == 1]))
    hi = max(t_white, t_black)
    lo = min(t_white, t_black)
    return (hi + 0.05) / (lo + 0.05)


def clopper_pearson_ci(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval via log-space bisection."""
    if total <= 0:
        raise ValueError("total must be positive")
    tail = (1.0 - confidence) / 2.0
    lg_n1 = math.lgamma(total + 1)

    def _pmf(p: float, i: int) -> float:
        if p <= 0.0:
            return 1.0 if i == 0 else 0.0
        if p >= 1.0:
            return 1.0 if i == total else 0.0
        log_c = lg_n1 - math.lgamma(i + 1) - math.lgamma(total - i + 1)
        return math.exp(log_c + i * math.log(p) + (total - i) * math.log1p(-p))

    def binom_upper_tail(p: float, k_min: int) -> float:
        return sum(_pmf(p, i) for i in range(k_min, total + 1))

    def binom_lower_tail(p: float, k_max: int) -> float:
        return sum(_pmf(p, i) for i in range(0, k_max + 1))

    if successes <= 0:
        lo = 0.0
    else:
        a, b = 0.0, successes / total
        for _ in range(50):
            mid = 0.5 * (a + b)
            if binom_upper_tail(mid, successes) < tail:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)

    if successes >= total:
        hi = 1.0
    else:
        a, b = successes / total, 1.0
        for _ in range(50):
            mid = 0.5 * (a + b)
            if binom_lower_tail(mid, successes) < tail:
                b = mid
            else:
                a = mid
        hi = 0.5 * (a + b)

    return lo, hi


def ssim_index(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Wang et al. (2004) Structural Similarity (SSIM) over [0, 1] float images."""
    if img_a.shape != img_b.shape:
        img_a = match_secret_shape(img_a, img_b.shape)

    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)

    mu_a = _gaussian_blur(a)
    mu_b = _gaussian_blur(b)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = np.maximum(0.0, _gaussian_blur(a * a) - mu_a2)
    sigma_b2 = np.maximum(0.0, _gaussian_blur(b * b) - mu_b2)
    sigma_ab = _gaussian_blur(a * b) - mu_ab

    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    return float(np.mean(num / den))
