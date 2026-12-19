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
    padded_x = np.pad(arr, ((0, 0), (pad, pad)), mode="reflect")
    horiz = sum(
        w * padded_x[:, i : i + arr.shape[1]]
        for i, w in enumerate(_SSIM_KERNEL)
    )
    padded_y = np.pad(horiz, ((pad, pad), (0, 0)), mode="reflect")
    return sum(
        w * padded_y[i : i + arr.shape[0], :]
        for i, w in enumerate(_SSIM_KERNEL)
    )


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
    white_mask = ref == 0
    black_mask = ref == 1
    t_white = float(np.mean(1.0 - stacked[white_mask]))
    t_black = float(np.mean(1.0 - stacked[black_mask]))
    return (t_white - t_black) / (1.0 + t_black)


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
