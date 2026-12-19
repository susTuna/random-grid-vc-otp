"""Visual cryptography schemes: Kafri-Keren Random Grids, Naor-Shamir (2,2), and Yang ProbVSS."""

import secrets
import numpy as np
from PIL import Image

# 6 balanced 2x2 subpixel patterns of Hamming weight 2 for Naor-Shamir (2, 2)
_NS_PATTERNS = np.array(
    [
        [[1, 1], [0, 0]],
        [[0, 0], [1, 1]],
        [[1, 0], [1, 0]],
        [[0, 1], [0, 1]],
        [[1, 0], [0, 1]],
        [[0, 1], [1, 0]],
    ],
    dtype=np.uint8,
)

# 6 balanced 2x2 subpixel patterns of Hamming weight 2 for Naor-Shamir (2, 2)
_NS_PATTERNS = np.array(
    [
        [[1, 1], [0, 0]],
        [[0, 0], [1, 1]],
        [[1, 0], [1, 0]],
        [[0, 1], [0, 1]],
        [[1, 0], [0, 1]],
        [[0, 1], [1, 0]],
    ],
    dtype=np.uint8,
)


def _random_bits(shape: tuple[int, int]) -> np.ndarray:
    """Generate uniform random binary {0, 1} matrix using the OS CSPRNG."""
    total = shape[0] * shape[1]
    nbytes = (total + 7) // 8
    raw = np.frombuffer(secrets.token_bytes(nbytes), dtype=np.uint8)
    return np.unpackbits(raw)[:total].reshape(shape).astype(np.uint8)


def _random_indices(count: int, modulus: int) -> np.ndarray:
    """Unbiased uniform integers in [0, modulus) using CSPRNG rejection sampling."""
    limit = (256 // modulus) * modulus
    out = np.empty(count, dtype=np.uint8)
    filled = 0
    while filled < count:
        need = count - filled
        buf = np.frombuffer(secrets.token_bytes(max(need * 2, 64)), dtype=np.uint8)
        valid = buf[buf < limit]
        take = min(len(valid), need)
        out[filled : filled + take] = valid[:take] % modulus
        filled += take
    return out


def _upscale(share: np.ndarray, block_size: int) -> np.ndarray:
    if block_size <= 1:
        return share
    return np.repeat(np.repeat(share, block_size, axis=0), block_size, axis=1)


def rg_alg1(secret: np.ndarray, block_size: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Kafri & Keren (1987) Random Grid Algorithm 1 (contrast 0.50 OR, 1.00 XOR)."""
    r1 = _random_bits(secret.shape)
    r2 = np.where(secret == 0, r1, 1 - r1).astype(np.uint8)
    return _upscale(r1, block_size), _upscale(r2, block_size)


def rg_alg2(secret: np.ndarray, block_size: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Kafri & Keren (1987) Random Grid Algorithm 2 (contrast 0.20 OR)."""
    r1 = _random_bits(secret.shape)
    rand = _random_bits(secret.shape)
    r2 = np.where(secret == 0, r1, rand).astype(np.uint8)
    return _upscale(r1, block_size), _upscale(r2, block_size)


def rg_alg3(secret: np.ndarray, block_size: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Kafri & Keren (1987) Random Grid Algorithm 3 (contrast 0.25 OR)."""
    r1 = _random_bits(secret.shape)
    rand = _random_bits(secret.shape)
    r2 = np.where(secret == 0, rand, 1 - r1).astype(np.uint8)
    return _upscale(r1, block_size), _upscale(r2, block_size)


def yang_prob_2of2(secret: np.ndarray, block_size: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Yang (2004) Probabilistic Visual Secret Sharing for (2, 2) with zero expansion."""
    # Single-column sampling from Naor-Shamir (2, 2) basis matrices S0, S1
    col = _random_bits(secret.shape)
    s1 = col
    s2 = np.where(secret == 0, col, 1 - col).astype(np.uint8)
    return _upscale(s1, block_size), _upscale(s2, block_size)


def naor_shamir_2of2(secret: np.ndarray, block_size: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Naor & Shamir (1994) (2, 2) Visual Cryptography with 2x2 subpixel expansion (4x area)."""
    h, w = secret.shape
    choices = _random_indices(h * w, 6).reshape(h, w)
    blocks1 = _NS_PATTERNS[choices]  # shape (h, w, 2, 2)
    blocks2 = np.where(secret[:, :, None, None] == 0, blocks1, 1 - blocks1)
    s1 = blocks1.transpose(0, 2, 1, 3).reshape(2 * h, 2 * w)
    s2 = blocks2.transpose(0, 2, 1, 3).reshape(2 * h, 2 * w)
    return _upscale(s1, block_size), _upscale(s2, block_size)


def stack_or(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """Optical superposition (Boolean OR: either pixel opaque -> opaque)."""
    return (s1 | s2).astype(np.uint8)


def stack_xor(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """Digital superposition (Boolean XOR)."""
    return (s1 ^ s2).astype(np.uint8)


def shift_share(share: np.ndarray, dx: int, dy: int = 0) -> np.ndarray:
    """Shift a share by (dx, dy) pixels with white (0) padding to model spatial misalignment."""
    if dx == 0 and dy == 0:
        return share
    h, w = share.shape
    out = np.zeros_like(share)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    if src_x1 > src_x0 and src_y1 > src_y0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = share[src_y0:src_y1, src_x0:src_x1]
    return out


def rotate_share(share: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate a binary share around its center using nearest-neighbor sampling and white fill."""
    if angle_deg == 0.0:
        return share
    pil = Image.fromarray((share * 255).astype(np.uint8), mode="L")
    rot = pil.rotate(angle_deg, resample=Image.Resampling.NEAREST, fillcolor=0)
    return (np.asarray(rot, dtype=np.uint8) > 127).astype(np.uint8)
