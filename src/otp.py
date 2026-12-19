"""RFC 6238 TOTP generation, binary image rendering, and template-matching digit recognition."""

import hashlib
import hmac
import struct
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
IMG_W = 180
IMG_H = 60
FONT_SIZE = 42


def generate_totp(
    secret: bytes, timestamp: int | None = None, step: int = 30, digits: int = 6
) -> str:
    """Compute an RFC 6238 HMAC-SHA1 Time-Based One-Time Password."""
    if timestamp is None:
        timestamp = int(time.time())
    counter = timestamp // step
    digest = hmac.new(secret, struct.pack(">Q", counter), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return f"{code_int % (10**digits):0{digits}d}"


def _load_font(font_size: int = FONT_SIZE) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, font_size)


def _digit_slots(
    width: int = IMG_W, height: int = IMG_H, font_size: int = FONT_SIZE
) -> tuple[list[tuple[int, int, int, int]], int, int]:
    font = _load_font(font_size)
    dummy = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(dummy)
    sample = "000000"
    bbox = draw.textbbox((0, 0), sample, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x_start = (width - text_w) // 2 - bbox[0]
    y_start = (height - text_h) // 2 - bbox[1]
    char_w = font.getlength("0")
    slots = []
    for i in range(6):
        x0 = max(0, int(round(x_start + bbox[0] + i * char_w)))
        x1 = min(width, int(round(x0 + char_w)))
        y0 = max(0, int(round(y_start + bbox[1])))
        y1 = min(height, int(round(y0 + text_h)))
        slots.append((x0, y0, x1, y1))
    return slots, x_start, y_start


def render_otp_image(
    code: str, width: int = IMG_W, height: int = IMG_H, font_size: int = FONT_SIZE
) -> np.ndarray:
    """Render a 6-digit OTP into a binary uint8 matrix (0=white, 1=black)."""
    font = _load_font(font_size)
    _, x_start, y_start = _digit_slots(width, height, font_size)
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)
    draw.text((x_start, y_start), code, fill=0, font=font)
    arr = np.asarray(img, dtype=np.uint8)
    return (arr < 128).astype(np.uint8)


def _build_templates(
    width: int = IMG_W, height: int = IMG_H, font_size: int = FONT_SIZE
) -> dict[str, np.ndarray]:
    slots, _, _ = _digit_slots(width, height, font_size)
    x0, y0, x1, y1 = slots[0]
    th, tw = y1 - y0, x1 - x0
    templates: dict[str, np.ndarray] = {}
    for d in "0123456789":
        img = render_otp_image(d * 6, width, height, font_size)
        patch = img[y0 : y0 + th, x0 : x0 + tw].astype(np.float64)
        patch -= patch.mean()
        norm = np.linalg.norm(patch)
        templates[d] = patch / norm if norm > 0 else patch
    return templates


_TEMPLATES = _build_templates()
_SLOTS, _, _ = _digit_slots()
_RAW_BINARY_TEMPLATES: dict[str, np.ndarray] = {}
for _d in "0123456789":
    _x0, _y0, _x1, _y1 = _SLOTS[0]
    _img = render_otp_image(_d * 6)
    _RAW_BINARY_TEMPLATES[_d] = _img[_y0:_y1, _x0:_x1].astype(np.float64)


def _downsample_to_logical(stacked: np.ndarray) -> np.ndarray:
    """Box-average integer-multiplied grids back to (IMG_H, IMG_W); bilinear fallback otherwise."""
    sh, sw = stacked.shape
    if (sh, sw) == (IMG_H, IMG_W):
        return stacked.astype(np.float64)
    fh = sh // IMG_H
    fw = sw // IMG_W
    if fh * IMG_H == sh and fw * IMG_W == sw:
        return stacked.reshape(IMG_H, fh, IMG_W, fw).mean(axis=(1, 3))
    pil = Image.fromarray((stacked * 255).astype(np.uint8), mode="L").resize(
        (IMG_W, IMG_H), Image.Resampling.BILINEAR
    )
    return np.asarray(pil, dtype=np.float64) / 255.0


def recognize_otp_with_margins(stacked: np.ndarray) -> tuple[str, list[float]]:
    """Recognize 6 digits via ZNCC and return (code, per_digit_top1_minus_top2_margin)."""
    logical = _downsample_to_logical(stacked)
    th, tw = next(iter(_TEMPLATES.values())).shape
    out: list[str] = []
    margins: list[float] = []
    for x0, y0, x1, y1 in _SLOTS:
        patch = logical[y0:y1, x0:x1].copy()[:th, :tw]
        patch -= patch.mean()
        norm = np.linalg.norm(patch)
        if norm > 0:
            patch /= norm
        scores = sorted(
            ((float(np.sum(patch * tmpl)), digit) for digit, tmpl in _TEMPLATES.items()),
            reverse=True,
        )
        out.append(scores[0][1])
        margins.append(scores[0][0] - scores[1][0])
    return "".join(out), margins


def recognize_otp_digits(stacked: np.ndarray) -> str:
    """Recognize 6 digits from a stacked visual share via zero-mean normalized cross-correlation."""
    code, _ = recognize_otp_with_margins(stacked)
    return code


def recognize_otp_threshold_nonoracle(
    stacked: np.ndarray, threshold: float = 0.70, search_px: int = 3
) -> str:
    """Contrast-thresholded, local-shift-searching recognizer without oracle contrast normalization."""
    logical = _downsample_to_logical(stacked)
    # 3x3 box filter mimics minimal perceptual local spatial pooling before hard luminance thresholding
    padded = np.pad(logical, 1, mode="edge")
    pooled = sum(
        padded[dy : dy + IMG_H, dx : dx + IMG_W]
        for dy in range(3)
        for dx in range(3)
    ) / 9.0
    binary = (pooled >= threshold).astype(np.float64)

    th, tw = next(iter(_RAW_BINARY_TEMPLATES.values())).shape
    out: list[str] = []
    for x0, y0, _, _ in _SLOTS:
        best_score = -1.0
        best_digit = "0"
        for dx in range(-search_px, search_px + 1):
            sx = max(0, min(IMG_W - tw, x0 + dx))
            patch = binary[y0 : y0 + th, sx : sx + tw]
            for digit, tmpl in _RAW_BINARY_TEMPLATES.items():
                # Balanced pixel-agreement accuracy (1 - Hamming distance / area)
                score = 1.0 - float(np.mean(np.abs(patch - tmpl)))
                if score > best_score:
                    best_score = score
                    best_digit = digit
        out.append(best_digit)
    return "".join(out)
