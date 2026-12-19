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


def recognize_otp_digits(stacked: np.ndarray) -> str:
    """Recognize 6 digits from a stacked visual share via zero-mean normalized cross-correlation."""
    # Rescale stacked image to logical (IMG_H, IMG_W) via block averaging when block_size/expansion > 1
    sh, sw = stacked.shape
    if (sh, sw) != (IMG_H, IMG_W):
        fh = sh // IMG_H
        fw = sw // IMG_W
        if fh * IMG_H == sh and fw * IMG_W == sw:
            logical = stacked.reshape(IMG_H, fh, IMG_W, fw).mean(axis=(1, 3))
        else:
            pil = Image.fromarray((stacked * 255).astype(np.uint8), mode="L").resize(
                (IMG_W, IMG_H), Image.Resampling.BILINEAR
            )
            logical = np.asarray(pil, dtype=np.float64) / 255.0
    else:
        logical = stacked.astype(np.float64)

    out = []
    for x0, y0, x1, y1 in _SLOTS:
        patch = logical[y0:y1, x0:x1].copy()
        th, tw = next(iter(_TEMPLATES.values())).shape
        patch = patch[:th, :tw]
        patch -= patch.mean()
        norm = np.linalg.norm(patch)
        if norm > 0:
            patch /= norm
        best_digit = max(
            _TEMPLATES.items(), key=lambda kv: float(np.sum(patch * kv[1]))
        )[0]
        out.append(best_digit)
    return "".join(out)
