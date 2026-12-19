"""Unit tests for RFC 6238 TOTP, visual cryptography schemes, security, contrast, and recognition."""

import numpy as np
import pytest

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


def test_rfc6238_totp_test_vector() -> None:
    # RFC 6238 Appendix B 6-digit SHA-1 test vector at T=59 -> 287082
    secret = b"12345678901234567890"
    assert generate_totp(secret, timestamp=59, step=30, digits=6) == "287082"


@pytest.mark.parametrize(
    "scheme_fn,expected_alpha,expansion",
    [
        (rg_alg1, 0.50, 1),
        (rg_alg2, 0.20, 1),
        (rg_alg3, 0.25, 1),
        (yang_prob_2of2, 0.50, 1),
        (naor_shamir_2of2, 0.50, 4),
    ],
)
def test_vc_schemes_zero_leakage_contrast_and_recognition(
    scheme_fn, expected_alpha: float, expansion: int
) -> None:
    code = "492817"
    secret = render_otp_image(code)
    s1, s2 = scheme_fn(secret, block_size=2)

    assert (s1.size / secret.size) == expansion * 4  # block_size=2 adds 2x2 area

    # Single-share security: balanced density, ~1 bit entropy, ~0 SSIM leakage
    for share in (s1, s2):
        assert 0.45 <= black_ratio(share) <= 0.55
        assert shannon_entropy(share) > 0.99
        assert abs(ssim_index(secret, share)) < 0.05

    stacked = stack_or(s1, s2)
    alpha = relative_contrast(secret, stacked)
    assert abs(alpha - expected_alpha) < 0.04
    assert recognize_otp_digits(stacked) == code


def test_rg_alg1_xor_exact_recovery() -> None:
    code = "013579"
    secret = render_otp_image(code)
    s1, s2 = rg_alg1(secret, block_size=1)
    rec = stack_xor(s1, s2)
    assert np.array_equal(rec, secret)
    assert relative_contrast(secret, rec) == pytest.approx(1.0)
    assert ssim_index(secret, rec) == pytest.approx(1.0)
    assert recognize_otp_digits(rec) == code


def test_block_scaling_improves_misalignment_tolerance() -> None:
    code = "739204"
    secret = render_otp_image(code)
    s1_b1, s2_b1 = rg_alg1(secret, block_size=1)
    s1_b4, s2_b4 = rg_alg1(secret, block_size=4)

    # A 1-pixel shift destroys 1x1 grid alignment, while 4x4 macro-pixels preserve contrast
    c_b1 = relative_contrast(secret, stack_or(s1_b1, shift_share(s2_b1, dx=1)))
    c_b4 = relative_contrast(secret, stack_or(s1_b4, shift_share(s2_b4, dx=1)))
    assert abs(c_b1) < 0.05
    assert c_b4 > 0.30
    assert recognize_otp_digits(stack_or(s1_b4, shift_share(s2_b4, dx=1))) == code
