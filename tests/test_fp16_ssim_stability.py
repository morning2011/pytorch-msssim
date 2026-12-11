"""Regression tests for half-precision (float16/bfloat16) SSIM/MS-SSIM.

The reported failure: when fp16 images are expressed in raw brightness units
(data_range=255) and are bright / nearly flat, the variance terms
``gaussian_filter(X * X) - mu ** 2`` suffer catastrophic cancellation in
fp16, producing NaN scores and non-finite gradients.  Computing the moments
in a wider dtype fixes this without changing the SSIM/MS-SSIM definitions.

These tests only depend on torch (the package's required dependency).
"""

import sys
import os

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pytorch_msssim import ssim, ms_ssim, SSIM, MS_SSIM

SCORE_TOL = 2e-3  # the task's acceptance bound: 2 per mille vs fp64 oracle


def _bright_flat_fp16(n=256, channels=3, seed=0, level=240.0, amp=3.0, y_amp=2.0):
    g = torch.Generator().manual_seed(seed)
    x = (
        torch.full((1, channels, n, n), level)
        + torch.randn(1, channels, n, n, generator=g) * amp
    ).clamp(0.0, 255.0).half()
    y = (x.float() + torch.randn(1, channels, n, n, generator=g) * y_amp).clamp(0.0, 255.0).half()
    return x, y


def _ultra_flat_bright_fp16(n=256):
    """A bright image whose local variation is around one fp16 ULP."""
    x = torch.full((1, 1, n, n), 240.0).half().float()
    pattern = torch.zeros(n, n)
    pattern[::4, ::4] = 0.125  # one fp16 ULP near 240
    pattern[1::4, 1::4] = -0.125
    x = (x + pattern).half()
    g = torch.Generator().manual_seed(1)
    y = (x.float() + torch.randn(1, 1, n, n, generator=g) * 0.1).clamp(0.0, 255.0).half()
    return x, y


@pytest.mark.parametrize("ms", [False, True])
def test_fp16_raw_bright_score_matches_fp64(ms):
    x, y = _bright_flat_fp16(seed=0)
    fn = ms_ssim if ms else ssim
    got = fn(x, y, data_range=255, size_average=False)
    ref = fn(x.double(), y.double(), data_range=255, size_average=False)

    assert torch.isfinite(got).all()
    assert (got.double() - ref).abs().max().item() <= SCORE_TOL


@pytest.mark.parametrize("ms", [False, True])
def test_fp16_ultra_flat_bright_gets_real_score(ms):
    x, y = _ultra_flat_bright_fp16()
    fn = ms_ssim if ms else ssim
    got = fn(x, y, data_range=255, size_average=False)
    ref = fn(x.double(), y.double(), data_range=255, size_average=False)

    assert torch.isfinite(got).all()
    assert (got.double() - ref).abs().max().item() <= SCORE_TOL
    # A near-flat bright pair must still look highly similar.
    assert got.flatten()[0].item() > 0.9


@pytest.mark.parametrize("ms", [False, True])
def test_fp16_unit_scale_score_matches_fp64(ms):
    x_raw, y_raw = _bright_flat_fp16(seed=3)
    x = (x_raw / 255.0).half()
    y = (y_raw / 255.0).half()
    fn = ms_ssim if ms else ssim
    got = fn(x, y, data_range=1.0, size_average=False)
    ref = fn(x.double(), y.double(), data_range=1.0, size_average=False)

    assert torch.isfinite(got).all()
    assert (got.double() - ref).abs().max().item() <= SCORE_TOL


@pytest.mark.parametrize("ms", [False, True])
def test_fp16_gradients_are_finite(ms):
    x0, y0 = _bright_flat_fp16(seed=4)
    x = x0.clone().requires_grad_(True)
    y = y0.clone().requires_grad_(True)
    module = MS_SSIM(data_range=255, channel=3) if ms else SSIM(data_range=255, channel=3)

    loss = module(x, y)
    assert torch.isfinite(loss)
    loss.backward()

    assert x.grad is not None and y.grad is not None
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(y.grad).all()


def test_fp16_gradients_match_fp64_reference_scale():
    """Gradients of the quantized fp16 image must agree with the fp64 oracle
    when the quantized values are held in an fp32 leaf (isolating the
    statistic from fp16 leaf-gradient storage rounding)."""
    x16, y16 = _bright_flat_fp16(seed=5)

    xq = x16.float().clone().requires_grad_(True)
    yq = y16.float().clone().requires_grad_(True)
    ssim(xq, yq, data_range=255).backward()

    xr = x16.double().clone().requires_grad_(True)
    yr = y16.double().clone().requires_grad_(True)
    ssim(xr, yr, data_range=255).backward()

    assert (xq.grad.double() - xr.grad).norm() / xr.grad.norm() < 1e-3
    assert (yq.grad.double() - yr.grad).norm() / yr.grad.norm() < 1e-3


@pytest.mark.parametrize("ms", [False, True])
def test_raw_and_unit_scales_describe_same_image(ms):
    x_raw, y_raw = _bright_flat_fp16(seed=11)
    x_unit = (x_raw / 255.0).half()
    y_unit = (y_raw / 255.0).half()
    fn = ms_ssim if ms else ssim

    s_raw = fn(x_raw, y_raw, data_range=255).item()
    s_unit = fn(x_unit, y_unit, data_range=1.0).item()
    assert abs(s_raw - s_unit) <= SCORE_TOL

    # Chain rule: d/dx_raw SSIM == (1/255) d/dx_unit SSIM for the exact
    # scaling x_unit = x_raw / 255 evaluated in float32.
    xr = x_raw.float().clone().requires_grad_(True)
    yr = y_raw.float().clone().requires_grad_(True)
    xu = (x_raw.float() / 255.0).clone().requires_grad_(True)
    yu = (y_raw.float() / 255.0).clone().requires_grad_(True)
    fn(xr, yr, data_range=255).backward()
    gux, guy = torch.autograd.grad(fn(xu, yu, data_range=1.0), [xu, yu])

    assert (xr.grad - gux / 255.0).norm() / gux.norm() < 1e-4
    assert (yr.grad - guy / 255.0).norm() / guy.norm() < 1e-4


@pytest.mark.parametrize("ms", [False, True])
def test_function_and_module_have_same_training_semantics(ms):
    x, y = _bright_flat_fp16(seed=6)
    x1 = x.clone().requires_grad_(True)
    y1 = y.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)
    y2 = y.clone().requires_grad_(True)

    if ms:
        fn_out = ms_ssim(x1, y1, data_range=255)
        module_out = MS_SSIM(data_range=255, channel=3)(x2, y2)
    else:
        fn_out = ssim(x1, y1, data_range=255)
        module_out = SSIM(data_range=255, channel=3)(x2, y2)

    assert torch.allclose(fn_out, module_out, atol=1e-12)
    fn_out.backward()
    module_out.backward()
    assert torch.equal(x1.grad, x2.grad)
    assert torch.equal(y1.grad, y2.grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("ms", [False, True])
def test_regular_dtypes_keep_precision_and_dtype(dtype, ms):
    x16, y16 = _bright_flat_fp16(seed=7)
    x = x16.to(dtype)
    y = y16.to(dtype)
    fn = ms_ssim if ms else ssim

    out = fn(x, y, data_range=255)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()

    ref = fn(x.double(), y.double(), data_range=255)
    tol = 1e-5 if dtype == torch.float32 else 0.0
    assert (out.double() - ref).abs().max().item() <= tol


def test_bfloat16_does_not_crash_and_has_finite_grads():
    x16, y16 = _bright_flat_fp16(seed=8)
    x = x16.to(torch.bfloat16).clone().requires_grad_(True)
    y = y16.to(torch.bfloat16)
    loss = ssim(x, y, data_range=255)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(x.grad).all()


def test_batch_per_image_scores_and_average():
    x1, y1 = _bright_flat_fp16(seed=2)
    x2, y2 = _bright_flat_fp16(seed=3, y_amp=4.0)
    x = torch.cat([x1, x2], dim=0)
    y = torch.cat([y1, y2], dim=0)

    per_image = ssim(x, y, data_range=255, size_average=False)
    averaged = ssim(x, y, data_range=255, size_average=True)
    assert per_image.shape == (2,)
    assert torch.allclose(averaged, per_image.mean(), atol=1e-12)
    ref = ssim(x.double(), y.double(), data_range=255, size_average=False)
    assert (per_image.double() - ref).abs().max().item() <= SCORE_TOL
