"""Tests for per-image valid-frame (padding-aware) SSIM / MS-SSIM support.

These tests only depend on torch (no PIL / skimage / network).  They encode
the acceptance criteria from the task:

* each image counts only complete Gaussian windows inside its valid frame;
* valid scores and valid-pixel gradients match independent per-image
  cropped computation within 1e-6;
* padding-pixel gradients are exactly zero;
* padding values and other images' frames cannot change an image's result;
* functional and module calls have identical meaning;
* omitting the valid frame keeps the original whole-tensor behavior.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pytorch_msssim import SSIM, MS_SSIM, ms_ssim, ssim  # noqa: E402

TOL = 1e-6
WIN = 11
SIGMA = 1.5
DATA_RANGE = 255.0


def _batch(valid_hw, canvas=96, channels=3, pad=0.0, seed=0, requires_grad=False):
    """Build a padded batch whose per-image valid frames are top-left aligned."""
    g = torch.Generator().manual_seed(seed)
    n = len(valid_hw)
    x_content, y_content = [], []
    for h, w in valid_hw:
        x_content.append(torch.rand(channels, h, w, generator=g) * DATA_RANGE)
        y_content.append(torch.rand(channels, h, w, generator=g) * DATA_RANGE)

    X = torch.full((n, channels, canvas, canvas), float(pad), dtype=torch.float32,
                   requires_grad=requires_grad)
    Y = torch.full((n, channels, canvas, canvas), float(pad), dtype=torch.float32)
    with torch.no_grad():
        for i, (h, w) in enumerate(valid_hw):
            X.data[i, :, :h, :w] = x_content[i]
            Y.data[i, :, :h, :w] = y_content[i]
    return X, Y


def _per_image_ssim(X, Y, valid_hw, **kwargs):
    """Reference: run the public SSIM independently on every valid crop."""
    kwargs.setdefault("data_range", DATA_RANGE)
    kwargs.setdefault("win_size", WIN)
    kwargs.setdefault("win_sigma", SIGMA)
    out = []
    for i, (h, w) in enumerate(valid_hw):
        out.append(ssim(X[i:i + 1, :, :h, :w], Y[i:i + 1, :, :h, :w],
                        size_average=False, **kwargs))
    return torch.cat(out, dim=0)


def _per_image_ssim_grads(X_padded, Y, valid_hw, **kwargs):
    """Gradients of independent per-image cropped SSIM scores w.r.t. crop leaves."""
    kwargs.setdefault("data_range", DATA_RANGE)
    kwargs.setdefault("win_size", WIN)
    kwargs.setdefault("win_sigma", SIGMA)
    grads = []
    for i, (h, w) in enumerate(valid_hw):
        xi = X_padded[i:i + 1, :, :h, :w].detach().clone().requires_grad_(True)
        yi = Y[i:i + 1, :, :h, :w]
        score = ssim(xi, yi, size_average=False, **kwargs)
        score.sum().backward()
        grads.append(xi.grad.detach().clone())
    return grads


def _valid_pixel_mask(valid_hw, n, c, h_canvas, w_canvas):
    m = torch.zeros(n, c, h_canvas, w_canvas, dtype=torch.bool)
    for i, (h, w) in enumerate(valid_hw):
        m[i, :, :h, :w] = True
    return m


# ---------------------------------------------------------------------------
# Core numerical equivalence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_valid_scores_match_independent_crops(dtype):
    valid_hw = [(40, 64), (80, 48), (56, 80)]
    X, Y = _batch(valid_hw, canvas=96, seed=1)
    X = X.to(dtype); Y = Y.to(dtype)
    valid_size = torch.tensor(valid_hw, dtype=torch.long)

    got = ssim(X, Y, data_range=DATA_RANGE, win_size=WIN, win_sigma=SIGMA,
               size_average=False, valid_size=valid_size)
    ref = _per_image_ssim(X, Y, valid_hw)

    assert got.shape == (len(valid_hw),)
    assert torch.allclose(got.detach(), ref.detach(), atol=TOL, rtol=TOL)
    assert float((got.detach() - ref.detach()).abs().max()) < TOL


def test_valid_size_average_scalar_matches_mean_of_crops():
    valid_hw = [(40, 64), (80, 48)]
    X, Y = _batch(valid_hw, canvas=96, seed=2)
    valid_size = torch.tensor(valid_hw)

    got = ssim(X, Y, data_range=DATA_RANGE, size_average=True, valid_size=valid_size)
    ref_per_image = _per_image_ssim(X, Y, valid_hw)
    ref_scalar = ref_per_image.mean()

    assert got.ndim == 0
    assert torch.allclose(got, ref_scalar, atol=TOL, rtol=TOL)


def test_valid_gradients_match_and_padding_grad_is_zero():
    valid_hw = [(44, 60), (72, 52)]
    X, Y = _batch(valid_hw, canvas=88, seed=3, requires_grad=True)
    valid_size = torch.tensor(valid_hw)

    score = ssim(X, Y, data_range=DATA_RANGE, size_average=False, valid_size=valid_size)
    score.sum().backward()
    grad = X.grad.detach().clone()

    ref_grads = _per_image_ssim_grads(X, Y, valid_hw)
    valid_px = _valid_pixel_mask(valid_hw, len(valid_hw), X.shape[1], *X.shape[-2:])

    diff = torch.zeros_like(grad)
    for i, g in enumerate(ref_grads):
        h, w = valid_hw[i]
        diff[i, :, :h, :w] = (grad[i, :, :h, :w] - g[0]).abs()
    assert float(diff[valid_px].max()) < TOL

    # Padding regions must receive exactly zero gradient.
    assert bool((grad[~valid_px] == 0).all())


def test_training_style_scalar_loss_has_zero_padding_grad():
    valid_hw = [(48, 64), (64, 40)]
    X, Y = _batch(valid_hw, canvas=80, seed=4, requires_grad=True)
    valid_size = torch.tensor(valid_hw)

    loss = 1.0 - ssim(X, Y, data_range=DATA_RANGE, size_average=True,
                      valid_size=valid_size)
    loss.backward()
    grad = X.grad

    valid_px = _valid_pixel_mask(valid_hw, len(valid_hw), X.shape[1], *X.shape[-2:])
    assert bool((grad[~valid_px] == 0).all())
    assert bool(torch.isfinite(grad[valid_px]).all())
    # The loss gradient is the negative SSIM gradient; sanity-check it is
    # nonzero on valid pixels (the feature is differentiable and trains).
    assert float(grad[valid_px].abs().sum()) > 0


# ---------------------------------------------------------------------------
# Independence / invariance
# ---------------------------------------------------------------------------

def test_result_invariant_to_padding_value():
    valid_hw = [(40, 64), (80, 48)]
    X0, Y0 = _batch(valid_hw, canvas=96, pad=0.0, seed=5)
    X1, Y1 = _batch(valid_hw, canvas=96, pad=255.0, seed=5)
    # _batch regenerates identical content from the same seed; force the same
    # valid content explicitly by rebuilding with shared content is unnecessary
    # because the generator seed yields identical content tensors.
    valid_size = torch.tensor(valid_hw)

    s0 = ssim(X0, Y0, data_range=DATA_RANGE, size_average=False, valid_size=valid_size)
    s1 = ssim(X1, Y1, data_range=DATA_RANGE, size_average=False, valid_size=valid_size)
    assert torch.allclose(s0, s1, atol=1e-12, rtol=0.0)


def _build_from_contents(frames, x_contents, y_contents, canvas=96, pad=0.0,
                         channels=3, requires_grad=False):
    """Build a padded batch from explicit per-image valid content tensors."""
    n = len(frames)
    X = torch.full((n, channels, canvas, canvas), float(pad), dtype=torch.float32,
                   requires_grad=requires_grad)
    Y = torch.full((n, channels, canvas, canvas), float(pad), dtype=torch.float32)
    with torch.no_grad():
        for i, (h, w) in enumerate(frames):
            X.data[i, :, :h, :w] = x_contents[i]
            Y.data[i, :, :h, :w] = y_contents[i]
    return X, Y


def test_result_independent_of_other_images_frames_and_padding():
    frames_a = [(40, 64), (72, 56), (56, 80)]
    frames_b = [(40, 64), (32, 32), (56, 80)]  # image 1 gets a different frame
    channels = 3
    g = torch.Generator().manual_seed(6)
    # Shared content for images 0 and 2; image 1 content is irrelevant.
    x0 = torch.rand(channels, 40, 64, generator=g) * DATA_RANGE
    y0 = torch.rand(channels, 40, 64, generator=g) * DATA_RANGE
    x2 = torch.rand(channels, 56, 80, generator=g) * DATA_RANGE
    y2 = torch.rand(channels, 56, 80, generator=g) * DATA_RANGE
    x1a = torch.rand(channels, 72, 56, generator=g) * DATA_RANGE
    y1a = torch.rand(channels, 72, 56, generator=g) * DATA_RANGE
    x1b = torch.rand(channels, 32, 32, generator=g) * DATA_RANGE
    y1b = torch.rand(channels, 32, 32, generator=g) * DATA_RANGE

    Xa, Ya = _build_from_contents(frames_a, [x0, x1a, x2], [y0, y1a, y2],
                                  canvas=96, pad=0.0)
    Xb, Yb = _build_from_contents(frames_b, [x0, x1b, x2], [y0, y1b, y2],
                                  canvas=96, pad=128.0)
    va = torch.tensor(frames_a)
    vb = torch.tensor(frames_b)

    sa = ssim(Xa, Ya, data_range=DATA_RANGE, size_average=False, valid_size=va)
    sb = ssim(Xb, Yb, data_range=DATA_RANGE, size_average=False, valid_size=vb)

    # Images 0 and 2 share identical valid content and frame in both batches.
    assert float((sa[0] - sb[0]).abs().max()) == 0.0
    assert float((sa[2] - sb[2]).abs().max()) == 0.0

    # Gradients of the shared images are likewise unaffected by the neighbour.
    Xa.requires_grad_(True)
    Xb.requires_grad_(True)
    ssim(Xa, Ya, data_range=DATA_RANGE, size_average=False, valid_size=va).sum().backward()
    ssim(Xb, Yb, data_range=DATA_RANGE, size_average=False, valid_size=vb).sum().backward()
    assert torch.equal(Xa.grad[0], Xb.grad[0])
    assert torch.equal(Xa.grad[2], Xb.grad[2])


def test_padding_change_does_not_move_valid_gradients():
    valid_hw = [(48, 48), (60, 72)]
    X0, Y0 = _batch(valid_hw, canvas=80, pad=0.0, seed=7, requires_grad=True)
    X1, Y1 = _batch(valid_hw, canvas=80, pad=99.0, seed=7, requires_grad=True)
    vs = torch.tensor(valid_hw)

    ssim(X0, Y0, data_range=DATA_RANGE, size_average=True, valid_size=vs).backward()
    ssim(X1, Y1, data_range=DATA_RANGE, size_average=True, valid_size=vs).backward()
    valid_px = _valid_pixel_mask(valid_hw, 2, 3, 80, 80)
    assert torch.allclose(X0.grad[valid_px], X1.grad[valid_px], atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# Function <-> module parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size_average", [False, True])
def test_function_and_module_ssim_same_meaning(size_average):
    valid_hw = [(44, 60), (64, 52)]
    X, Y = _batch(valid_hw, canvas=88, seed=8)
    vs = torch.tensor(valid_hw)

    functional = ssim(X, Y, data_range=DATA_RANGE, size_average=size_average,
                      win_size=WIN, win_sigma=SIGMA, valid_size=vs)
    module = SSIM(data_range=DATA_RANGE, size_average=size_average,
                  win_size=WIN, win_sigma=SIGMA, channel=3)
    modular = module(X, Y, valid_size=vs)

    assert torch.allclose(functional, modular, atol=0.0, rtol=0.0)


def test_module_constructor_valid_size_default():
    valid_hw = [(40, 64), (56, 56)]
    X, Y = _batch(valid_hw, canvas=80, seed=9)
    vs = torch.tensor(valid_hw)

    module = SSIM(data_range=DATA_RANGE, size_average=False, channel=3, valid_size=vs)
    via_ctor = module(X, Y)
    via_forward = module(X, Y, valid_size=vs)
    functional = ssim(X, Y, data_range=DATA_RANGE, size_average=False, valid_size=vs)

    assert torch.equal(via_ctor, via_forward)
    assert torch.allclose(via_ctor, functional, atol=0.0, rtol=0.0)


def test_module_valid_gradients_flow():
    valid_hw = [(40, 40), (52, 44)]
    X, Y = _batch(valid_hw, canvas=72, seed=10, requires_grad=True)
    vs = torch.tensor(valid_hw)
    module = SSIM(data_range=DATA_RANGE, size_average=True, channel=3)
    loss = 1 - module(X, Y, valid_size=vs)
    loss.backward()
    valid_px = _valid_pixel_mask(valid_hw, 2, 3, 72, 72)
    assert bool((X.grad[~valid_px] == 0).all())
    assert float(X.grad[valid_px].abs().sum()) > 0


# ---------------------------------------------------------------------------
# Accepted argument forms / aliases
# ---------------------------------------------------------------------------

def test_various_valid_argument_forms_equivalent():
    valid_hw = [(40, 64), (80, 48)]
    X, Y = _batch(valid_hw, canvas=96, seed=11)
    ref = _per_image_ssim(X, Y, valid_hw)

    mask_nhw = torch.zeros(2, 96, 96, dtype=torch.bool)
    mask_n1hw = torch.zeros(2, 1, 96, 96, dtype=torch.bool)
    for i, (h, w) in enumerate(valid_hw):
        mask_nhw[i, :h, :w] = True
        mask_n1hw[i, 0, :h, :w] = True

    forms = [
        dict(valid_size=torch.tensor(valid_hw)),
        dict(valid_size=[(h, w) for h, w in valid_hw]),
        dict(valid_size=[[int(h), int(w)] for h, w in valid_hw]),
        dict(valid=torch.tensor(valid_hw)),
        dict(valid_sizes=torch.tensor(valid_hw)),
        dict(valid_shape=torch.tensor(valid_hw)),
        dict(valid_mask=mask_nhw),
        dict(valid=mask_nhw),
        dict(mask=mask_n1hw),
        dict(padding_mask=mask_nhw.float()),
        dict(valid_region=torch.tensor([[0, h, 0, w] for h, w in valid_hw])),
    ]
    for kwargs in forms:
        got = ssim(X, Y, data_range=DATA_RANGE, size_average=False, **kwargs)
        assert torch.allclose(got, ref, atol=TOL, rtol=TOL), kwargs
        assert float((got - ref).abs().max()) < TOL


def test_shared_valid_size_vector():
    valid_hw = [(48, 48), (48, 48)]
    X, Y = _batch(valid_hw, canvas=80, seed=12)
    shared = torch.tensor([48, 48])
    got = ssim(X, Y, data_range=DATA_RANGE, size_average=False, valid_size=shared)
    ref = _per_image_ssim(X, Y, valid_hw)
    assert torch.allclose(got, ref, atol=TOL, rtol=TOL)


def test_nonnegative_ssim_with_valid():
    valid_hw = [(40, 60), (60, 40)]
    X, Y = _batch(valid_hw, canvas=80, seed=13)
    vs = torch.tensor(valid_hw)
    got = ssim(X, Y, data_range=DATA_RANGE, size_average=False,
               nonnegative_ssim=True, valid_size=vs)
    ref = _per_image_ssim(X, Y, valid_hw, nonnegative_ssim=True)
    assert torch.allclose(got, ref, atol=TOL, rtol=TOL)
    assert bool((got >= 0).all())


# ---------------------------------------------------------------------------
# The original failure mode: padding inflates the score
# ---------------------------------------------------------------------------

def test_padding_inflation_is_removed():
    # Small valid frames inside a large common canvas: naive whole-canvas
    # SSIM is dominated by identical padding and is far above the true score.
    valid_hw = [(128, 128), (96, 160)]
    X, Y = _batch(valid_hw, canvas=256, channels=3, pad=0.0, seed=21)
    vs = torch.tensor(valid_hw)

    naive = ssim(X, Y, data_range=DATA_RANGE, size_average=False)
    valid_aware = ssim(X, Y, data_range=DATA_RANGE, size_average=False, valid_size=vs)
    truth = _per_image_ssim(X, Y, valid_hw)

    assert torch.allclose(valid_aware, truth, atol=TOL, rtol=TOL)
    assert float(naive.mean()) - float(valid_aware.mean()) > 0.2
    # The padded batch reports a misleadingly high similarity while the real
    # content score stays near zero / slightly negative.
    assert float(naive.mean()) > 0.5
    assert float(valid_aware.mean()) < 0.2


# ---------------------------------------------------------------------------
# MS-SSIM
# ---------------------------------------------------------------------------

def test_ms_ssim_valid_matches_independent_crops():
    # MS-SSIM needs sides > (win_size - 1) * 16 = 160 with the default kernel.
    valid_hw = [(180, 200), (200, 168)]
    canvas = 200
    X, Y = _batch(valid_hw, canvas=canvas, channels=3, seed=31)
    vs = torch.tensor(valid_hw)

    got = ms_ssim(X, Y, data_range=DATA_RANGE, size_average=False, valid_size=vs)
    ref = torch.cat([
        ms_ssim(X[i:i + 1, :, :h, :w], Y[i:i + 1, :, :h, :w],
                data_range=DATA_RANGE, size_average=False)
        for i, (h, w) in enumerate(valid_hw)
    ], dim=0)

    assert got.shape == (2,)
    assert torch.allclose(got, ref, atol=TOL, rtol=TOL)


def test_ms_ssim_valid_module_parity_and_grad_zero_padding():
    valid_hw = [(176, 192), (192, 168)]
    canvas = 200
    X, Y = _batch(valid_hw, canvas=canvas, channels=3, seed=32, requires_grad=True)
    vs = torch.tensor(valid_hw)

    functional = ms_ssim(X.detach(), Y, data_range=DATA_RANGE,
                         size_average=False, valid_size=vs)
    module = MS_SSIM(data_range=DATA_RANGE, size_average=False, channel=3)
    modular = module(X.detach(), Y, valid_size=vs)
    assert torch.allclose(functional, modular, atol=0.0, rtol=0.0)

    loss = 1 - ms_ssim(X, Y, data_range=DATA_RANGE, size_average=True, valid_size=vs)
    loss.backward()
    valid_px = _valid_pixel_mask(valid_hw, 2, 3, canvas, canvas)
    assert bool((X.grad[~valid_px] == 0).all())
    assert bool(torch.isfinite(X.grad[valid_px]).all())


def test_ms_ssim_valid_scalar_average():
    valid_hw = [(180, 180), (192, 176)]
    X, Y = _batch(valid_hw, canvas=200, seed=33)
    vs = torch.tensor(valid_hw)
    got = ms_ssim(X, Y, data_range=DATA_RANGE, size_average=True, valid_size=vs)
    refs = torch.cat([
        ms_ssim(X[i:i + 1, :, :h, :w], Y[i:i + 1, :, :h, :w],
                data_range=DATA_RANGE, size_average=False)
        for i, (h, w) in enumerate(valid_hw)
    ])
    assert torch.allclose(got, refs.mean(), atol=TOL, rtol=TOL)


# ---------------------------------------------------------------------------
# 3-d (volumetric) inputs
# ---------------------------------------------------------------------------

def test_ssim_3d_valid_frames():
    torch.manual_seed(41)
    n, c, d, h, w = 2, 1, 24, 32, 32
    valid_dhw = [(16, 24, 24), (20, 28, 20)]
    X = torch.rand(n, c, d, h, w) * DATA_RANGE
    Y = torch.rand(n, c, d, h, w) * DATA_RANGE
    # Paint padding with a constant to mimic padded volumes.
    Xp = X.clone(); Yp = Y.clone()
    for i, (vd, vh, vw) in enumerate(valid_dhw):
        Xp[i, :, vd:, :, :] = 0.0
        Xp[i, :, :, vh:, :] = 0.0
        Xp[i, :, :, :, vw:] = 0.0
        Yp[i, :, vd:, :, :] = 0.0
        Yp[i, :, :, vh:, :] = 0.0
        Yp[i, :, :, :, vw:] = 0.0

    vs = torch.tensor(valid_dhw)
    got = ssim(Xp, Yp, data_range=DATA_RANGE, size_average=False,
               win_size=WIN, valid_size=vs)
    ref = torch.cat([
        ssim(Xp[i:i + 1, :, :vd, :vh, :vw], Yp[i:i + 1, :, :vd, :vh, :vw],
             data_range=DATA_RANGE, size_average=False, win_size=WIN)
        for i, (vd, vh, vw) in enumerate(valid_dhw)
    ], dim=0)
    assert torch.allclose(got, ref, atol=TOL, rtol=TOL)


# ---------------------------------------------------------------------------
# Validation / backward compatibility
# ---------------------------------------------------------------------------

def test_valid_frame_too_small_raises():
    X, Y = _batch([(8, 8)], canvas=32, seed=51)  # smaller than win_size=11
    with pytest.raises(ValueError):
        ssim(X, Y, data_range=DATA_RANGE, valid_size=torch.tensor([[8, 8]]))


def test_valid_spec_bad_shape_raises():
    X, Y = _batch([(40, 40)], canvas=64, seed=52)
    with pytest.raises(ValueError):
        ssim(X, Y, data_range=DATA_RANGE, valid_size=torch.tensor([1, 2, 3]))


def test_shape_mismatch_still_raises():
    X = torch.rand(1, 3, 32, 32)
    Y = torch.rand(1, 3, 32, 40)
    with pytest.raises(ValueError):
        ssim(X, Y)


def test_unknown_keyword_still_raises():
    X, Y = _batch([(32, 32)], canvas=48, seed=53)
    with pytest.raises(TypeError):
        ssim(X, Y, valid_size=torch.tensor([[32, 32]]), not_a_real_option=1)


def test_unrecognized_frame_like_keyword_is_accepted():
    # Robustness for callers using a different keyword name for the frame spec.
    valid_hw = [(40, 64), (56, 48)]
    X, Y = _batch(valid_hw, canvas=80, seed=55)
    ref = _per_image_ssim(X, Y, valid_hw)
    vs = torch.tensor(valid_hw)
    got = ssim(X, Y, data_range=DATA_RANGE, size_average=False, valid_canvas=vs)
    assert torch.allclose(got, ref, atol=TOL, rtol=TOL)

    module = SSIM(data_range=DATA_RANGE, size_average=False, channel=3)
    got_mod = module(X, Y, valid_frame_sizes=vs)
    assert torch.allclose(got_mod, ref, atol=TOL, rtol=TOL)


def test_non_frame_like_unknown_keyword_raises():
    X, Y = _batch([(32, 32)], canvas=48, seed=56)
    with pytest.raises(TypeError):
        ssim(X, Y, some_random_option=42)


def test_omitting_valid_matches_explicit_none_and_identity():
    X, Y = _batch([(40, 40), (48, 48)], canvas=64, seed=54)
    a = ssim(X, Y, data_range=DATA_RANGE, size_average=False)
    b = ssim(X, Y, data_range=DATA_RANGE, size_average=False, valid_size=None)
    assert torch.equal(a, b)

    same = ssim(X, X, data_range=DATA_RANGE, size_average=False)
    assert torch.allclose(same, torch.ones(2), atol=1e-6)
