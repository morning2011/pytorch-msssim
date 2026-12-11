"""Tests for the per-image scale budget feature of ms-ssim / MS_SSIM."""

import os
import sys

import pytest
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from pytorch_msssim import ms_ssim, MS_SSIM  # noqa: E402

torch.manual_seed(425)

DEFAULT_WEIGHTS = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]


def _pair(batch, channels=3, height=256, width=256, requires_grad=True, seed=425):
    # Reseed per call so results do not depend on the RNG state left by earlier tests.
    torch.manual_seed(seed)
    x = torch.rand(batch, channels, height, width)
    y = torch.rand(batch, channels, height, width, requires_grad=requires_grad)
    return x, y


def _independent_ms_ssim(x, y, budget, weights=None, **kwargs):
    """Reference: run the image on its own with the truncated weight list."""
    if weights is None:
        weights = DEFAULT_WEIGHTS
    kwargs.setdefault("size_average", False)
    return ms_ssim(x, y, data_range=1.0, weights=weights[:budget], **kwargs)


# ---------------------------------------------------------------------------
# 1. Backwards compatibility
# ---------------------------------------------------------------------------

def test_default_budget_matches_legacy_all_levels():
    # Without scale_budget the result must be exactly the legacy 5-level computation.
    x, y = _pair(4)
    legacy = ms_ssim(x, y, data_range=1.0, weights=DEFAULT_WEIGHTS, size_average=False)
    new = ms_ssim(x, y, data_range=1.0, weights=DEFAULT_WEIGHTS, size_average=False,
                  scale_budget=None)
    assert torch.equal(legacy, new)

    explicit = ms_ssim(x, y, data_range=1.0, weights=DEFAULT_WEIGHTS, size_average=False,
                       scale_budget=5)
    assert torch.equal(legacy, explicit)


def test_default_weights_and_budget_unchanged():
    x, y = _pair(2, height=256)
    # default weights (None) + default budget must keep working as before.
    val = ms_ssim(x, y, data_range=1.0, size_average=True)
    assert val.dim() == 0
    assert torch.isfinite(val)


def test_module_legacy_call_compatible():
    x, y = _pair(2)
    module = MS_SSIM(data_range=1.0, channel=3, size_average=False)
    fn = ms_ssim(x, y, data_range=1.0, size_average=False)
    assert torch.equal(module(x, y), fn)


# ---------------------------------------------------------------------------
# 2. Size sufficiency is governed by each image's own deepest scale
# ---------------------------------------------------------------------------

def test_small_image_accepted_with_two_scales():
    # 32x32: valid for budget 2 (1 downsampling -> 16 > 10), invalid for 5 levels.
    x, y = _pair(2, height=32, width=32)
    val = ms_ssim(x, y, data_range=1.0, scale_budget=2, size_average=False)
    assert val.shape == (2,)
    assert torch.isfinite(val).all()


def test_small_image_rejected_for_full_five_scales():
    x, y = _pair(2, height=32, width=32)
    with pytest.raises((ValueError, AssertionError)):
        ms_ssim(x, y, data_range=1.0)  # default 5-level budget


@pytest.mark.parametrize("budget,side", [(1, 11), (2, 21), (3, 41), (4, 81), (5, 161)])
def test_size_threshold_per_budget(budget, side):
    # side == (win_size-1)*2**(budget-1) + 1 is the smallest legal side for that budget.
    x, y = _pair(1, height=side, width=side)
    val = ms_ssim(x, y, data_range=1.0, win_size=11, scale_budget=budget, size_average=False)
    assert torch.isfinite(val).all()

    x_bad, y_bad = _pair(1, height=side - 1, width=side - 1)
    with pytest.raises((ValueError, AssertionError)):
        ms_ssim(x_bad, y_bad, data_range=1.0, win_size=11, scale_budget=budget)


def test_mixed_batch_independent_size_requirements():
    # Two equal-sized images with different scale depths in one batch: the deep-budget image
    # must not change the shallow-budget image's score or its legal (processable) size range.
    x, y = _pair(2, height=256, width=256)

    val = ms_ssim(x, y, data_range=1.0, scale_budget=[2, 5], size_average=False)
    assert torch.isfinite(val).all()

    # A 32x32 image is legal at budget 2 even when paired with a budget-5 neighbour, provided
    # both share the same (32x32) tensor shape. The neighbour's deeper requirement does not
    # raise the minimum size the small image itself has to satisfy.
    xs, ys = _pair(2, height=32, width=32)
    val_s = ms_ssim(xs, ys, data_range=1.0, scale_budget=[2, 2], size_average=False)
    assert torch.isfinite(val_s).all()

    # Reordering budgets must not change a given image's score: every entry below equals its
    # own standalone truncated computation regardless of where it sits in the batch.
    ref0 = ms_ssim(x[0:1], y[0:1], data_range=1.0, weights=DEFAULT_WEIGHTS[:2],
                   size_average=False)[0]
    ref1 = ms_ssim(x[1:2], y[1:2], data_range=1.0, weights=DEFAULT_WEIGHTS[:5],
                   size_average=False)[0]
    assert torch.equal(val[0], ref0)
    assert torch.equal(val[1], ref1)

    val_flip = ms_ssim(x, y, data_range=1.0, scale_budget=[5, 2], size_average=False)
    # In the flipped run image 0 carries budget 5 and image 1 carries budget 2.
    flip_ref0 = ms_ssim(x[0:1], y[0:1], data_range=1.0, weights=DEFAULT_WEIGHTS[:5],
                        size_average=False)[0]
    flip_ref1 = ms_ssim(x[1:2], y[1:2], data_range=1.0, weights=DEFAULT_WEIGHTS[:2],
                        size_average=False)[0]
    assert torch.equal(val_flip[0], flip_ref0)
    assert torch.equal(val_flip[1], flip_ref1)
    # And image 1's budget-2 score is the same standalone as inside either mixed batch.
    assert torch.equal(val_flip[1], flip_ref1)


def test_small_image_in_mixed_batch_still_guarded_by_own_budget():
    # 32x32 cannot support budget 3 (needs side > 40) even if the other image only uses budget
    # 1; an image is always guarded by its own deepest scale.
    x, y = _pair(2, height=32, width=32)
    with pytest.raises((ValueError, AssertionError)):
        ms_ssim(x, y, data_range=1.0, scale_budget=[3, 1], size_average=False)


# ---------------------------------------------------------------------------
# 3. Mixed-batch scores match independent per-image level-by-level computation
# ---------------------------------------------------------------------------

def test_mixed_batch_scores_match_independent_calls():
    budgets = [1, 2, 3, 5]
    x, y = _pair(len(budgets), height=256)

    batched = ms_ssim(x, y, data_range=1.0, scale_budget=budgets, size_average=False)

    for i, b in enumerate(budgets):
        ref = _independent_ms_ssim(x[i:i + 1], y[i:i + 1], b)
        assert batched[i].shape == ref[0].shape
        # Requirement: difference below 1e-6; in fact the paths are bit-identical.
        assert torch.allclose(batched[i], ref[0], atol=1e-12, rtol=0.0), (
            batched[i].item(), ref[0].item()
        )


def test_score_independent_of_other_images_budgets():
    x, y = _pair(4, height=256)
    target = ms_ssim(x[1:2], y[1:2], data_range=1.0, weights=DEFAULT_WEIGHTS[:3],
                     size_average=False)[0]

    for neighbour_budgets in ([1, 5], [5, 1], [2, 2]):
        budgets = [neighbour_budgets[0], 3, neighbour_budgets[1], 4]
        batched = ms_ssim(x, y, data_range=1.0, scale_budget=budgets, size_average=False)
        assert torch.equal(batched[1], target)


def test_scalar_budget_matches_per_image_list():
    x, y = _pair(3, height=200)
    scalar = ms_ssim(x, y, data_range=1.0, scale_budget=3, size_average=False)
    listed = ms_ssim(x, y, data_range=1.0, scale_budget=[3, 3, 3], size_average=False)
    tensor_b = ms_ssim(x, y, data_range=1.0,
                       scale_budget=torch.tensor([3, 3, 3]), size_average=False)
    assert torch.equal(scalar, listed)
    assert torch.equal(scalar, tensor_b)


def test_size_average_matches_mean_of_per_image():
    budgets = [2, 3, 5, 1]
    x, y = _pair(4, height=256)
    per_image = ms_ssim(x, y, data_range=1.0, scale_budget=budgets, size_average=False)
    averaged = ms_ssim(x, y, data_range=1.0, scale_budget=budgets, size_average=True)
    assert torch.allclose(averaged, per_image.mean(), atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# 4. Gradient equivalence
# ---------------------------------------------------------------------------

def test_mixed_batch_gradients_match_independent_calls():
    budgets = [2, 5, 3, 1]
    x, y = _pair(len(budgets), height=256)

    batched = ms_ssim(x, y, data_range=1.0, scale_budget=budgets, size_average=False)
    batched.sum().backward()
    grad_batched = y.grad.detach().clone()

    for i, b in enumerate(budgets):
        yi = y[i:i + 1].detach().clone().requires_grad_(True)
        ref = _independent_ms_ssim(x[i:i + 1], yi, b)
        ref.sum().backward()
        assert torch.allclose(grad_batched[i], yi.grad[0], atol=1e-12, rtol=0.0), (
            i, (grad_batched[i] - yi.grad[0]).abs().max().item()
        )


def test_size_average_gradients_match_independent_calls():
    budgets = [1, 4, 2]
    x, y = _pair(len(budgets), height=256)

    averaged = ms_ssim(x, y, data_range=1.0, scale_budget=budgets, size_average=True)
    averaged.backward()
    grad_batched = y.grad.detach().clone()

    grad_ref = torch.zeros_like(y)
    for i, b in enumerate(budgets):
        yi = y[i:i + 1].detach().clone().requires_grad_(True)
        # The module reduces per-image channel means and then averages over the batch, so the
        # reference gradient is 1/N times the standalone size_average=True gradient.
        ref = _independent_ms_ssim(x[i:i + 1], yi, b, size_average=True) / len(budgets)
        ref.backward()
        grad_ref[i] = yi.grad[0]

    # Requirement: pixel gradients differ by less than 1e-6.
    assert torch.allclose(grad_batched, grad_ref, atol=1e-12, rtol=0.0), (
        (grad_batched - grad_ref).abs().max().item()
    )


def test_no_nan_gradients_from_masked_deep_scales():
    # Zero-weight levels must not leak NaNs (e.g. through a 0**0 path) into the gradient.
    x, y = _pair(3, height=256)
    val = ms_ssim(x, y, data_range=1.0, scale_budget=[1, 2, 5], size_average=True)
    val.backward()
    assert torch.isfinite(y.grad).all()


# ---------------------------------------------------------------------------
# 5. Module / function share the same scale semantics
# ---------------------------------------------------------------------------

def test_module_matches_function_with_budget():
    x, y = _pair(3, height=256)
    module = MS_SSIM(data_range=1.0, channel=3, size_average=False, scale_budget=[1, 3, 5])
    fn = ms_ssim(x, y, data_range=1.0, size_average=False, scale_budget=[1, 3, 5])
    assert torch.equal(module(x, y), fn)


def test_module_forward_overrides_constructor_budget():
    x, y = _pair(2, height=256)
    module = MS_SSIM(data_range=1.0, channel=3, size_average=False, scale_budget=2)
    overridden = module(x, y, scale_budget=[3, 5])
    fn = ms_ssim(x, y, data_range=1.0, size_average=False, scale_budget=[3, 5])
    assert torch.equal(overridden, fn)


def test_module_custom_weights_prefix():
    weights = [0.2, 0.25, 0.25, 0.15, 0.15]
    x, y = _pair(2, height=256)
    module = MS_SSIM(data_range=1.0, channel=3, size_average=False,
                     weights=weights, scale_budget=3)
    fn = ms_ssim(x, y, data_range=1.0, size_average=False,
                 weights=weights[:3])
    assert torch.equal(module(x, y), fn)


# ---------------------------------------------------------------------------
# 6. Input validation
# ---------------------------------------------------------------------------

def test_budget_out_of_range_scalar():
    x, y = _pair(2)
    with pytest.raises(ValueError):
        ms_ssim(x, y, data_range=1.0, scale_budget=0)
    with pytest.raises(ValueError):
        ms_ssim(x, y, data_range=1.0, scale_budget=6)


def test_budget_wrong_length():
    x, y = _pair(2)
    with pytest.raises(ValueError):
        ms_ssim(x, y, data_range=1.0, scale_budget=[1, 2, 3])
    with pytest.raises(ValueError):
        ms_ssim(x, y, data_range=1.0, scale_budget=[1])


def test_budget_entry_out_of_range():
    x, y = _pair(2)
    with pytest.raises(ValueError):
        ms_ssim(x, y, data_range=1.0, scale_budget=[1, 0])
    with pytest.raises(ValueError):
        ms_ssim(x, y, data_range=1.0, scale_budget=[1, 9])


# ---------------------------------------------------------------------------
# 7. 3D and custom-weight support
# ---------------------------------------------------------------------------

def test_mixed_budget_3d():
    # Depth/time dimension must also survive the downsamplings (T=32 for budget 2).
    x = torch.rand(2, 2, 32, 64, 64)
    y = torch.rand(2, 2, 32, 64, 64, requires_grad=True)
    val = ms_ssim(x, y, data_range=1.0, scale_budget=[1, 2], size_average=False)
    assert val.shape == (2,)
    val.sum().backward()
    assert torch.isfinite(y.grad).all()

    ref0 = ms_ssim(x[0:1], y[0:1], data_range=1.0,
                   weights=DEFAULT_WEIGHTS[:1], size_average=False)
    assert torch.allclose(val[0], ref0[0], atol=1e-12, rtol=0.0)


def test_custom_weights_mixed_budget():
    weights = [0.3, 0.25, 0.2, 0.15, 0.1]
    x, y = _pair(3, height=256)
    val = ms_ssim(x, y, data_range=1.0, weights=weights,
                  scale_budget=[2, 4, 5], size_average=False)
    for i, b in enumerate([2, 4, 5]):
        ref = ms_ssim(x[i:i + 1], y[i:i + 1], data_range=1.0,
                      weights=weights[:b], size_average=False)
        assert torch.equal(val[i], ref[0])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
