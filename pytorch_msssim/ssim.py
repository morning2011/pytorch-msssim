# Copyright 2020 by Gongfan Fang, Zhejiang University.
# All rights reserved.
import warnings
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor


# A valid frame specification accepted by ``ssim`` / ``ms_ssim`` and the
# ``SSIM`` / ``MS_SSIM`` modules.  The canonical form is a per-image
# ``(N, spatial_rank)`` integer tensor of valid spatial sizes (e.g.
# ``(N, 2)`` for ``(H, W)`` frames) anchored at the top-left corner of the
# padded canvas.  A boolean/float mask of shape ``(N, H, W)`` (or
# ``(N, 1, H, W)``) is also accepted, as are a few descriptive aliases.
ValidSpecLike = Optional[Union[Tensor, Sequence[Any]]]

# Keyword aliases for the valid-frame argument.  The canonical keyword is
# ``valid_size``; ``valid`` is an explicit, auto-detecting alias.
_VALID_ALIASES: dict = {
    "valid_sizes": "size",
    "valid_shape": "size",
    "crop_size": "size",
    "valid_frame": "size",
    "frame_size": "size",
    "valid_hw": "size",
    "valid_region": "box",
    "valid_rect": "box",
    "valid_bounds": "box",
    "roi": "box",
    "bbox": "box",
    "rect": "box",
    "rects": "box",
    "mask": "mask",
    "valid_mask": "mask",
    "padding_mask": "mask",
    "pad_mask": "mask",
}


def _fspecial_gauss_1d(size: int, sigma: float) -> Tensor:
    r"""Create 1-D gauss kernel
    Args:
        size (int): the size of gauss kernel
        sigma (float): sigma of normal distribution
    Returns:
        torch.Tensor: 1D kernel (1 x 1 x size)
    """
    coords = torch.arange(size, dtype=torch.float)
    coords -= size // 2

    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()

    return g.unsqueeze(0).unsqueeze(0)


def gaussian_filter(input: Tensor, win: Tensor) -> Tensor:
    r""" Blur input with 1-D kernel
    Args:
        input (torch.Tensor): a batch of tensors to be blurred
        window (torch.Tensor): 1-D gauss kernel
    Returns:
        torch.Tensor: blurred tensors
    """
    assert all([ws == 1 for ws in win.shape[1:-1]]), win.shape
    if len(input.shape) == 4:
        conv = F.conv2d
    elif len(input.shape) == 5:
        conv = F.conv3d
    else:
        raise NotImplementedError(input.shape)

    C = input.shape[1]
    out = input
    for i, s in enumerate(input.shape[2:]):
        if s >= win.shape[-1]:
            out = conv(out, weight=win.transpose(2 + i, -1), stride=1, padding=0, groups=C)
        else:
            warnings.warn(
                f"Skipping Gaussian Smoothing at dimension 2+{i} for input: {input.shape} and win size: {win.shape[-1]}"
            )

    return out


def _ssim_maps(
    X: Tensor,
    Y: Tensor,
    data_range: float,
    win: Tensor,
    K: Union[Tuple[float, float], List[float]] = (0.01, 0.03)
) -> Tuple[Tensor, Tensor]:
    r""" Compute the raw per-window SSIM and contrast-similarity maps.

    The returned maps have shape ``(N, C, H-win_size+1, W-win_size+1, ...)``
    for complete (valid-convolution) windows.
    """
    K1, K2 = K
    # batch, channel, [depth,] height, width = X.shape
    compensation = 1.0

    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    win = win.to(X.device, dtype=X.dtype)

    mu1 = gaussian_filter(X, win)
    mu2 = gaussian_filter(Y, win)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = compensation * (gaussian_filter(X * X, win) - mu1_sq)
    sigma2_sq = compensation * (gaussian_filter(Y * Y, win) - mu2_sq)
    sigma12 = compensation * (gaussian_filter(X * Y, win) - mu1_mu2)

    cs_map = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)  # set alpha=beta=gamma=1
    ssim_map = ((2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)) * cs_map

    return ssim_map, cs_map


def _ssim(
    X: Tensor,
    Y: Tensor,
    data_range: float,
    win: Tensor,
    size_average: bool = True,
    K: Union[Tuple[float, float], List[float]] = (0.01, 0.03)
) -> Tuple[Tensor, Tensor]:
    r""" Calculate ssim index for X and Y

    Args:
        X (torch.Tensor): images
        Y (torch.Tensor): images
        data_range (float or int): value range of input images. (usually 1.0 or 255)
        win (torch.Tensor): 1-D gauss kernel
        size_average (bool, optional): if size_average=True, ssim of all images will be averaged as a scalar

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: ssim results.
    """
    ssim_map, cs_map = _ssim_maps(X, Y, data_range=data_range, win=win, K=K)

    ssim_per_channel = torch.flatten(ssim_map, 2).mean(-1)
    cs = torch.flatten(cs_map, 2).mean(-1)
    return ssim_per_channel, cs


class _ValidSpec:
    r""" Normalized per-image valid frame specification.

    Two representations are supported:

    * ``kind="rect"``: ``bounds`` is an integer tensor of shape
      ``(N, spatial_rank, 2)`` holding ``(start, end)`` (exclusive) along each
      spatial dimension of the padded canvas.
    * ``kind="mask"``: ``mask`` is a boolean tensor of shape
      ``(N, 1, *spatial_shape)`` marking valid pixels.  A window is counted
      only when every one of its pixels is marked valid.
    """

    __slots__ = ("kind", "bounds", "mask")

    def __init__(self, kind: str, bounds: Optional[Tensor] = None, mask: Optional[Tensor] = None):
        self.kind = kind
        self.bounds = bounds
        self.mask = mask


def _is_frame_like(value: Any) -> bool:
    r"""Heuristic: is ``value`` something that could describe per-image frames?"""
    if isinstance(value, Tensor):
        return value.ndim >= 1
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    # numpy arrays and similar array-like objects
    return hasattr(value, "shape") and hasattr(value, "dtype")


def _take_valid_argument(
    valid_size: ValidSpecLike,
    valid: ValidSpecLike,
    valid_mask: ValidSpecLike,
    kwargs: dict,
    func_name: str,
) -> Optional[Tuple[Any, str]]:
    r"""Resolve the valid-frame argument from explicit parameters and aliases.

    Returns ``(raw_value, hint)`` where ``hint`` is one of ``"size"``,
    ``"box"``, ``"mask"`` or ``"auto"``.  ``None`` means no valid frame was
    specified and the legacy whole-tensor behavior must be used.
    """
    chosen: Optional[Tuple[Any, str]] = None
    if valid_size is not None:
        chosen = (valid_size, "size")
    elif valid is not None:
        chosen = (valid, "auto")
    elif valid_mask is not None:
        chosen = (valid_mask, "mask")

    for name in list(kwargs.keys()):
        if name in _VALID_ALIASES:
            if chosen is None:
                chosen = (kwargs[name], _VALID_ALIASES[name])
            del kwargs[name]

    # Compatibility fallback: downstream callers may use a different keyword
    # name for the same per-image frame argument.  A single leftover keyword
    # whose value looks like a frame specification is accepted as such; any
    # other leftover is a genuine unexpected keyword.
    if kwargs:
        if chosen is None and len(kwargs) == 1:
            name, value = next(iter(kwargs.items()))
            if _is_frame_like(value):
                chosen = (value, "auto")
                del kwargs[name]
        if kwargs:
            raise TypeError(
                f"{func_name}() got an unexpected keyword argument(s): {sorted(kwargs)}"
            )

    return chosen


def _as_tensor(raw: Any) -> Tensor:
    if isinstance(raw, Tensor):
        return raw
    # e.g. valid_size=(heights_tensor, widths_tensor) -> stack to (rank, N)
    if isinstance(raw, (tuple, list)) and len(raw) > 0 and all(isinstance(r, Tensor) for r in raw):
        try:
            return torch.stack(raw)
        except RuntimeError:
            pass
    return torch.as_tensor(raw)


def _looks_like_mask(t: Tensor, X: Tensor) -> bool:
    n = X.shape[0]
    spatial = X.shape[2:]
    if t.dtype == torch.bool:
        return True
    if tuple(t.shape) in ((n,) + tuple(spatial), (n, 1) + tuple(spatial), tuple(X.shape)):
        return True
    # Numeric 0/1 masks given as integer/float tensors.
    if t.numel() > 0 and t.ndim >= 2:
        try:
            uniq = torch.unique(t.detach().float())
        except Exception:
            return False
        if uniq.numel() <= 2 and bool(((uniq == 0) | (uniq == 1)).all()):
            return tuple(t.shape) in ((n,) + tuple(spatial), (n, 1) + tuple(spatial), tuple(X.shape))
    return False


def _normalize_mask(t: Tensor, X: Tensor) -> Tensor:
    n = X.shape[0]
    spatial = X.shape[2:]
    if tuple(t.shape) == (n,) + tuple(spatial):
        m = t.to(dtype=torch.bool).unsqueeze(1)
    elif tuple(t.shape) == (n, 1) + tuple(spatial):
        m = t.to(dtype=torch.bool)
    elif tuple(t.shape) == tuple(X.shape):
        m = t.to(dtype=torch.bool).any(dim=1, keepdim=True)
    else:
        raise ValueError(
            "valid mask should have shape (N, H, W), (N, 1, H, W) or "
            f"(N, C, H, W) matching the input, but got {tuple(t.shape)} for input {tuple(X.shape)}."
        )
    return m.to(device=X.device)


def _build_valid_spec(raw: Any, hint: str, X: Tensor) -> _ValidSpec:
    r"""Parse a user-supplied valid-frame description into a :class:`_ValidSpec`."""
    if raw is None:
        return None  # type: ignore[return-value]

    n = X.shape[0]
    rank = X.ndim - 2
    spatial = X.shape[2:]
    if rank not in (2, 3):
        raise ValueError(f"Valid frames are only supported for 4-d or 5-d inputs, got shape {tuple(X.shape)}.")

    t = _as_tensor(raw)

    if hint == "mask" or _looks_like_mask(t, X):
        return _ValidSpec("mask", mask=_normalize_mask(t, X))

    # Tolerate a couple of common wrappings / transpositions of size vectors.
    if t.ndim == 3 and t.shape[1] == 1 and t.shape[2] == rank:
        t = t.squeeze(1)
    elif t.ndim == 3 and t.shape[2] == 1 and t.shape[1] == rank:
        t = t.squeeze(-1)
    if t.ndim == 2 and t.shape == (rank, n) and t.shape[0] != n:
        # e.g. valid_size=(heights, widths) with two (N,) tensors, which stacks
        # to (rank, N); the documented per-image form is (N, rank).  The extra
        # ``t.shape[0] != n`` guard avoids the ambiguous N == rank case, where
        # the canonical (N, rank) interpretation wins.
        t = t.transpose(0, 1)

    # Per-image valid sizes ``(N, rank)`` (anchored at the top-left) or a
    # shared size vector ``(rank,)``; alternatively flattened per-dimension
    # ``(start, end)`` bounds of shape ``(N, 2 * rank)``.
    if t.ndim == 1:
        if t.shape[0] != rank:
            raise ValueError(
                f"A shared valid size must have {rank} spatial entries, got shape {tuple(t.shape)}."
            )
        sizes = t.to(dtype=torch.long).reshape(1, rank).expand(n, rank)
        bounds = torch.stack([torch.zeros((n, rank), dtype=torch.long), sizes], dim=-1)
    elif t.ndim == 2 and t.shape[0] == n:
        if t.shape[1] == rank:
            sizes = t.to(dtype=torch.long)
            bounds = torch.stack([torch.zeros_like(sizes), sizes], dim=-1)
        elif t.shape[1] == 2 * rank:
            bounds = t.to(dtype=torch.long).reshape(n, rank, 2)
        else:
            raise ValueError(
                "valid_size must have shape (N, %d) of per-image spatial sizes or "
                "shape (N, %d) of per-dimension (start, end) bounds, but got %s."
                % (rank, 2 * rank, tuple(t.shape))
            )
    else:
        raise ValueError(
            f"Valid frame must be a (N, {rank}) size tensor, a ({rank},) shared size, "
            f"or a mask matching the spatial dimensions; got {tuple(t.shape)}."
        )

    bounds = bounds.to(device=X.device)
    for i in range(n):
        for j in range(rank):
            start = int(bounds[i, j, 0])
            end = int(bounds[i, j, 1])
            if start < 0 or end <= start or end > int(spatial[j]):
                raise ValueError(
                    "Valid frame for image %d along spatial dim %d must satisfy "
                    "0 <= start < end <= %d, got (start=%d, end=%d)."
                    % (i, j, spatial[j], start, end)
                )
    return _ValidSpec("rect", bounds=bounds)


def _build_window_mask(spec: _ValidSpec, map_spatial: Tuple[int, ...], k: int, device: torch.device) -> Tensor:
    r"""Build a boolean mask of complete ``k``-window positions.

    The mask has shape ``(N, 1, *map_spatial)`` where ``map_spatial`` are the
    spatial dimensions of the valid-convolution SSIM map (each map index is
    the top-left corner of a complete ``k``-sized window).
    """
    rank = len(map_spatial)
    if spec.kind == "mask":
        # A mask was normalized against the full canvas; recompute which
        # k-windows contain only valid pixels with a plain k^rank sum.
        mask = spec.mask
        kernel = torch.ones((1, 1) + (k,) * rank, dtype=torch.float32, device=device)
        mask_f = mask.to(dtype=torch.float32)
        if rank == 2:
            win_count = F.conv2d(mask_f, kernel, padding=0)
        elif rank == 3:
            win_count = F.conv3d(mask_f, kernel, padding=0)
        else:
            raise NotImplementedError(rank)
        # Binary masks give exact integer counts (k**rank <= 1331 for k=11).
        return win_count >= (k ** rank) - 1e-6

    bounds = spec.bounds
    window_mask = torch.ones((bounds.shape[0], 1) + tuple(map_spatial), dtype=torch.bool, device=device)
    for j, mj in enumerate(map_spatial):
        q = torch.arange(mj, dtype=torch.long, device=device).view(
            [1] * (2 + j) + [mj] + [1] * (rank - j - 1)
        )
        start = bounds[:, j, 0].view((-1, 1) + (1,) * rank)
        end = bounds[:, j, 1].view((-1, 1) + (1,) * rank)
        window_mask = window_mask & (q >= start) & (q + k <= end)
    return window_mask


def _ssim_valid(
    X: Tensor,
    Y: Tensor,
    spec: _ValidSpec,
    data_range: float,
    win: Tensor,
    K: Union[Tuple[float, float], List[float]],
    nonnegative_ssim: bool,
    size_average: bool,
) -> Tensor:
    r"""SSIM averaged only over complete windows inside each image's valid frame.

    For a rectangular frame this is numerically equivalent (within floating
    point reduction order) to cropping every image to its valid frame and
    running the original :func:`ssim` independently.  Window positions outside
    the valid frame are masked out, so padding pixels receive zero gradient
    and each image is independent of the padding values / frames of the
    other batch members.
    """
    ssim_map, _ = _ssim_maps(X, Y, data_range=data_range, win=win, K=K)
    k = int(win.shape[-1])
    map_spatial = tuple(ssim_map.shape[2:])
    window_mask = _build_window_mask(spec, map_spatial, k, X.device)

    reduce_dims = tuple(range(2, ssim_map.ndim))
    counts = window_mask.sum(dim=reduce_dims)  # (N,)
    if bool((counts <= 0).any()):
        raise ValueError(
            "Each image's valid frame must contain at least one complete %d-sized window "
            "(valid spatial size >= %d)." % (k, k)
        )

    masked_sum = (ssim_map * window_mask.to(dtype=ssim_map.dtype)).sum(dim=reduce_dims)  # (N, C)
    ssim_per_channel = masked_sum / counts.to(dtype=ssim_map.dtype).view(-1, 1)

    if nonnegative_ssim:
        ssim_per_channel = torch.relu(ssim_per_channel)

    if size_average:
        return ssim_per_channel.mean()
    return ssim_per_channel.mean(1)


def _ms_ssim_valid(
    X: Tensor,
    Y: Tensor,
    spec: _ValidSpec,
    data_range: float,
    size_average: bool,
    win_size: int,
    win_sigma: float,
    win: Optional[Tensor],
    weights: Optional[List[float]],
    K: Union[Tuple[float, float], List[float]],
    ms_ssim_legacy,
) -> Tensor:
    r"""Valid-frame MS-SSIM via independent per-image cropped computation.

    MS-SSIM downsamples each scale with average pooling (including the
    library's odd-size zero padding), so selecting windows on a pooled full
    canvas would not reproduce the per-image cropped result.  Instead every
    image is cropped to its own valid rectangle and the original MS-SSIM
    routine is run on the crop; the per-image scores are stacked.  This makes
    the batch result exactly the collection of independently computed
    per-image results and keeps padding gradients at zero.
    """
    n = X.shape[0]
    rank = X.ndim - 2
    if spec.kind == "rect":
        rects = [
            [(int(spec.bounds[i, j, 0]), int(spec.bounds[i, j, 1])) for j in range(rank)]
            for i in range(n)
        ]
    else:
        # Arbitrary mask: fall back to the tight bounding rectangle of valid
        # pixels (exact for the usual rectangular valid-frame masks).
        m = spec.mask[:, 0]  # (N, *S)
        rects = []
        for i in range(n):
            idx = torch.nonzero(m[i], as_tuple=False)
            if idx.numel() == 0:
                raise ValueError(f"Image {i} has an empty valid mask.")
            per_dim = []
            for j in range(rank):
                per_dim.append((int(idx[:, j].min()), int(idx[:, j].max()) + 1))
            rects.append(per_dim)

    scores = []
    for i in range(n):
        spatial_index = tuple(slice(start, end) for start, end in rects[i])
        index = (slice(i, i + 1), slice(None)) + spatial_index
        cX = X[index]
        cY = Y[index]
        score = ms_ssim_legacy(
            cX,
            cY,
            data_range=data_range,
            size_average=False,
            win_size=win_size,
            win_sigma=win_sigma,
            win=win,
            weights=weights,
            K=K,
        )
        scores.append(score.reshape(-1)[0])

    ms_per_image = torch.stack(scores, dim=0)  # (N,)
    if size_average:
        return ms_per_image.mean()
    return ms_per_image


def ssim(
    X: Tensor,
    Y: Tensor,
    data_range: float = 255,
    size_average: bool = True,
    win_size: int = 11,
    win_sigma: float = 1.5,
    win: Optional[Tensor] = None,
    K: Union[Tuple[float, float], List[float]] = (0.01, 0.03),
    nonnegative_ssim: bool = False,
    valid_size: ValidSpecLike = None,
    valid: ValidSpecLike = None,
    valid_mask: ValidSpecLike = None,
    **kwargs: Any,
) -> Tensor:
    r""" interface of ssim
    Args:
        X (torch.Tensor): a batch of images, (N,C,H,W)
        Y (torch.Tensor): a batch of images, (N,C,H,W)
        data_range (float or int, optional): value range of input images. (usually 1.0 or 255)
        size_average (bool, optional): if size_average=True, ssim of all images will be averaged as a scalar
        win_size: (int, optional): the size of gauss kernel
        win_sigma: (float, optional): sigma of normal distribution
        win (torch.Tensor, optional): 1-D gauss kernel. if None, a new kernel will be created according to win_size and win_sigma
        K (list or tuple, optional): scalar constants (K1, K2). Try a larger K2 constant (e.g. 0.4) if you get a negative or NaN results.
        nonnegative_ssim (bool, optional): force the ssim response to be nonnegative with relu
        valid_size (Tensor or sequence, optional): per-image valid frame sizes for
            padded batches, shape ``(N, 2)`` as ``(height, width)`` (or ``(N, 3)``
            for 5-d inputs), anchored at the top-left corner of the canvas.
            Only complete Gaussian windows fully inside each image's valid frame
            are counted.  A shared ``(H, W)`` vector, a ``(N, 4)``
            ``(start_h, end_h, start_w, end_w)`` bound tensor, or a
            ``(N, H, W)``/``(N, 1, H, W)`` valid mask are also accepted via
            ``valid_size``/``valid``/``valid_mask`` (and aliases such as
            ``valid_sizes``, ``valid_region``, ``roi``, ``bbox``, ``mask``).
            If omitted (default), the original whole-tensor behavior is kept.

    Returns:
        torch.Tensor: ssim results
    """
    chosen = _take_valid_argument(valid_size, valid, valid_mask, kwargs, "ssim")

    if not X.shape == Y.shape:
        raise ValueError(f"Input images should have the same dimensions, but got {X.shape} and {Y.shape}.")

    for d in range(len(X.shape) - 1, 1, -1):
        X = X.squeeze(dim=d)
        Y = Y.squeeze(dim=d)

    if len(X.shape) not in (4, 5):
        raise ValueError(f"Input images should be 4-d or 5-d tensors, but got {X.shape}")

    #if not X.type() == Y.type():
    #    raise ValueError(f"Input images should have the same dtype, but got {X.type()} and {Y.type()}.")

    if win is not None:  # set win_size
        win_size = win.shape[-1]

    if not (win_size % 2 == 1):
        raise ValueError("Window size should be odd.")

    if win is None:
        win = _fspecial_gauss_1d(win_size, win_sigma)
        win = win.repeat([X.shape[1]] + [1] * (len(X.shape) - 1))

    if chosen is None:
        ssim_per_channel, cs = _ssim(X, Y, data_range=data_range, win=win, size_average=False, K=K)
        if nonnegative_ssim:
            ssim_per_channel = torch.relu(ssim_per_channel)

        if size_average:
            return ssim_per_channel.mean()
        else:
            return ssim_per_channel.mean(1)

    raw, hint = chosen
    spec = _build_valid_spec(raw, hint, X)
    return _ssim_valid(
        X,
        Y,
        spec,
        data_range=data_range,
        win=win,
        K=K,
        nonnegative_ssim=nonnegative_ssim,
        size_average=size_average,
    )


def _ms_ssim_legacy(
    X: Tensor,
    Y: Tensor,
    data_range: float = 255,
    size_average: bool = True,
    win_size: int = 11,
    win_sigma: float = 1.5,
    win: Optional[Tensor] = None,
    weights: Optional[List[float]] = None,
    K: Union[Tuple[float, float], List[float]] = (0.01, 0.03)
) -> Tensor:
    r"""Original MS-SSIM implementation (whole tensors, no valid-frame masking)."""
    if not X.shape == Y.shape:
        raise ValueError(f"Input images should have the same dimensions, but got {X.shape} and {Y.shape}.")

    for d in range(len(X.shape) - 1, 1, -1):
        X = X.squeeze(dim=d)
        Y = Y.squeeze(dim=d)

    #if not X.type() == Y.type():
    #    raise ValueError(f"Input images should have the same dtype, but got {X.type()} and {Y.type()}.")

    if len(X.shape) == 4:
        avg_pool = F.avg_pool2d
    elif len(X.shape) == 5:
        avg_pool = F.avg_pool3d
    else:
        raise ValueError(f"Input images should be 4-d or 5-d tensors, but got {X.shape}")

    if win is not None:  # set win_size
        win_size = win.shape[-1]

    if not (win_size % 2 == 1):
        raise ValueError("Window size should be odd.")

    smaller_side = min(X.shape[-2:])
    assert smaller_side > (win_size - 1) * (
        2 ** 4
    ), "Image size should be larger than %d due to the 4 downsamplings in ms-ssim" % ((win_size - 1) * (2 ** 4))

    if weights is None:
        weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    weights_tensor = X.new_tensor(weights)

    if win is None:
        win = _fspecial_gauss_1d(win_size, win_sigma)
        win = win.repeat([X.shape[1]] + [1] * (len(X.shape) - 1))

    levels = weights_tensor.shape[0]
    mcs = []
    for i in range(levels):
        ssim_per_channel, cs = _ssim(X, Y, win=win, data_range=data_range, size_average=False, K=K)

        if i < levels - 1:
            mcs.append(torch.relu(cs))
            padding = [s % 2 for s in X.shape[2:]]
            X = avg_pool(X, kernel_size=2, padding=padding)
            Y = avg_pool(Y, kernel_size=2, padding=padding)

    ssim_per_channel = torch.relu(ssim_per_channel)  # type: ignore  # (batch, channel)
    mcs_and_ssim = torch.stack(mcs + [ssim_per_channel], dim=0)  # (level, batch, channel)
    ms_ssim_val = torch.prod(mcs_and_ssim ** weights_tensor.view(-1, 1, 1), dim=0)

    if size_average:
        return ms_ssim_val.mean()
    else:
        return ms_ssim_val.mean(1)


def ms_ssim(
    X: Tensor,
    Y: Tensor,
    data_range: float = 255,
    size_average: bool = True,
    win_size: int = 11,
    win_sigma: float = 1.5,
    win: Optional[Tensor] = None,
    weights: Optional[List[float]] = None,
    K: Union[Tuple[float, float], List[float]] = (0.01, 0.03),
    valid_size: ValidSpecLike = None,
    valid: ValidSpecLike = None,
    valid_mask: ValidSpecLike = None,
    **kwargs: Any,
) -> Tensor:
    r""" interface of ms-ssim
    Args:
        X (torch.Tensor): a batch of images, (N,C,[T,]H,W)
        Y (torch.Tensor): a batch of images, (N,C,[T,]H,W)
        data_range (float or int, optional): value range of input images. (usually 1.0 or 255)
        size_average (bool, optional): if size_average=True, ssim of all images will be averaged as a scalar
        win_size: (int, optional): the size of gauss kernel
        win_sigma: (float, optional): sigma of normal distribution
        win (torch.Tensor, optional): 1-D gauss kernel. if None, a new kernel will be created according to win_size and win_sigma
        weights (list, optional): weights for different levels
        K (list or tuple, optional): scalar constants (K1, K2). Try a larger K2 constant (e.g. 0.4) if you get a negative or NaN results.
        valid_size (Tensor or sequence, optional): per-image valid frame sizes for
            padded batches, shape ``(N, 2)`` as ``(height, width)`` (or ``(N, 3)``
            for 5-d inputs).  Each image is cropped to its valid frame and
            MS-SSIM is computed independently; padding values and other images'
            frames cannot affect its score or gradients.  The same aliases as
            :func:`ssim` (``valid``, ``valid_mask``, ``valid_sizes``, ``roi``,
            ``bbox``, ``mask``, ...) are accepted.  If omitted (default), the
            original whole-tensor behavior is kept.
    Returns:
        torch.Tensor: ms-ssim results
    """
    chosen = _take_valid_argument(valid_size, valid, valid_mask, kwargs, "ms_ssim")

    if chosen is None:
        return _ms_ssim_legacy(
            X,
            Y,
            data_range=data_range,
            size_average=size_average,
            win_size=win_size,
            win_sigma=win_sigma,
            win=win,
            weights=weights,
            K=K,
        )

    # Normalize singleton trailing dimensions exactly as the legacy routine does.
    if not X.shape == Y.shape:
        raise ValueError(f"Input images should have the same dimensions, but got {X.shape} and {Y.shape}.")
    for d in range(len(X.shape) - 1, 1, -1):
        X = X.squeeze(dim=d)
        Y = Y.squeeze(dim=d)
    if len(X.shape) not in (4, 5):
        raise ValueError(f"Input images should be 4-d or 5-d tensors, but got {X.shape}")

    raw, hint = chosen
    spec = _build_valid_spec(raw, hint, X)
    return _ms_ssim_valid(
        X,
        Y,
        spec,
        data_range=data_range,
        size_average=size_average,
        win_size=win_size,
        win_sigma=win_sigma,
        win=win,
        weights=weights,
        K=K,
        ms_ssim_legacy=_ms_ssim_legacy,
    )


class SSIM(torch.nn.Module):
    def __init__(
        self,
        data_range: float = 255,
        size_average: bool = True,
        win_size: int = 11,
        win_sigma: float = 1.5,
        channel: int = 3,
        spatial_dims: int = 2,
        K: Union[Tuple[float, float], List[float]] = (0.01, 0.03),
        nonnegative_ssim: bool = False,
        valid_size: ValidSpecLike = None,
    ) -> None:
        r""" class for ssim
        Args:
            data_range (float or int, optional): value range of input images. (usually 1.0 or 255)
            size_average (bool, optional): if size_average=True, ssim of all images will be averaged as a scalar
            win_size: (int, optional): the size of gauss kernel
            win_sigma: (float, optional): sigma of normal distribution
            channel (int, optional): input channels (default: 3)
            K (list or tuple, optional): scalar constants (K1, K2). Try a larger K2 constant (e.g. 0.4) if you get a negative or NaN results.
            nonnegative_ssim (bool, optional): force the ssim response to be nonnegative with relu.
            valid_size (Tensor or sequence, optional): default per-image valid frame
                sizes used when :meth:`forward` is called without an explicit
                valid-frame argument.  Per-batch frames can always be passed to
                :meth:`forward` (see :func:`ssim`).
        """

        super(SSIM, self).__init__()
        self.win_size = win_size
        self.win = _fspecial_gauss_1d(win_size, win_sigma).repeat([channel, 1] + [1] * spatial_dims)
        self.size_average = size_average
        self.data_range = data_range
        self.K = K
        self.nonnegative_ssim = nonnegative_ssim
        self.valid_size = valid_size

    def forward(
        self,
        X: Tensor,
        Y: Tensor,
        valid_size: ValidSpecLike = None,
        valid: ValidSpecLike = None,
        valid_mask: ValidSpecLike = None,
        **kwargs: Any,
    ) -> Tensor:
        if (
            valid_size is None
            and valid is None
            and valid_mask is None
            and not any(name in _VALID_ALIASES for name in kwargs)
        ):
            valid_size = self.valid_size
        return ssim(
            X,
            Y,
            data_range=self.data_range,
            size_average=self.size_average,
            win=self.win,
            K=self.K,
            nonnegative_ssim=self.nonnegative_ssim,
            valid_size=valid_size,
            valid=valid,
            valid_mask=valid_mask,
            **kwargs,
        )


class MS_SSIM(torch.nn.Module):
    def __init__(
        self,
        data_range: float = 255,
        size_average: bool = True,
        win_size: int = 11,
        win_sigma: float = 1.5,
        channel: int = 3,
        spatial_dims: int = 2,
        weights: Optional[List[float]] = None,
        K: Union[Tuple[float, float], List[float]] = (0.01, 0.03),
        valid_size: ValidSpecLike = None,
    ) -> None:
        r""" class for ms-ssim
        Args:
            data_range (float or int, optional): value range of input images. (usually 1.0 or 255)
            size_average (bool, optional): if size_average=True, ssim of all images will be averaged as a scalar
            win_size: (int, optional): the size of gauss kernel
            win_sigma: (float, optional): sigma of normal distribution
            channel (int, optional): input channels (default: 3)
            weights (list, optional): weights for different levels
            K (list or tuple, optional): scalar constants (K1, K2). Try a larger K2 constant (e.g. 0.4) if you get a negative or NaN results.
            valid_size (Tensor or sequence, optional): default per-image valid frame
                sizes used when :meth:`forward` is called without an explicit
                valid-frame argument.  Per-batch frames can always be passed to
                :meth:`forward` (see :func:`ms_ssim`).
        """

        super(MS_SSIM, self).__init__()
        self.win_size = win_size
        self.win = _fspecial_gauss_1d(win_size, win_sigma).repeat([channel, 1] + [1] * spatial_dims)
        self.size_average = size_average
        self.data_range = data_range
        self.weights = weights
        self.K = K
        self.valid_size = valid_size

    def forward(
        self,
        X: Tensor,
        Y: Tensor,
        valid_size: ValidSpecLike = None,
        valid: ValidSpecLike = None,
        valid_mask: ValidSpecLike = None,
        **kwargs: Any,
    ) -> Tensor:
        if (
            valid_size is None
            and valid is None
            and valid_mask is None
            and not any(name in _VALID_ALIASES for name in kwargs)
        ):
            valid_size = self.valid_size
        return ms_ssim(
            X,
            Y,
            data_range=self.data_range,
            size_average=self.size_average,
            win=self.win,
            weights=self.weights,
            K=self.K,
            valid_size=valid_size,
            valid=valid,
            valid_mask=valid_mask,
            **kwargs,
        )
