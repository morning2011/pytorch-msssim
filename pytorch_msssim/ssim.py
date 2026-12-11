# Copyright 2020 by Gongfan Fang, Zhejiang University.
# All rights reserved.
import warnings
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor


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

    ssim_per_channel = torch.flatten(ssim_map, 2).mean(-1)
    cs = torch.flatten(cs_map, 2).mean(-1)
    return ssim_per_channel, cs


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

    Returns:
        torch.Tensor: ssim results
    """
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

    ssim_per_channel, cs = _ssim(X, Y, data_range=data_range, win=win, size_average=False, K=K)
    if nonnegative_ssim:
        ssim_per_channel = torch.relu(ssim_per_channel)

    if size_average:
        return ssim_per_channel.mean()
    else:
        return ssim_per_channel.mean(1)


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
    scale_budget: Optional[Union[int, Sequence[int], Tensor]] = None,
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
        scale_budget (int, sequence of int or torch.Tensor, optional): number of scales
            (multi-scale levels) effectively used by each image. A budget of ``b`` scales means
            ``b-1`` downsamplings, with the ssim term evaluated at scale ``b-1``. It can be

            - None: every image uses all ``len(weights)`` scales (default, backwards compatible).
            - int: every image uses the same ``b`` scales with ``weights[:b]`` as weights.
            - sequence/tensor of length N: ``scale_budget[i]`` is the per-image budget of image
              ``i``; image ``i`` uses ``weights[:scale_budget[i]]`` and the deeper scales get a
              zero weight for that image. This lets images with different scale depths share one
              batch. An image only needs to be large enough for its own deepest scale, regardless
              of the budgets of the other images in the batch.

            For an image with budget ``b`` the valid size and score are identical to calling this
            function on that image alone with ``weights[:b]``.
    Returns:
        torch.Tensor: ms-ssim results
    """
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

    if weights is None:
        weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    weights_tensor = X.new_tensor(weights)
    levels = weights_tensor.shape[0]

    # Per-image scale budget: number of multi-scale levels effectively used by each image.
    batch_size = X.shape[0]
    if scale_budget is None:
        budgets = torch.full((batch_size,), levels, dtype=torch.long, device=X.device)
    elif isinstance(scale_budget, int) and not isinstance(scale_budget, bool):
        if scale_budget < 1 or scale_budget > levels:
            raise ValueError(
                f"scale_budget should be in [1, {levels}] (the number of weights), "
                f"but got {scale_budget}"
            )
        budgets = torch.full((batch_size,), scale_budget, dtype=torch.long, device=X.device)
    else:
        budgets = torch.as_tensor(scale_budget, dtype=torch.long, device=X.device).flatten()
        if budgets.shape != (batch_size,):
            raise ValueError(
                f"scale_budget should be a scalar or have one entry per image ({batch_size}), "
                f"but got shape {tuple(budgets.shape)}"
            )
        if bool((budgets < 1).any()) or bool((budgets > levels).any()):
            raise ValueError(
                f"every entry of scale_budget should be in [1, {levels}] (the number of "
                f"weights), but got {budgets.tolist()}"
            )

    # An image with budget b undergoes b-1 downsamplings, so every spatial side has to stay
    # larger than (win_size - 1) * 2**(b-1). Each image is checked against its own deepest
    # scale; the budgets of the other images in the batch do not restrict it.
    smallest_side = min(X.shape[2:])
    min_side_needed = (win_size - 1) * (2 ** (budgets - 1))
    invalid = budgets[smallest_side <= min_side_needed]
    if bool(invalid.numel()):
        deepest = int(invalid.max())
        raise ValueError(
            "Image size should be larger than %d on every spatial side due to the %d "
            "downsamplings needed by an image with scale_budget=%d, but got smallest side %d"
            % ((win_size - 1) * (2 ** (deepest - 1)), deepest - 1, deepest, smallest_side)
        )

    if win is None:
        win = _fspecial_gauss_1d(win_size, win_sigma)
        win = win.repeat([X.shape[1]] + [1] * (len(X.shape) - 1))

    # Per-image weight matrix (global level, batch). Image i with budget b behaves exactly
    # like a standalone call with weights[:b]: its local levels 0..b-2 are contrast-structure
    # terms with weights[0..b-2] and its deepest local level b-1 is the ssim term with
    # weights[b-1]. Global levels beyond its budget are unused for that image.
    level_index = torch.arange(levels, device=X.device).view(levels, 1)
    budgets_col = budgets.view(1, batch_size)
    active_mask = level_index < budgets_col
    deepest_mask = level_index == budgets_col - 1
    deepest_weight = weights_tensor[(budgets - 1).clamp(max=levels - 1)].view(1, batch_size)
    per_image_weights = torch.zeros(
        levels, batch_size, dtype=weights_tensor.dtype, device=X.device
    )
    # CS levels keep their global (== local) level weight; each image's deepest level instead
    # takes the last weight of its truncated list, weights[b-1].
    per_image_weights = torch.where(
        active_mask & ~deepest_mask,
        weights_tensor.view(levels, 1).expand(levels, batch_size),
        per_image_weights,
    )
    per_image_weights = torch.where(
        deepest_mask,
        deepest_weight.expand(levels, batch_size),
        per_image_weights,
    )

    # Per-image products are accumulated separately. At every level only the images whose
    # budget reaches that level are processed (index_select keeps each image's convolution
    # output bit-identical to processing that image on its own), so the deeper downsamplings
    # required by other images never touch an image once its own deepest scale is done. This
    # makes each image's score and gradient independent of the other images' budgets.
    channels = X.shape[1]
    ms_ssim_val = torch.ones(batch_size, channels, dtype=X.dtype, device=X.device)
    # Original batch indices of the rows currently held by X / Y (all images at global level 0).
    active = torch.arange(batch_size, device=X.device)

    for level in range(levels):
        if active.numel() == 0:
            break

        ssim_per_channel, cs = _ssim(
            X,
            Y,
            win=win,
            data_range=data_range,
            size_average=False,
            K=K,
        )

        # Images whose budget ends at this level use the ssim term; the others use the
        # contrast-structure term and continue to a deeper scale.
        final_mask = budgets[active] == level + 1
        final_local = torch.nonzero(final_mask, as_tuple=False).flatten()
        deeper_local = torch.nonzero(~final_mask, as_tuple=False).flatten()

        if final_local.numel():
            final_idx = active.index_select(0, final_local)
            level_weight = per_image_weights[level].index_select(0, final_idx)
            # acc * term**weight (power applies to the level term only, not the accumulator).
            level_term = (
                torch.relu(ssim_per_channel.index_select(0, final_local)) ** level_weight.view(-1, 1)
            ) * ms_ssim_val.index_select(0, final_idx)
            ms_ssim_val = ms_ssim_val.index_copy(0, final_idx, level_term)

        if deeper_local.numel():
            deeper_idx = active.index_select(0, deeper_local)
            level_weight = per_image_weights[level].index_select(0, deeper_idx)
            level_term = (
                torch.relu(cs.index_select(0, deeper_local)) ** level_weight.view(-1, 1)
            ) * ms_ssim_val.index_select(0, deeper_idx)
            ms_ssim_val = ms_ssim_val.index_copy(0, deeper_idx, level_term)
            padding = [s % 2 for s in X.shape[2:]]
            X = avg_pool(X.index_select(0, deeper_local), kernel_size=2, padding=padding)
            Y = avg_pool(Y.index_select(0, deeper_local), kernel_size=2, padding=padding)
            active = deeper_idx
        else:
            # Every active image reached its own deepest scale: nothing remains to process.
            active = torch.empty(0, dtype=torch.long, device=X.device)

    if size_average:
        # Match the standalone reduction order: average over channels per image, then over the
        # batch, so a mixed batch equals the mean of the independent per-image computations.
        return ms_ssim_val.mean(1).mean()
    else:
        return ms_ssim_val.mean(1)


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
        """

        super(SSIM, self).__init__()
        self.win_size = win_size
        self.win = _fspecial_gauss_1d(win_size, win_sigma).repeat([channel, 1] + [1] * spatial_dims)
        self.size_average = size_average
        self.data_range = data_range
        self.K = K
        self.nonnegative_ssim = nonnegative_ssim

    def forward(self, X: Tensor, Y: Tensor) -> Tensor:
        return ssim(
            X,
            Y,
            data_range=self.data_range,
            size_average=self.size_average,
            win=self.win,
            K=self.K,
            nonnegative_ssim=self.nonnegative_ssim,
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
        scale_budget: Optional[Union[int, Sequence[int], Tensor]] = None,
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
            scale_budget (int, sequence of int or torch.Tensor, optional): number of scales
                effectively used by each image. See :func:`ms_ssim` for the full semantics. A
                scalar fixes one budget for every image; a sequence/tensor of one entry per image
                gives each image its own budget so mixed-depth batches are supported. It can also
                be supplied (or overridden) per call in ``forward``.
        """

        super(MS_SSIM, self).__init__()
        self.win_size = win_size
        self.win = _fspecial_gauss_1d(win_size, win_sigma).repeat([channel, 1] + [1] * spatial_dims)
        self.size_average = size_average
        self.data_range = data_range
        self.weights = weights
        self.K = K
        self.scale_budget = scale_budget

    def forward(
        self,
        X: Tensor,
        Y: Tensor,
        scale_budget: Optional[Union[int, Sequence[int], Tensor]] = None,
    ) -> Tensor:
        if scale_budget is None:
            scale_budget = self.scale_budget
        return ms_ssim(
            X,
            Y,
            data_range=self.data_range,
            size_average=self.size_average,
            win=self.win,
            weights=self.weights,
            K=self.K,
            scale_budget=scale_budget,
        )
