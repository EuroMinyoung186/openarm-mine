# SPDX-FileCopyrightText: Copyright (c) 2026 RLWRLD. All rights reserved.

"""Clip-level image augmentation of the FRED recipe (training data path; not upstream code).

Port of FRED's Cosmos-Predict2.5-style augmentation, itself a port of Cosmos-Predict2.5's
``dataset_utils.apply_image_aug``: a crop of 0.9 of the view's area at a random position, resized back, then a
rotation and four photometric adjustments. ONE parameter set is drawn per clip and applied to every view and every
frame of that clip, so the views stay mutually consistent and the clip stays temporally consistent.

Regimes of :func:`sample_cosmos_aug_params`:

    stronger   rotate U(-5, 5) deg; brightness U(0.7, 1.3), contrast U(0.6, 1.4), saturation U(0.5, 1.5)
    weak       no rotation; brightness, contrast, saturation U(0.8, 1.2)
    moderate   the weak photometry plus the stronger rotation (the FRED recipe)
    all        hue U(-0.05, 0.05); crop scale 0.9 with the view's own aspect

The draws are made in the order crop -> angle -> brightness -> contrast -> saturation -> hue (the weak regime draws
no angle) from the global torch RNG, so a seeded worker reproduces the same stream.

:func:`apply_cosmos_image_aug_train` applies a parameter set to uint8 frames in the order resized crop -> rotate ->
brightness -> contrast -> saturation -> hue. :func:`apply_cosmos_image_aug_eval` is the deterministic counterpart a
checkpoint trained with the crop is served with in FRED: a centred crop of 0.9 of the area resized back, with no
rotation and no jitter.

Hue is the last step and the costly one on the CPU (torchvision's tensor ``adjust_hue`` takes about 17 times the time
of each other photometric step). With ``do_hue=False`` the train transform stops before it, and :func:`apply_cosmos_hue`
applies it later on its own, on the GPU, to the composed frames of the clip (one factor for every view).
"""

from __future__ import annotations

import torch


def sample_cosmos_aug_params(height: int, width: int, stronger: bool = True, moderate: bool = False) -> dict:
    """Draw one augmentation parameter set for a clip, to be shared by all of its views and frames.

    ``moderate`` only acts when ``stronger`` is False; it adds the stronger regime's rotation to the weak
    photometry, and draws the angle at the same stream position as the stronger regime does.
    """
    from torchvision import transforms as tv_transforms

    # The crop keeps the view's aspect: a square view gets the literal ratio (1, 1), a rectangular one W/H, so the
    # 0.9-area window fits inside the view instead of torchvision falling back to a centred HxH square.
    ratio = (1.0, 1.0) if int(height) == int(width) else (float(width) / float(height),) * 2
    i, j, h, w = tv_transforms.RandomResizedCrop.get_params(
        img=torch.zeros(height, width), scale=(0.9, 0.9), ratio=ratio
    )
    if stronger or moderate:
        angle = torch.FloatTensor(1).uniform_(-5, 5).item()
    else:
        angle = 0.0
    brightness, contrast, saturation, hue = _draw_photometric(stronger)
    return {
        "i": i,
        "j": j,
        "h": h,
        "w": w,
        "angle": angle,
        "stronger": bool(stronger),
        "moderate": bool(moderate) and not stronger,
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "hue": hue,
    }


def _draw_photometric(stronger: bool) -> tuple[float, float, float, float]:
    """The photometric half of :func:`sample_cosmos_aug_params`, in its draw order."""
    if stronger:
        brightness = torch.FloatTensor(1).uniform_(0.7, 1.3).item()
        contrast = torch.FloatTensor(1).uniform_(0.6, 1.4).item()
        saturation = torch.FloatTensor(1).uniform_(0.5, 1.5).item()
    else:
        brightness = torch.FloatTensor(1).uniform_(0.8, 1.2).item()
        contrast = torch.FloatTensor(1).uniform_(0.8, 1.2).item()
        saturation = torch.FloatTensor(1).uniform_(0.8, 1.2).item()
    hue = torch.FloatTensor(1).uniform_(-0.05, 0.05).item()
    return brightness, contrast, saturation, hue


def apply_cosmos_image_aug_train(
    frames_tchw_uint8: torch.Tensor,
    params: dict,
    do_crop: bool = True,
    do_rotate: bool = True,
    do_hue: bool = True,
) -> torch.Tensor:
    """Apply a parameter set to ``[T, C, H, W]`` uint8 frames, frame by frame, with the same parameters on every
    frame. Order: resized crop -> rotate (stronger or moderate regime) -> brightness -> contrast -> saturation ->
    hue. ``do_crop`` / ``do_rotate`` gate the two geometric steps for a view that takes photometry only; the
    photometric steps run unless ``do_hue=False``, which stops before the hue step and leaves it to
    :func:`apply_cosmos_hue`.

    The result is torchvision's uint8 chain (``resized_crop``, ``rotate``, ``adjust_*`` on uint8), bit for bit, with
    one cast to float32 and one back per frame instead of one pair per step: each uint8 step casts to float32,
    computes, and casts back, rounding after a resize or rotation and truncating after a blend. Here a frame stays in
    float32 holding those integer values. The geometric steps run torchvision's float path and round where its uint8
    path rounds, the photometric steps are its uint8 formulas truncated where it truncates, and hue converts as
    ``convert_image_dtype`` does. Each step computes in the dtype torchvision's does: float32 for the resize, the
    rotation, the contrast mean and hue, and torch's default float dtype (float32 unless changed) for the blends,
    where a Python float multiplies a uint8 image."""
    from torchvision.transforms import functional as tv_f

    assert frames_tchw_uint8.dtype == torch.uint8, f"expected uint8, got {frames_tchw_uint8.dtype}"
    _, _, height, width = frames_tchw_uint8.shape
    rotate = do_rotate and (params["stronger"] or params.get("moderate", False))
    out = torch.empty_like(frames_tchw_uint8)
    for t, frame in enumerate(frames_tchw_uint8):  # [C, H, W]; one frame at a time stays in cache through the chain
        img = frame.float()
        if do_crop:
            img = tv_f.resized_crop(
                img, params["i"], params["j"], params["h"], params["w"], size=[height, width], antialias=True
            ).round()
        if rotate:
            img = tv_f.rotate(img, params["angle"], expand=False)  # nearest: integer values stay integers
        img = img.to(torch.get_default_dtype())
        img = _blend_as_uint8(img, torch.zeros_like(img), params["brightness"])
        mean = torch.mean(_grayscale_as_uint8(img).to(torch.float32), dim=(-3, -2, -1), keepdim=True)
        img = _blend_as_uint8(img, mean, params["contrast"])
        img = _blend_as_uint8(img, _grayscale_as_uint8(img), params["saturation"])
        if do_hue:
            img = tv_f.adjust_hue(img.to(torch.float32) / 255.0, params["hue"]).mul(255.0 + 1.0 - 1e-3).trunc()
        out[t] = img.to(torch.uint8)
    return out  # [T, C, H, W] uint8


def _blend_as_uint8(img1: torch.Tensor, img2: torch.Tensor, ratio: float) -> torch.Tensor:
    """torchvision's ``_blend`` for a uint8 ``img1``, on a float ``img1`` that holds uint8 values in the dtype a Python
    float times a uint8 image gives (torch's default float dtype). The result is in that dtype too, as the next step
    would promote torchvision's uint8 result to it."""
    ratio = float(ratio)
    return (ratio * img1 + (1.0 - ratio) * img2).clamp(0, 255).trunc().to(torch.get_default_dtype())


def _grayscale_as_uint8(img: torch.Tensor) -> torch.Tensor:
    """torchvision's ``rgb_to_grayscale`` (one output channel) for a uint8 image, on a float image that holds uint8
    values in torch's default float dtype."""
    r, g, b = img.unbind(dim=-3)
    return (0.2989 * r + 0.587 * g + 0.114 * b).trunc().unsqueeze(dim=-3)


def apply_cosmos_hue(frames_tchw_uint8: torch.Tensor, hue: float) -> torch.Tensor:
    """The hue step of :func:`apply_cosmos_image_aug_train` on its own: torchvision's ``adjust_hue`` with the same
    factor, on ``[T, C, H, W]`` uint8 frames on any device (the frames go through in one call; the result equals
    the per-frame one)."""
    from torchvision.transforms import functional as tv_f

    assert frames_tchw_uint8.dtype == torch.uint8, f"expected uint8, got {frames_tchw_uint8.dtype}"
    return tv_f.adjust_hue(frames_tchw_uint8, hue)  # [T, C, H, W] uint8


# At most this many pixels (frames x height x width) go through one pass of apply_cosmos_hue_batch, one frame at the
# least: the HSV round trip keeps about 40 float32 values per pixel alive at once, so 2**23 pixels peak near 1.4 GB.
_HUE_BATCH_PIXELS = 1 << 23


def apply_cosmos_hue_batch(frames_and_factors: list[tuple[torch.Tensor, float]]) -> list[torch.Tensor]:
    """:func:`apply_cosmos_hue` for several ``[T, C, H, W]`` uint8 clips, each with its own factor, in few passes:
    the frames of all clips of one device and size go through torchvision's ``adjust_hue`` arithmetic together (at
    most ``_HUE_BATCH_PIXELS`` pixels a pass), every frame shifted by its clip's factor. Each clip gets what
    :func:`apply_cosmos_hue` gives it alone, bit for bit: the factor added to the hue channel is the only number that
    differs between clips, and every other step works pixel by pixel. The HSV -> RGB step picks each pixel's sector
    with a gather instead of torchvision's one-hot einsum (:func:`_hsv2rgb`), the same values without the einsum's
    batched matmul, most of the step's time on a GPU. A one-channel clip comes back as it is, as adjust_hue returns
    it; so does a clip with factor 0.0, which here means no hue step was deferred (adjust_hue would still take it
    through HSV and back). Raises as adjust_hue does for a factor outside [-0.5, 0.5] or a channel count other than 1
    or 3. Returns the clips in the order given."""
    from torchvision.transforms import _functional_tensor as tv_ft

    out: list[torch.Tensor | None] = [None] * len(frames_and_factors)
    groups: dict[tuple, list[int]] = {}
    for n, (frames, hue) in enumerate(frames_and_factors):
        assert frames.dtype == torch.uint8 and frames.dim() == 4, f"expected [T, C, H, W] uint8, got {frames.shape}"
        if not -0.5 <= hue <= 0.5:
            raise ValueError(f"hue_factor ({hue}) is not in [-0.5, 0.5].")
        if frames.shape[1] not in (1, 3):
            raise TypeError(f"Input image tensor permitted channel values are [1, 3], but found {frames.shape[1]}")
        if hue == 0.0 or frames.shape[1] == 1:
            out[n] = frames
        else:
            groups.setdefault((frames.device, tuple(frames.shape[1:])), []).append(n)
    for (device, (_, height, width)), members in groups.items():
        frames = torch.cat([frames_and_factors[n][0] for n in members])  # [sum T, C, H, W] uint8
        lengths = [frames_and_factors[n][0].shape[0] for n in members]
        factor = torch.tensor(
            [frames_and_factors[n][1] for n, t in zip(members, lengths) for _ in range(t)], dtype=torch.float32
        ).to(device)
        adjusted = torch.empty_like(frames)
        step = max(1, _HUE_BATCH_PIXELS // max(1, height * width))  # frames a pass; a clip may span passes
        for start in range(0, frames.shape[0], step):
            part = slice(start, start + step)
            # torchvision's adjust_hue on uint8, with a factor per frame: convert_image_dtype in, rgb -> hsv, the hue
            # shift, hsv -> rgb, convert_image_dtype out.
            hsv = tv_ft._rgb2hsv(frames[part].to(torch.float32) / 255.0)
            h, s, v = hsv.unbind(dim=-3)
            h = (h + factor[part].view(-1, 1, 1)) % 1.0
            adjusted[part] = _hsv2rgb(torch.stack((h, s, v), dim=-3)).mul(255.0 + 1.0 - 1e-3).to(torch.uint8)
        for n, clip in zip(members, adjusted.split(lengths)):
            out[n] = clip
    return out  # [T, C, H, W] uint8 each


def _hsv2rgb(img: torch.Tensor) -> torch.Tensor:
    """torchvision's ``_hsv2rgb`` for ``[..., 3, H, W]`` float HSV images with finite values, each pixel's sector
    picked by a gather where torchvision sums the six candidates against a one-hot mask in an einsum. For finite HSV
    the candidates are finite and non-negative, and a sum of one value and zeros is that value exactly, so the result
    is the same, bit for bit. A non-finite candidate would turn torchvision's sum into NaN and not the gather; HSV from
    ``_rgb2hsv`` of a uint8 image shifted by a hue factor, the only input here, is always finite."""
    h, s, v = img.unbind(dim=-3)
    i = torch.floor(h * 6.0)
    f = (h * 6.0) - i
    i = i.to(dtype=torch.int32)
    p = torch.clamp((v * (1.0 - s)), 0.0, 1.0)
    q = torch.clamp((v * (1.0 - s * f)), 0.0, 1.0)
    t = torch.clamp((v * (1.0 - s * (1.0 - f))), 0.0, 1.0)
    i = i % 6
    a1 = torch.stack((v, q, p, p, t, v), dim=-3)
    a2 = torch.stack((t, v, v, q, p, p), dim=-3)
    a3 = torch.stack((p, p, t, v, v, q), dim=-3)
    a4 = torch.stack((a1, a2, a3), dim=-4)  # [..., 3, 6, H, W]
    sector = i.to(torch.int64).unsqueeze(dim=-3).unsqueeze(dim=-4).expand(*a4.shape[:-3], 1, *a4.shape[-2:])
    return a4.gather(-3, sector).squeeze(dim=-3)  # [..., 3, H, W]


# Set on a training batch once its deferred hue step is done.
_HUE_DONE_KEY = "image_aug_hue_done"


def apply_deferred_hue(data_batch: dict, video_key: str, expected: bool) -> int:
    """The hue step for a training batch whose dataset left it to the model (``image_aug_hue_on_gpu``): each clip's
    factor from ``image_aug_hue``, applied with :func:`apply_cosmos_hue_batch` to the clips' ``[C, T, H, W]`` uint8
    frames where they are (on the GPU in training), all clips at once, before the batch is normalized. Returns the
    number of clips changed.

    Raises rather than train without the step: factors missing while ``expected``, factors present while not, a
    factor count that differs from the clip count, or frames normalized before the step ran. A batch without video
    (an image batch) has no clip to change."""
    hues = data_batch.get("image_aug_hue")
    if video_key not in data_batch:
        if hues is not None:
            raise ValueError("the batch carries image_aug_hue but no video")
        return 0
    if not expected:
        if hues is not None:
            raise ValueError(
                "the batch carries image_aug_hue (its dataset left the hue step to the model), but "
                "model.config.action_expert.image_aug_hue_on_gpu is False"
            )
        return 0
    if data_batch.get(_HUE_DONE_KEY):
        return 0
    if hues is None:
        raise ValueError(
            "model.config.action_expert.image_aug_hue_on_gpu is True but the batch has no image_aug_hue; "
            "the hue step would be skipped"
        )
    if data_batch.get("is_preprocessed") is True:
        raise ValueError("image_aug_hue_on_gpu: the frames were normalized before the hue step ran")
    if data_batch.get("strict_history_video") is not None:
        raise NotImplementedError("image_aug_hue_on_gpu does not cover strict_history_video")
    videos = data_batch[video_key]
    if isinstance(hues, torch.Tensor):
        factors = hues.reshape(-1).tolist()
    else:  # the packing loader's list of [1] tensors, one per clip
        factors = torch.cat([torch.as_tensor(h).reshape(-1) for h in hues]).tolist()
    if len(factors) != len(videos):
        raise ValueError(f"image_aug_hue has {len(factors)} factors for {len(videos)} clips")
    # Every clip to change, as (where it sits, its [C,T,H,W] frames, its factor); the packing loader nests each clip
    # in a list. A factor of 0.0 means nothing was deferred (image_aug off): those frames stay exactly as they are.
    pending = []
    nested: dict[int, list] = {}  # a new list for every nested item with a factor, as before
    for i, hue in enumerate(factors):
        if hue != 0.0:
            item = videos[i]
            if isinstance(item, list):
                nested[i] = list(item)
                pending.extend(((i, k), clip, hue) for k, clip in enumerate(item))
            else:
                pending.append(((i, None), item, hue))
    adjusted = apply_cosmos_hue_batch([(clip.permute(1, 0, 2, 3), hue) for _, clip, hue in pending])
    for ((i, k), _, _), frames in zip(pending, adjusted):
        clip = frames.permute(1, 0, 2, 3).contiguous()  # [C,T,H,W] uint8
        if k is None:
            videos[i] = clip
        else:
            nested[i][k] = clip
    for i, item in nested.items():
        videos[i] = item
    data_batch[_HUE_DONE_KEY] = True
    return sum(1 for hue in factors if hue != 0.0)


def apply_cosmos_image_aug_eval(frames_tchw_uint8: torch.Tensor, do_crop: bool = True) -> torch.Tensor:
    """Deterministic serving counterpart of :func:`apply_cosmos_image_aug_train` for ``[T, C, H, W]`` uint8
    frames: a centred crop of 0.9 of the area (side sqrt(0.9)) resized back to ``(H, W)``; no rotation, no jitter.
    ``do_crop=False`` (a view trained without the crop) returns the frames unchanged."""
    from torchvision.transforms import functional as tv_f

    assert frames_tchw_uint8.dtype == torch.uint8, f"expected uint8, got {frames_tchw_uint8.dtype}"
    if not do_crop:
        return frames_tchw_uint8
    _, _, height, width = frames_tchw_uint8.shape
    side_frac = 0.9**0.5
    crop_h = int(round(height * side_frac))
    crop_w = int(round(width * side_frac))
    top = (height - crop_h) // 2
    left = (width - crop_w) // 2
    out = []
    for img in frames_tchw_uint8:  # [C, H, W]
        out.append(tv_f.resized_crop(img, top, left, crop_h, crop_w, size=[height, width], antialias=True))
    return torch.stack(out)  # [T, C, H, W] uint8
