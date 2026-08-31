"""Deterministic image corruptions with 5 severity levels each.

All functions accept a float tensor in [0, 1] with shape (C, H, W) and return
a tensor of the same shape, clamped to [0, 1].

When ``rng`` is a numpy Generator/RandomState seeded by the caller, results
are reproducible.
"""

from __future__ import annotations

import io
import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from src.labels import CORRUPTION_NAMES, NUM_CORRUPTIONS, NUM_SEVERITIES

# ---------------------------------------------------------------------------
# Severity schedules (index 0 = severity 1, ..., index 4 = severity 5)
# Chosen so consecutive levels are visually distinct on 32×32 CIFAR images.
# ---------------------------------------------------------------------------
GAUSSIAN_NOISE_STD = (0.04, 0.08, 0.14, 0.22, 0.35)
GAUSSIAN_BLUR_SIGMA = (0.4, 0.8, 1.4, 2.2, 3.5)
MOTION_BLUR_KERNEL = (3, 5, 7, 9, 13)
BRIGHTNESS_DELTA = (0.12, 0.24, 0.38, 0.55, 0.75)
CONTRAST_FACTOR_LOW = (0.78, 0.58, 0.40, 0.24, 0.10)
CONTRAST_FACTOR_HIGH = (1.25, 1.55, 2.00, 2.60, 3.40)
JPEG_QUALITY = (70, 45, 28, 16, 8)
SALT_PEPPER_AMOUNT = (0.02, 0.05, 0.10, 0.18, 0.32)

CORRUPTION_PARAM_DOCS: dict[str, dict[str, Any]] = {
    "gaussian_noise": {
        "parameter": "additive Gaussian std (pixel range [0, 1])",
        "severity_1_to_5": list(GAUSSIAN_NOISE_STD),
    },
    "gaussian_blur": {
        "parameter": "Gaussian sigma; kernel size = 2 * ceil(3 * sigma) + 1",
        "severity_1_to_5": list(GAUSSIAN_BLUR_SIGMA),
    },
    "motion_blur": {
        "parameter": "odd kernel length (pixels); angle sampled from rng",
        "severity_1_to_5": list(MOTION_BLUR_KERNEL),
    },
    "brightness": {
        "parameter": "additive delta; sign sampled from rng (darken or brighten)",
        "severity_1_to_5": list(BRIGHTNESS_DELTA),
    },
    "contrast": {
        "parameter": "PIL/torch contrast factor; direction sampled from rng",
        "severity_1_to_5_decrease": list(CONTRAST_FACTOR_LOW),
        "severity_1_to_5_increase": list(CONTRAST_FACTOR_HIGH),
    },
    "jpeg_compression": {
        "parameter": "JPEG quality (lower = stronger compression artifacts)",
        "severity_1_to_5": list(JPEG_QUALITY),
    },
    "salt_and_pepper": {
        "parameter": "fraction of pixels replaced; half salt / half pepper",
        "severity_1_to_5": list(SALT_PEPPER_AMOUNT),
    },
}


def _as_rng(rng: np.random.Generator | np.random.RandomState | None) -> np.random.Generator:
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        return rng
    # RandomState → Generator with a derived seed so either API works.
    return np.random.default_rng(rng.randint(0, 2**31 - 1))


def _odd_kernel_for_sigma(sigma: float) -> int:
    k = int(2 * math.ceil(3 * sigma) + 1)
    return max(3, k | 1)  # force odd, at least 3


def apply_gaussian_noise(
    image: torch.Tensor, severity: int, rng: np.random.Generator | None = None
) -> torch.Tensor:
    rng = _as_rng(rng)
    std = GAUSSIAN_NOISE_STD[severity - 1]
    noise = rng.standard_normal(size=tuple(image.shape)).astype(np.float32) * std
    return (image + torch.from_numpy(noise).to(image.device)).clamp(0.0, 1.0)


def apply_gaussian_blur(
    image: torch.Tensor, severity: int, rng: np.random.Generator | None = None
) -> torch.Tensor:
    del rng  # deterministic given severity
    sigma = GAUSSIAN_BLUR_SIGMA[severity - 1]
    kernel_size = _odd_kernel_for_sigma(sigma)
    return TF.gaussian_blur(image, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])


def _motion_kernel(size: int, angle_deg: float) -> torch.Tensor:
    kernel = torch.zeros(size, size, dtype=torch.float32)
    center = size // 2
    angle = math.radians(angle_deg)
    dx, dy = math.cos(angle), math.sin(angle)
    for t in range(size):
        x = center + (t - center) * dx
        y = center + (t - center) * dy
        j, i = int(round(x)), int(round(y))
        if 0 <= i < size and 0 <= j < size:
            kernel[i, j] = 1.0
    if float(kernel.sum()) == 0.0:
        kernel[center, :] = 1.0
    kernel /= kernel.sum()
    return kernel


def apply_motion_blur(
    image: torch.Tensor, severity: int, rng: np.random.Generator | None = None
) -> torch.Tensor:
    rng = _as_rng(rng)
    k = MOTION_BLUR_KERNEL[severity - 1]
    angle = float(rng.uniform(0.0, 180.0))
    kernel = _motion_kernel(k, angle).to(device=image.device, dtype=image.dtype)
    weight = kernel.expand(image.shape[0], 1, k, k)
    # groups=C applies the same spatial kernel independently per channel.
    blurred = F.conv2d(image.unsqueeze(0), weight, padding=k // 2, groups=image.shape[0])
    return blurred.squeeze(0).clamp(0.0, 1.0)


def apply_brightness(
    image: torch.Tensor, severity: int, rng: np.random.Generator | None = None
) -> torch.Tensor:
    rng = _as_rng(rng)
    delta = BRIGHTNESS_DELTA[severity - 1]
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return (image + sign * delta).clamp(0.0, 1.0)


def apply_contrast(
    image: torch.Tensor, severity: int, rng: np.random.Generator | None = None
) -> torch.Tensor:
    rng = _as_rng(rng)
    if rng.random() < 0.5:
        factor = CONTRAST_FACTOR_LOW[severity - 1]
    else:
        factor = CONTRAST_FACTOR_HIGH[severity - 1]
    return TF.adjust_contrast(image, contrast_factor=factor).clamp(0.0, 1.0)


def apply_jpeg_compression(
    image: torch.Tensor, severity: int, rng: np.random.Generator | None = None
) -> torch.Tensor:
    del rng
    quality = int(JPEG_QUALITY[severity - 1])
    # CHW float [0,1] → HWC uint8 → JPEG round-trip → CHW float
    array = (
        (image.detach().cpu().clamp(0, 1) * 255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .numpy()
    )
    pil = Image.fromarray(array, mode="RGB")
    buffer = io.BytesIO()
    pil.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    decoded = Image.open(buffer).convert("RGB")
    tensor = torch.from_numpy(np.array(decoded, dtype=np.uint8)).permute(2, 0, 1).float() / 255.0
    return tensor.to(device=image.device, dtype=image.dtype)


def apply_salt_and_pepper(
    image: torch.Tensor, severity: int, rng: np.random.Generator | None = None
) -> torch.Tensor:
    rng = _as_rng(rng)
    amount = SALT_PEPPER_AMOUNT[severity - 1]
    _, height, width = image.shape
    n_pixels = height * width
    n_corrupt = int(round(amount * n_pixels))
    n_salt = n_corrupt // 2
    n_pepper = n_corrupt - n_salt

    out = image.clone()
    if n_corrupt <= 0:
        return out

    ys = rng.integers(0, height, size=n_corrupt)
    xs = rng.integers(0, width, size=n_corrupt)
    # Same (y, x) may collide; that is acceptable and still rng-deterministic.
    out[:, ys[:n_salt], xs[:n_salt]] = 1.0
    out[:, ys[n_salt:], xs[n_salt:]] = 0.0
    return out


CORRUPTION_FNS: dict[str, Callable[..., torch.Tensor]] = {
    "gaussian_noise": apply_gaussian_noise,
    "gaussian_blur": apply_gaussian_blur,
    "motion_blur": apply_motion_blur,
    "brightness": apply_brightness,
    "contrast": apply_contrast,
    "jpeg_compression": apply_jpeg_compression,
    "salt_and_pepper": apply_salt_and_pepper,
}


def apply_corruption(
    image: torch.Tensor,
    corruption_idx: int,
    severity: int,
    rng: np.random.Generator | np.random.RandomState | None = None,
) -> torch.Tensor:
    if not 0 <= corruption_idx < NUM_CORRUPTIONS:
        raise ValueError(f"Unknown corruption index {corruption_idx}")
    if not 1 <= severity <= NUM_SEVERITIES:
        raise ValueError(f"severity must be in [1, {NUM_SEVERITIES}]")
    name = CORRUPTION_NAMES[corruption_idx]
    return CORRUPTION_FNS[name](image, severity, rng=_as_rng(rng))
