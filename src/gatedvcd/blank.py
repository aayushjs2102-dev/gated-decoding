"""Blank / corrupted images for the second branch.

Image-space variants (made before the processor):
  black  - all-black image of the same size
  gray   - mid-gray image
  noise  - uniform random pixels
Pixel-tensor variants (applied after the processor, to `pixel_values`):
  zeros     - all-zero pixel_values, i.e. the dataset-mean colour after normalisation
  vcd_noise - diffusion noise as in the VCD paper (noise_step=500 of 1000)
No image at all:
  text_only - the same prompt with the image removed: the pure language prior
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

IMAGE_BLANKS = ("black", "gray", "noise")
TENSOR_BLANKS = ("zeros", "vcd_noise")
TEXT_BLANKS = ("text_only",)
BLANKS = IMAGE_BLANKS + TENSOR_BLANKS + TEXT_BLANKS


def make_blank_image(image: Image.Image, kind: str, seed: int = 0) -> Image.Image:
    w, h = image.size
    if kind == "black":
        return Image.new("RGB", (w, h), (0, 0, 0))
    if kind == "gray":
        return Image.new("RGB", (w, h), (128, 128, 128))
    if kind == "noise":
        rng = np.random.default_rng(seed)
        return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    raise ValueError(f"{kind!r} is not an image-space blank; use one of {IMAGE_BLANKS}")


def add_diffusion_noise(pixel_values: torch.Tensor, noise_step: int = 500, seed: int = 0) -> torch.Tensor:
    """Forward diffusion q(x_t | x_0), following the VCD reference implementation."""
    betas = torch.sigmoid(torch.linspace(-6, 6, 1000)) * (0.5e-2 - 1e-5) + 1e-5
    alpha_bar = torch.cumprod(1 - betas, dim=0)[noise_step]
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(pixel_values.shape, generator=gen).to(pixel_values)
    return alpha_bar.sqrt() * pixel_values + (1 - alpha_bar).sqrt() * noise


def blank_pixel_values(pixel_values: torch.Tensor, kind: str, seed: int = 0) -> torch.Tensor:
    if kind == "zeros":
        return torch.zeros_like(pixel_values)
    if kind == "vcd_noise":
        return add_diffusion_noise(pixel_values, seed=seed)
    raise ValueError(f"{kind!r} is not a tensor-space blank; use one of {TENSOR_BLANKS}")
