"""CropUpscaler (optional head-crop super-resolution): loads a spandrel
checkpoint and returns a scale-times-larger uint8 BGR crop. Skipped where
spandrel or the cached weights aren't installed."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("spandrel")

from human_gaze.upscaler import CropUpscaler  # noqa: E402

WEIGHTS = Path.home() / ".cache" / "human_gaze" / "sr" / "RealESRGAN_x4plus.pth"


@pytest.mark.skipif(not WEIGHTS.exists(), reason="SR weights not downloaded")
def test_upscales_bgr_crop_by_model_scale():
    up = CropUpscaler(str(WEIGHTS), device="cpu")
    crop = np.zeros((10, 14, 3), np.uint8)
    crop[:, :, 2] = 200  # red in BGR
    out = up(crop)
    assert up.scale == 4
    assert out.shape == (40, 56, 3) and out.dtype == np.uint8
    # channel order kept: still red-dominant, not swapped to blue
    assert out[..., 2].mean() > out[..., 0].mean() + 100
