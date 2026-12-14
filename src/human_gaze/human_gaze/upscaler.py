"""Optional learned super-resolution of the head crop before the eye stage
(MediaPipe gating + MobileGaze), for cameras where eyes are only ~10 px
wide (the R1's 146 deg eye camera at 4-5 m) - docs/context/gaze.md,
"Head-crop upscaling".

Any single-image SR checkpoint `spandrel` can load (SwinIR, Real-ESRGAN,
HAT, ...). Off unless a model path is given. Not a face-restoration model on
purpose: GFPGAN/CodeFormer-style priors draw plausible eyes, which is
exactly the detail gaze is read from.
"""

import numpy as np


class CropUpscaler:
    def __init__(self, model_path: str, device: str = "cpu", half: bool = False):
        import torch
        from spandrel import ImageModelDescriptor, ModelLoader

        model = ModelLoader(device=device).load_from_file(model_path)
        if not isinstance(model, ImageModelDescriptor):
            raise ValueError(f"{model_path} is not a single-image model")
        model.model.eval()
        if half and model.supports_half:
            model.model.half()
        self._torch = torch
        self._model = model
        self._device = device
        self._half = half and model.supports_half
        self.scale = int(model.scale)
        self.name = f"{model.architecture.name} x{self.scale}"

    def __call__(self, crop_bgr: np.ndarray) -> np.ndarray:
        """uint8 BGR HxWx3 -> uint8 BGR (scale*H)x(scale*W)x3."""
        torch = self._torch
        rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self._device)
        x = x.half() if self._half else x.float()
        with torch.inference_mode():
            y = self._model(x / 255.0)
        y = (y.clamp(0.0, 1.0) * 255.0).round().byte()[0].permute(1, 2, 0).cpu().numpy()
        return np.ascontiguousarray(y[:, :, ::-1])
