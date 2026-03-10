from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from skimage import color

import colorizers

ModelName = Literal["eccv16", "siggraph17"]


@dataclass
class ModelWrapper:
    """Loads and runs a Richard Zhang colorization model on CPU or CUDA."""

    model_name: ModelName
    device: torch.device

    def __post_init__(self) -> None:
        self.model = self._load_model(self.model_name)
        self.model.eval()
        self.model.to(self.device)

    def _load_model(self, model_name: ModelName) -> torch.nn.Module:
        # `colorizers` package exposes model constructors for ECCV16 and SIGGRAPH17.
        if model_name == "eccv16":
            return colorizers.eccv16()
        return colorizers.siggraph17()

    def switch_device(self, device: torch.device) -> None:
        """Move model to a new device, used for CUDA -> CPU fallback."""
        self.device = device
        self.model.to(self.device)
        self.model.eval()

    def colorize_from_l_channel(self, l_channel_0_100: np.ndarray) -> np.ndarray:
        """Return colorized BGR image from an L channel in range [0, 100]."""
        tens_l = torch.from_numpy(l_channel_0_100).float().unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            pred_ab = self.model(tens_l)

        return self._reconstruct_bgr(l_channel_0_100, pred_ab)

    @staticmethod
    def extract_l_channel(frame_bgr: np.ndarray) -> np.ndarray:
        """Convert BGR to LAB and return the L channel scaled to [0, 100]."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        lab = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        return lab[:, :, 0] * (100.0 / 255.0)

    @staticmethod
    def l_to_grayscale_bgr(l_channel_0_100: np.ndarray) -> np.ndarray:
        """Convert [0,100] L channel to displayable grayscale BGR image."""
        gray_u8 = np.clip((l_channel_0_100 * (255.0 / 100.0)), 0, 255).astype(np.uint8)
        return cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _reconstruct_bgr(l_channel_0_100: np.ndarray, pred_ab: torch.Tensor) -> np.ndarray:
        """Merge L with model-predicted AB and convert LAB -> RGB/BGR."""
        h, w = l_channel_0_100.shape[:2]

        # Upsample predicted AB to the original frame size before reconstruction.
        pred_ab_up = F.interpolate(pred_ab, size=(h, w), mode="bilinear", align_corners=False)
        ab_np = pred_ab_up[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)

        lab = np.concatenate((l_channel_0_100[..., None], ab_np), axis=2)

        # skimage expects LAB where L is [0,100], A/B roughly [-128,127].
        rgb_float = color.lab2rgb(lab)
        rgb_u8 = np.clip(rgb_float * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
