"""
Monocular depth via Depth Anything V2 (Pillar 3, secondary cue only).

IMPORTANT design note: we deliberately use depth as a *relative proximity* signal,
NOT a metric map. Monocular depth has unsolved scale ambiguity, so building metric
occupancy from it is unreliable (this is exactly the "深度不准" problem). We therefore
expose `proximity(rgb) -> [0,1]` where 1 = nearest, and use it only for:
  - "is something very close ahead?" safety / STOP distance gate
  - ranking candidate directions by how far they are clear

Model: depth-anything/Depth-Anything-V2-Small-hf  (downloaded on first use).
Set perception.depth.enabled=false in config to skip entirely (planner still works).
"""

from __future__ import annotations
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)


class MonocularDepth:
    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str = "cuda:0",
        enabled: bool = True,
    ):
        self.enabled = enabled
        self._model_id = model_id
        self._device = device
        self._model = None
        self._processor = None
        self._load_failed = False

    # ------------------------------------------------------------------
    def _lazy_load(self) -> bool:
        """Load the model on first use. Returns True if usable."""
        if self._model is not None:
            return True
        if self._load_failed or not self.enabled:
            return False
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            logger.info("Loading Depth Anything V2 (%s) ...", self._model_id)
            self._processor = AutoImageProcessor.from_pretrained(self._model_id)
            self._model = AutoModelForDepthEstimation.from_pretrained(self._model_id).to(self._device)
            self._model.eval()
            self._torch = torch
            logger.info("Depth model ready on %s", self._device)
            return True
        except Exception as e:  # missing model / offline / OOM — degrade gracefully
            logger.warning("Depth Anything unavailable (%s); continuing without depth.", e)
            self._load_failed = True
            return False

    # ------------------------------------------------------------------
    def proximity(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        """
        Returns an (H, W) float32 proximity map in [0, 1], 1 = nearest, or None if
        depth is disabled/unavailable. RELATIVE only — do not treat as metres.
        """
        if not self._lazy_load():
            return None
        from PIL import Image
        torch = self._torch
        pil = Image.fromarray(rgb)
        inputs = self._processor(images=pil, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            pred = self._model(**inputs).predicted_depth  # (1, h, w), affine-invariant inverse depth
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=rgb.shape[:2], mode="bicubic", align_corners=False
        ).squeeze().float().cpu().numpy()
        # Depth Anything outputs LARGER = NEARER (disparity-like). Normalise to [0,1].
        lo, hi = float(pred.min()), float(pred.max())
        if hi - lo < 1e-6:
            return np.zeros(rgb.shape[:2], dtype=np.float32)
        prox = (pred - lo) / (hi - lo)
        return prox.astype(np.float32)
