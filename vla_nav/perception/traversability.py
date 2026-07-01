"""
Traversability / clearance estimation (Pillar 3, primary signal).

Turns whatever depth signal is available into directional *clearance* — "how far is
it clear ahead in each horizontal direction" — which is what the planner needs to
(a) filter out candidate directions that walk into a wall, (b) set how far to drive,
and (c) gate the STOP decision by how near the thing in front is.

Signal priority (all unified to proximity in [0,1], 1 = nearest):
  1. obs.depth        — metric ground-truth depth (Habitat sim) in metres
  2. monocular depth  — Depth Anything V2 relative proximity (if enabled)
  3. geometric prior  — no depth at all: a mild centre-favouring prior

With no depth the planner still works (the VLM avoids obstacles visually); clearance
just becomes a weak prior. This keeps the baseline runnable with only the VLM.
"""

from __future__ import annotations
from typing import Optional
import numpy as np

from .depth import MonocularDepth


def _resample(arr: np.ndarray, n: int) -> np.ndarray:
    """Linearly resample a 1-D array to length n."""
    if len(arr) == n:
        return arr.astype(float)
    xp = np.linspace(0, 1, len(arr))
    x = np.linspace(0, 1, n)
    return np.interp(x, xp, arr)


class Traversability:
    def __init__(self, depth: Optional[MonocularDepth] = None, max_range_m: float = 5.0):
        self._depth = depth
        self._max_range = max_range_m

    # ------------------------------------------------------------------
    def proximity_map(self, obs) -> Optional[np.ndarray]:
        """(H, W) float32 in [0,1], 1 = nearest. None if no depth signal available."""
        if obs.depth is not None:                       # metric (sim), metres
            d = np.asarray(obs.depth, dtype=float)
            return (1.0 - np.clip(d / self._max_range, 0.0, 1.0)).astype(np.float32)
        if self._depth is not None:                     # monocular estimate
            p = self._depth.proximity(obs.rgb)
            if p is not None:
                obs.est_depth = p                       # cache on obs for logging/overlay
                return p
        return None

    # ------------------------------------------------------------------
    def region_clearance(self, obs, n_bins: int = 5) -> np.ndarray:
        """
        Per horizontal bin (left -> right), clearance in [0,1], 1 = most clear/far.
        Used to filter & rank candidate directions.
        """
        prox = self.proximity_map(obs)
        if prox is None:
            # Geometric prior: centre a bit clearer than the edges, all moderately open.
            return _resample(np.array([0.6, 0.8, 1.0, 0.8, 0.6]), n_bins)
        h, w = prox.shape
        band = prox[int(h * 0.45):int(h * 0.90), :]     # lower-centre: where path obstacles appear
        cols = np.array_split(band, n_bins, axis=1)
        clearance = [1.0 - float(np.percentile(c, 90)) for c in cols]  # nearest stuff -> least clear
        return np.clip(np.asarray(clearance, dtype=float), 0.0, 1.0)

    # ------------------------------------------------------------------
    def center_proximity(self, obs) -> Optional[float]:
        """
        How near is whatever is straight ahead (centre patch)? Used as the STOP
        distance gate (Pillar 5). None if no depth signal.
        """
        prox = self.proximity_map(obs)
        if prox is None:
            return None
        h, w = prox.shape
        patch = prox[int(h * 0.35):int(h * 0.75), int(w * 0.35):int(w * 0.65)]
        return float(np.percentile(patch, 75))
