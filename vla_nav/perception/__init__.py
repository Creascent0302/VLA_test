"""
Perception layer (Pillar 3 — RGB-first).

Lesson from VLMnav: noisy monocular depth point-estimates HURT navigation
(~10% SR drop), while a traversability/segmentation mask is nearly as good as
perfect depth (~3% drop). So here depth is used ONLY for coarse obstacle
proximity, and traversability is the primary signal for candidate filtering.

Everything in this package is OPTIONAL and lazily loaded: the planner runs with
just the VLM if perception is disabled, and these modules only enhance it.
"""

from .depth import MonocularDepth
from .traversability import Traversability

__all__ = ["MonocularDepth", "Traversability"]
