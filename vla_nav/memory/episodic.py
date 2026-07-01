"""
Episodic memory for navigation agents.

Stores (rgb, action) pairs from the current episode.
Used to:
  1. Detect loops (same image seen repeatedly → rotate more)
  2. Provide context to the VLM ("you have been turning left 5 times, try a different direction")
  3. (Future) Build topological map for long-horizon navigation
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

from ..envs.base_env import Observation, NavAction


@dataclass
class MemoryFrame:
    rgb: np.ndarray          # (H, W, 3)
    action: Optional[NavAction]
    step: int
    goal_text: str
    position: Optional[np.ndarray] = None   # (x, y, z) world coords, if available


class EpisodicMemory:

    def __init__(self, max_frames: int = 20):
        self._max_frames = max_frames
        self._frames: list[MemoryFrame] = []

    def reset(self):
        self._frames = []

    def add(self, obs: Observation, action: Optional[NavAction] = None):
        frame = MemoryFrame(
            rgb=obs.rgb.copy(),
            action=action,
            step=obs.step,
            goal_text=obs.goal_text,
            position=None if obs.position is None else np.asarray(obs.position, dtype=float).copy(),
        )
        self._frames.append(frame)
        if len(self._frames) > self._max_frames:
            self._frames.pop(0)

    def action_history(self) -> list[str]:
        return [f.action.to_text() for f in self._frames if f.action is not None]

    def is_stuck(self, window: int = 6) -> bool:
        """
        True if the agent repeated the same *rotation* for `window` steps (spinning
        in place). NOTE: repeated FORWARD is NOT stuck — going straight down a
        corridor is correct, so we deliberately exclude it here.
        """
        hist = self.action_history()
        if len(hist) < window:
            return False
        recent = hist[-window:]
        return len(set(recent)) == 1 and recent[0] in ("TURN_LEFT", "TURN_RIGHT")

    def is_physically_stuck(self, window: int = 8, min_move: float = 0.3) -> bool:
        """
        Primary, robust stuck detector: True if the agent has barely moved over the
        last `window` steps (spinning in place or bumping a wall). Requires position;
        returns False if positions are unavailable (e.g. real robot without odometry),
        in which case loop_detected() is the fallback trigger.
        """
        frames = [f for f in self._frames if f.position is not None]
        if len(frames) < window:
            return False
        recent = frames[-window:]
        p0 = recent[0].position
        max_disp = max(float(np.linalg.norm(f.position - p0)) for f in recent)
        return max_disp < min_move

    def loop_detected(self, similarity_threshold: float = 0.95, window: int = 10) -> bool:
        """
        Lightweight visual loop detection via mean pixel distance.
        Returns True if the current frame looks very similar to a frame
        from >5 steps ago (suggesting the agent is circling).
        """
        if len(self._frames) < 6:
            return False
        current_rgb = self._frames[-1].rgb.astype(float)
        for frame in self._frames[-window:-5]:
            diff = np.abs(current_rgb - frame.rgb.astype(float)).mean() / 255.0
            similarity = 1.0 - diff
            if similarity > similarity_threshold:
                return True
        return False

    def __len__(self) -> int:
        return len(self._frames)
