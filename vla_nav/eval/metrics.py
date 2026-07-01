"""
Standard navigation evaluation metrics.

SR   — Success Rate: fraction of episodes where the agent called STOP
       within 1m of the goal (after Habitat's success check).
SPL  — Success weighted by Path Length: SR penalised for long paths.
       SPL = (1/N) Σ [success_i * L_i / max(L_i, p_i)]
       where L_i = shortest path, p_i = actual path taken.
NE   — Navigation Error: mean geodesic distance to goal at episode end.
       Lower is better; 0 = perfect. Useful even when SR=0.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List


@dataclass
class EpisodeResult:
    success: bool
    spl: float
    distance_to_goal: float   # metres at episode end
    steps: int
    total_time_s: float       # wall clock seconds for the episode


@dataclass
class EvalMetrics:
    episodes: List[EpisodeResult] = field(default_factory=list)

    def add(self, result: EpisodeResult):
        self.episodes.append(result)

    @property
    def n(self) -> int:
        return len(self.episodes)

    @property
    def sr(self) -> float:
        if not self.episodes:
            return 0.0
        return sum(e.success for e in self.episodes) / len(self.episodes)

    @property
    def spl(self) -> float:
        if not self.episodes:
            return 0.0
        return sum(e.spl for e in self.episodes) / len(self.episodes)

    @property
    def ne(self) -> float:
        """Mean Navigation Error (metres)."""
        if not self.episodes:
            return float("inf")
        return sum(e.distance_to_goal for e in self.episodes) / len(self.episodes)

    @property
    def avg_steps(self) -> float:
        if not self.episodes:
            return 0.0
        return sum(e.steps for e in self.episodes) / len(self.episodes)

    @property
    def avg_time_s(self) -> float:
        if not self.episodes:
            return 0.0
        return sum(e.total_time_s for e in self.episodes) / len(self.episodes)

    def summary(self) -> str:
        return (
            f"Episodes: {self.n} | "
            f"SR: {self.sr:.3f} | "
            f"SPL: {self.spl:.3f} | "
            f"NE: {self.ne:.2f}m | "
            f"Avg steps: {self.avg_steps:.1f} | "
            f"Avg time: {self.avg_time_s:.1f}s/ep"
        )

    def per_episode_log(self) -> str:
        lines = ["ep | succ | spl   | NE(m) | steps | time(s)"]
        for i, e in enumerate(self.episodes):
            lines.append(
                f"{i:3d} | {'✓' if e.success else '✗':4s} | "
                f"{e.spl:.3f} | {e.distance_to_goal:5.2f} | "
                f"{e.steps:5d} | {e.total_time_s:7.1f}"
            )
        return "\n".join(lines)
