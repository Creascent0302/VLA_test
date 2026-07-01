"""
Episode runner: connects environment, policy, and memory into a full evaluation loop.

Key responsibilities:
  - Per-episode reset of env, policy, and memory
  - Stuck/loop detection with corrective action injection
  - Progress logging
  - Recording trajectories to disk (optional, for replay/visualisation)
"""

from __future__ import annotations
import time
import logging
import os
import json
import numpy as np
from pathlib import Path
from typing import Optional

from ..envs.base_env import BaseEnv, NavAction
from ..policies.base_policy import BasePolicy
from ..memory.episodic import EpisodicMemory
from .metrics import EvalMetrics, EpisodeResult

logger = logging.getLogger(__name__)


class EpisodeRunner:

    def __init__(
        self,
        env: BaseEnv,
        policy: BasePolicy,
        max_episodes: int = 100,
        save_dir: Optional[str] = None,
        stuck_window: int = 8,       # if same action repeated N times, inject corrective action
        verbose: bool = True,
    ):
        self._env = env
        self._policy = policy
        self._max_episodes = max_episodes
        self._save_dir = Path(save_dir) if save_dir else None
        self._stuck_window = stuck_window
        self._verbose = verbose
        self._memory = EpisodicMemory(max_frames=30)

        # --- Escape state machine (replaces the old ping-pong injection) ---
        self._escape_queue: list[NavAction] = []   # queued hardcoded escape actions
        self._escape_dir = NavAction.TURN_LEFT     # alternates each escape
        self._consecutive_escapes = 0              # escalates maneuver size on repeats

        if self._save_dir:
            self._save_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> EvalMetrics:
        metrics = EvalMetrics()

        for ep in range(self._max_episodes):
            result = self._run_episode(ep)
            metrics.add(result)

            if self._verbose:
                logger.info(
                    "ep %3d/%d | %s | spl=%.3f | NE=%.2fm | %d steps | %.1fs",
                    ep + 1,
                    self._max_episodes,
                    "✓" if result.success else "✗",
                    result.spl,
                    result.distance_to_goal,
                    result.steps,
                    result.total_time_s,
                )
                logger.info("Running: %s", metrics.summary())

        return metrics

    # ------------------------------------------------------------------
    def _run_episode(self, ep_idx: int) -> EpisodeResult:
        obs = self._env.reset()
        self._policy.reset()
        self._memory.reset()
        self._escape_queue = []
        self._consecutive_escapes = 0

        trajectory: list[dict] = []
        t_start = time.time()
        done = False
        final_info: dict = {}

        while not done:
            # -- Stuck detection: inject a corrective rotation if looping
            action = self._get_action_with_unstuck(obs)

            self._memory.add(obs, action)

            # Optionally save frame
            if self._save_dir:
                trajectory.append({
                    "step": obs.step,
                    "action": action.to_text(),
                    "goal": obs.goal_text,
                })

            obs, reward, done, info = self._env.step(action)
            final_info = info

        elapsed = time.time() - t_start

        if self._save_dir:
            ep_file = self._save_dir / f"ep_{ep_idx:04d}.json"
            with open(ep_file, "w") as f:
                json.dump(
                    {
                        "episode": ep_idx,
                        "success": final_info.get("success", False),
                        "spl": final_info.get("spl", 0.0),
                        "distance_to_goal": final_info.get("distance_to_goal", -1),
                        "steps": obs.step,
                        "trajectory": trajectory,
                    },
                    f,
                    indent=2,
                )

        return EpisodeResult(
            success=bool(final_info.get("success", False)),
            spl=float(final_info.get("spl", 0.0)),
            distance_to_goal=float(final_info.get("distance_to_goal", -1)),
            steps=obs.step,
            total_time_s=elapsed,
        )

    def _get_action_with_unstuck(self, obs) -> NavAction:
        """
        Ask the policy for an action, but if the agent is stuck, run a *committed*
        escape maneuver instead.

        The old code injected the opposite of the last turn every step. That created
        a net-zero TURN_LEFT/TURN_RIGHT ping-pong: the agent spun in place forever,
        the view kept repeating, loop_detected() stayed true, and it never escaped —
        which is exactly the failure seen in the trajectory logs (SR=0).

        The fix: when stuck is first detected, queue a multi-step maneuver
        (rotate a fixed direction for several steps, THEN drive forward several
        steps) and execute it to completion. A sustained turn + forward physically
        relocates the agent and changes the view, which actually breaks the loop.
        Direction alternates and magnitude escalates if escapes keep happening.
        """
        # If a maneuver is in progress, execute it to completion (no VLM call).
        if self._escape_queue:
            return self._escape_queue.pop(0)

        action = self._policy.act(obs)

        stuck = self._memory.is_physically_stuck() or self._memory.is_stuck(self._stuck_window)
        loop = self._memory.loop_detected()
        if stuck or loop:
            self._consecutive_escapes += 1
            n_turn = 2 + self._consecutive_escapes      # escalate rotation on repeats
            n_forward = 3
            turn = self._escape_dir
            self._escape_queue = [turn] * n_turn + [NavAction.FORWARD] * n_forward
            # Alternate direction so the next escape doesn't fail the same way.
            self._escape_dir = (NavAction.TURN_RIGHT if self._escape_dir == NavAction.TURN_LEFT
                                else NavAction.TURN_LEFT)
            logger.debug("Stuck/loop detected — escape maneuver: %d×%s + %d×FORWARD",
                         n_turn, turn.to_text(), n_forward)
            return self._escape_queue.pop(0)

        # Healthy navigation — let the escape escalation decay back down.
        self._consecutive_escapes = max(0, self._consecutive_escapes - 1)
        return action
