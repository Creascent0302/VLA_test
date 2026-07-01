"""
Habitat-Sim ObjectNav environment wrapper (habitat-lab 0.3.x / hydra).

Design choices:
  - We DON'T ship a hand-written hydra config. We load habitat-lab's *packaged*
    ObjectNav-HM3D benchmark config and apply overrides, which is far more robust
    across 0.3.x minor versions than reproducing the full config tree ourselves.
  - Overrides are applied defensively (each in its own try/except) so a renamed key
    in a particular minor version degrades to a warning instead of a hard crash.
  - Exposes the project-wide clean (Observation, NavAction) interface, including the
    pose contract the spatial memory needs: heading with forward=(cos h, sin h) in
    (x, z) and h increasing when turning RIGHT.

Install (see scripts/install_habitat.sh) and data (see scripts/download_hm3d.sh).

VERIFY-ON-LIVE-INSTALL spots are marked with  # [VERIFY]  — these are the 2-3 places
most likely to need a one-line tweak once Habitat is actually installed here.
"""

from __future__ import annotations
import math
import logging
import numpy as np
from typing import Tuple, Optional

from .base_env import BaseEnv, Observation, NavAction, Goal

logger = logging.getLogger(__name__)

try:
    import habitat
    from habitat.sims.habitat_simulator.actions import HabitatSimActions
    _HABITAT_AVAILABLE = True
except Exception:
    _HABITAT_AVAILABLE = False


_OBJECTNAV_CONFIG = "benchmark/nav/objectnav/objectnav_hm3d.yaml"


class HabitatObjectNavEnv(BaseEnv):
    def __init__(
        self,
        config_path: str = _OBJECTNAV_CONFIG,
        split: str = "val_mini",
        max_steps: int = 500,
        rgb_hw: Tuple[int, int] = (480, 640),
        hfov: int = 79,
        turn_angle: int = 30,
        forward_step: float = 0.25,
        data_path: Optional[str] = None,     # override dataset .json.gz path template
        scenes_dir: Optional[str] = None,    # override scene_datasets dir
    ):
        if not _HABITAT_AVAILABLE:
            raise ImportError(
                "habitat is not installed. Run scripts/install_habitat.sh, then "
                "scripts/download_hm3d.sh for the dataset."
            )
        # Use the packaged benchmark config name unless the caller passes a custom one.
        cfg_name = config_path or _OBJECTNAV_CONFIG
        config = habitat.get_config(cfg_name)

        with habitat.config.read_write(config):
            sim = config.habitat.simulator
            self._try(lambda: setattr(config.habitat.dataset, "split", split), "dataset.split")
            if data_path:
                self._try(lambda: setattr(config.habitat.dataset, "data_path", data_path), "dataset.data_path")
            if scenes_dir:
                self._try(lambda: setattr(config.habitat.dataset, "scenes_dir", scenes_dir), "dataset.scenes_dir")
            self._try(lambda: setattr(sim, "turn_angle", int(turn_angle)), "turn_angle")
            self._try(lambda: setattr(sim, "forward_step_size", float(forward_step)), "forward_step_size")
            # Sensor resolution / FOV (RGB + Depth on the main agent).
            self._set_sensors(sim, rgb_hw, hfov)
            self._try(lambda: setattr(config.habitat.environment, "max_episode_steps", int(max_steps)),
                      "max_episode_steps")

        self._env = habitat.Env(config=config)
        self._max_steps = max_steps
        self._step_count = 0
        self._initial_geo: Optional[float] = None

    # ------------------------------------------------------------------
    @staticmethod
    def _try(fn, what):
        try:
            fn()
        except Exception as e:
            logger.warning("Habitat config override failed for %s: %s", what, e)

    def _set_sensors(self, sim, rgb_hw, hfov):
        h, w = rgb_hw
        try:
            agent = sim.agents[list(sim.agents.keys())[0]]          # usually "main_agent"  # [VERIFY]
            for name in ("rgb_sensor", "depth_sensor"):
                if name in agent.sim_sensors:
                    s = agent.sim_sensors[name]
                    self._try(lambda s=s: setattr(s, "height", int(h)), f"{name}.height")
                    self._try(lambda s=s: setattr(s, "width", int(w)), f"{name}.width")
                    self._try(lambda s=s: setattr(s, "hfov", int(hfov)), f"{name}.hfov")
        except Exception as e:
            logger.warning("Could not set Habitat sensors: %s", e)

    # ------------------------------------------------------------------
    def reset(self) -> Observation:
        obs = self._env.reset()
        self._step_count = 0
        self._initial_geo = self._env.get_metrics().get("distance_to_goal")
        return self._make_obs(obs)

    def step(self, action: NavAction) -> Tuple[Observation, float, bool, dict]:
        obs = self._env.step(self._to_habitat_action(action))
        self._step_count += 1
        m = self._env.get_metrics()
        success = bool(m.get("success", False))
        spl = float(m.get("spl", 0.0))
        dist = float(m.get("distance_to_goal", float("inf")))
        done = success or (action == NavAction.STOP) or self._env.episode_over \
            or (self._step_count >= self._max_steps)
        info = {"success": success, "spl": spl, "distance_to_goal": dist, "step": self._step_count}
        nav_obs = self._make_obs(obs)
        nav_obs.step = self._step_count
        return nav_obs, (1.0 if success else 0.0), done, info

    def close(self):
        self._env.close()

    @property
    def max_steps(self) -> int:
        return self._max_steps

    # --- accessors for tools that need the raw sim (e.g. expert data collection) ---
    @property
    def sim(self):
        return self._env.sim

    @property
    def current_episode(self):
        return self._env.current_episode

    # ------------------------------------------------------------------
    @staticmethod
    def _to_habitat_action(action: NavAction) -> int:
        return {
            NavAction.STOP: HabitatSimActions.stop,
            NavAction.FORWARD: HabitatSimActions.move_forward,
            NavAction.TURN_LEFT: HabitatSimActions.turn_left,
            NavAction.TURN_RIGHT: HabitatSimActions.turn_right,
        }[action]

    def _goal_category(self) -> str:
        # habitat-lab ObjectNav episodes carry the category name directly.
        cat = getattr(self._env.current_episode, "object_category", None)
        return cat if cat else "object"

    def _agent_pose(self) -> Tuple[np.ndarray, Optional[float]]:
        state = self._env.sim.get_agent_state()
        pos = np.array([state.position[0], state.position[1], state.position[2]], dtype=float)
        heading = None
        try:
            q = state.rotation
            # forward = R(q) @ (0,0,-1); heading in the (x,z) ground plane.
            if hasattr(q, "w"):       # np.quaternion
                w, x, y, z = q.w, q.x, q.y, q.z
            else:                     # array-like [x,y,z,w] or [w,x,y,z]
                arr = np.asarray(q, float)
                w, x, y, z = (arr[3], arr[0], arr[1], arr[2]) if arr.shape[0] == 4 else (1, 0, 0, 0)
            # rotate (0,0,-1) by quaternion
            fx = -2 * (x * z + w * y)
            fz = -(1 - 2 * (x * x + y * y))
            heading = math.atan2(fz, fx)   # [VERIFY] flip sign if map left/right is mirrored
        except Exception as e:
            logger.debug("heading extraction failed: %s", e)
        return pos, heading

    def _make_obs(self, hab_obs: dict) -> Observation:
        rgb = np.asarray(hab_obs["rgb"], dtype=np.uint8)
        depth = hab_obs.get("depth", None)
        if depth is not None:
            depth = np.asarray(depth, dtype=np.float32)
            if depth.ndim == 3:
                depth = depth.squeeze(-1)
        category = self._goal_category()
        pos, heading = self._agent_pose()
        goal = Goal.object_goal(category)
        return Observation(
            rgb=rgb, goal_text=goal.text, goal=goal,
            depth=depth, position=pos, heading=heading, step=self._step_count,
        )
