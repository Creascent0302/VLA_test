"""
Dependency-free simple grid environment for policy testing.

Uses pygame (already installed) to render an egocentric first-person view
via simple raycasting. No Habitat needed — lets you verify policy logic
and the VLM inference pipeline before installing Habitat.

The world is a simple 8×8 grid. The agent navigates to find a goal object
placed in a random cell. Walls are drawn as solid-color planes.
"""

from __future__ import annotations
import math
import random
import numpy as np
from typing import Tuple, Optional
import pygame
import pygame.surfarray

from .base_env import BaseEnv, Observation, NavAction

# --- World definition ---------------------------------------------------
# 'W' = wall, '.' = floor, 'G' = possible goal location
_DEFAULT_MAP = [
    "WWWWWWWW",
    "W......W",
    "W.WW...W",
    "W......W",
    "W..WW..W",
    "W......W",
    "W......W",
    "WWWWWWWW",
]

_GOAL_OBJECTS = ["chair", "table", "plant", "sofa", "monitor", "sink"]

_WALL_COLOR = (100, 120, 160)
_FLOOR_COLOR = (60, 60, 60)
_CEIL_COLOR = (180, 180, 200)
_GOAL_COLOR = (255, 80, 80)

# Raycaster settings
_W, _H = 320, 240      # render resolution
_FOV = math.pi / 3     # 60° horizontal FOV
_MAX_DEPTH = 10.0


class SimpleGridEnv(BaseEnv):
    """
    8×8 grid world with raycasted first-person RGB view.
    Zero dependencies beyond pygame (already in qwen env).
    """

    def __init__(
        self,
        grid: Optional[list[str]] = None,
        max_steps: int = 200,
        render: bool = False,
    ):
        self._grid = grid or _DEFAULT_MAP
        self._rows = len(self._grid)
        self._cols = len(self._grid[0])
        self._max_steps = max_steps
        self._render_display = render

        pygame.init()
        if render:
            self._screen = pygame.display.set_mode((_W, _H))
        else:
            self._screen = pygame.Surface((_W, _H))

        self._step_count = 0
        self._pos: np.ndarray = np.zeros(2)   # (x, y) continuous
        self._angle: float = 0.0              # radians
        self._goal_cell: Tuple[int, int] = (1, 1)
        self._goal_text: str = "chair"
        self._initial_dist: float = 0.0

    # ------------------------------------------------------------------
    def reset(self) -> Observation:
        self._step_count = 0
        floor_cells = [
            (r, c)
            for r in range(self._rows)
            for c in range(self._cols)
            if self._grid[r][c] == "."
        ]
        random.shuffle(floor_cells)
        # place agent and goal in distinct cells
        agent_cell = floor_cells[0]
        goal_cell = floor_cells[-1]
        self._pos = np.array([agent_cell[1] + 0.5, agent_cell[0] + 0.5], dtype=float)
        self._angle = random.uniform(0, 2 * math.pi)
        self._goal_cell = goal_cell
        self._goal_text = f"find the {random.choice(_GOAL_OBJECTS)}"
        self._initial_dist = self._dist_to_goal()
        return self._make_obs()

    def step(self, action: NavAction) -> Tuple[Observation, float, bool, dict]:
        if action == NavAction.FORWARD:
            step_size = 0.3
            nx = self._pos[0] + math.cos(self._angle) * step_size
            ny = self._pos[1] + math.sin(self._angle) * step_size
            if self._is_free(nx, ny):
                self._pos = np.array([nx, ny])
        elif action == NavAction.TURN_LEFT:
            self._angle -= math.pi / 6   # 30°
        elif action == NavAction.TURN_RIGHT:
            self._angle += math.pi / 6

        self._step_count += 1
        dist = self._dist_to_goal()
        success = action == NavAction.STOP and dist < 1.5

        # SPL
        if self._initial_dist > 0:
            spl = float(success) * self._initial_dist / max(
                self._initial_dist, self._step_count * 0.3
            )
        else:
            spl = 0.0

        done = success or (action == NavAction.STOP) or (self._step_count >= self._max_steps)
        info = {
            "success": success,
            "spl": spl,
            "distance_to_goal": dist,
            "step": self._step_count,
        }
        obs = self._make_obs()
        obs.step = self._step_count
        return obs, float(success), done, info

    def close(self):
        pygame.quit()

    @property
    def max_steps(self) -> int:
        return self._max_steps

    # ------------------------------------------------------------------
    def _make_obs(self) -> Observation:
        rgb = self._render_view()
        return Observation(
            rgb=rgb,
            goal_text=self._goal_text,
            step=self._step_count,
            position=np.array([self._pos[0], 0.0, self._pos[1]]),
            heading=self._angle,
        )

    def _render_view(self) -> np.ndarray:
        """Simple DDA raycaster — renders a (H, W, 3) uint8 image."""
        surf = self._screen
        surf.fill(_CEIL_COLOR, (0, 0, _W, _H // 2))
        surf.fill(_FLOOR_COLOR, (0, _H // 2, _W, _H // 2))

        gx, gy = self._goal_cell[1] + 0.5, self._goal_cell[0] + 0.5

        for col in range(_W):
            ray_angle = self._angle - _FOV / 2 + (_FOV * col / _W)
            dist, hit_goal = self._cast_ray(ray_angle, gx, gy)

            wall_h = int(_H / max(dist, 0.01))
            color = _GOAL_COLOR if hit_goal else _WALL_COLOR
            shade = max(0.3, 1.0 - dist / _MAX_DEPTH)
            shaded = tuple(int(c * shade) for c in color)

            top = max(0, _H // 2 - wall_h // 2)
            bot = min(_H, _H // 2 + wall_h // 2)
            pygame.draw.line(surf, shaded, (col, top), (col, bot))

        # Draw goal indicator (text) if within view
        dist_to_goal = self._dist_to_goal()
        if dist_to_goal < 2.5:
            font = pygame.font.SysFont(None, 24)
            label = self._goal_text.split()[-1].upper()
            text_surf = font.render(label, True, (255, 255, 80))
            surf.blit(text_surf, (_W // 2 - 20, 10))

        if self._render_display:
            pygame.display.flip()

        arr = pygame.surfarray.array3d(surf)
        return np.transpose(arr, (1, 0, 2)).astype(np.uint8)

    def _cast_ray(self, angle: float, gx: float, gy: float) -> Tuple[float, bool]:
        """DDA raycaster. Returns (distance, hit_goal_object)."""
        rx, ry = math.cos(angle), math.sin(angle)
        x, y = self._pos[0], self._pos[1]

        for _ in range(int(_MAX_DEPTH * 10)):
            x += rx * 0.05
            y += ry * 0.05
            ci, cj = int(y), int(x)
            if not (0 <= ci < self._rows and 0 <= cj < self._cols):
                break
            if self._grid[ci][cj] == "W":
                dist = math.hypot(x - self._pos[0], y - self._pos[1])
                return dist, False
            # Check if ray is near goal object
            if abs(x - gx) < 0.4 and abs(y - gy) < 0.4:
                dist = math.hypot(x - self._pos[0], y - self._pos[1])
                return dist, True
        return _MAX_DEPTH, False

    def _is_free(self, x: float, y: float) -> bool:
        ci, cj = int(y), int(x)
        if not (0 <= ci < self._rows and 0 <= cj < self._cols):
            return False
        return self._grid[ci][cj] != "W"

    def _dist_to_goal(self) -> float:
        gx = self._goal_cell[1] + 0.5
        gy = self._goal_cell[0] + 0.5
        return math.hypot(self._pos[0] - gx, self._pos[1] - gy)
