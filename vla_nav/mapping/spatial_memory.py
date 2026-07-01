"""
Coarse top-down exploration map (Pillar 4).

Sparse occupancy grid keyed by integer cells. Updated from agent pose +
per-direction clearance (from the perception layer). Produces:
  - text_summary(obs): a heading-relative description for the VLM prompt
  - thumbnail():        a small top-down RGB the VLM can optionally also see
  - frontiers():        unexplored boundaries, for frontier-directed exploration

Degrades gracefully: with no heading/clearance it still tracks the visited trail
(enough to detect revisits), and the summary says less rather than breaking.
"""

from __future__ import annotations
import math
from collections import Counter
from typing import Optional, List, Tuple
import numpy as np

Cell = Tuple[int, int]


class SpatialMemory:
    def __init__(self, cell_size: float = 0.25, max_range_m: float = 5.0, fov_deg: float = 79.0):
        self.cell = cell_size
        self._max_range = max_range_m
        self._fov = math.radians(fov_deg)
        self.reset()

    def reset(self):
        self._free: set[Cell] = set()
        self._occ: set[Cell] = set()
        self._visited: Counter = Counter()
        self._origin: Optional[np.ndarray] = None   # world (x,z) mapped to cell (0,0)
        self._agent_cell: Optional[Cell] = None
        self._heading: Optional[float] = None

    # ------------------------------------------------------------------
    def _ground_xy(self, position) -> np.ndarray:
        p = np.asarray(position, dtype=float)
        return np.array([p[0], p[2]])               # (x, z)

    def _to_cell(self, xy: np.ndarray) -> Cell:
        if self._origin is None:
            self._origin = xy.copy()
        d = (xy - self._origin) / self.cell
        return (int(round(d[0])), int(round(d[1])))

    def _cell_center_world(self, cell: Cell) -> np.ndarray:
        return self._origin + np.array(cell, dtype=float) * self.cell

    # ------------------------------------------------------------------
    def update(self, obs, clearance: Optional[np.ndarray] = None):
        """Fold one observation into the map."""
        if obs.position is None:
            return
        xy = self._ground_xy(obs.position)
        cell = self._to_cell(xy)
        self._agent_cell = cell
        self._heading = obs.heading
        self._free.add(cell)
        self._occ.discard(cell)
        self._visited[cell] += 1

        # Ray-mark free/occupied using clearance per FOV bin (if we have heading).
        if obs.heading is None or clearance is None or len(clearance) == 0:
            return
        n = len(clearance)
        for i, clr in enumerate(clearance):
            rel = -self._fov / 2 + self._fov * (i + 0.5) / n      # left -> right
            ang = obs.heading + rel
            direction = np.array([math.cos(ang), math.sin(ang)])
            reach = float(np.clip(clr, 0.0, 1.0)) * self._max_range
            steps = int(reach / self.cell)
            for s in range(1, steps + 1):
                fcell = self._to_cell(xy + direction * (s * self.cell))
                if fcell not in self._occ:
                    self._free.add(fcell)
            if clr < 0.9:                                          # something stopped the ray
                ocell = self._to_cell(xy + direction * (reach + self.cell))
                self._occ.add(ocell)
                self._free.discard(ocell)

    # ------------------------------------------------------------------
    def frontiers(self) -> List[Cell]:
        """Free cells adjacent to at least one unknown (never-seen) cell."""
        out = []
        for (i, j) in self._free:
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (i + di, j + dj)
                if nb not in self._free and nb not in self._occ:
                    out.append((i, j))
                    break
        return out

    def visit_count_here(self) -> int:
        return self._visited.get(self._agent_cell, 0) if self._agent_cell else 0

    # ------------------------------------------------------------------
    def _relative_bucket(self, target_world: np.ndarray, agent_world: np.ndarray) -> str:
        """Bucket a world point into left/front/right/behind relative to heading."""
        d = target_world - agent_world
        if np.linalg.norm(d) < 1e-6 or self._heading is None:
            return "front"
        h = self._heading
        fwd = np.array([math.cos(h), math.sin(h)])
        right = np.array([-math.sin(h), math.cos(h)])   # +angle = right (see pose contract)
        f, r = float(d @ fwd), float(d @ right)
        if f >= abs(r):
            return "front"
        if f <= -abs(r):
            return "behind"
        return "right" if r > 0 else "left"

    def text_summary(self, obs) -> str:
        """Heading-relative spatial context string for the VLM prompt."""
        if obs.position is None:
            return "Spatial map: unavailable (no pose)."
        agent_world = self._ground_xy(obs.position)
        fronts = self.frontiers()
        explored = len(self._free)
        revisits = self.visit_count_here()

        parts = [f"Spatial map: explored ~{explored} cells, {len(fronts)} unexplored frontier(s)."]
        if fronts:
            buckets = Counter(self._relative_bucket(self._cell_center_world(c), agent_world)
                              for c in fronts)
            ranked = ", ".join(f"{k} ({v})" for k, v in buckets.most_common())
            parts.append(f"Unexplored openings are to your: {ranked}.")
        else:
            parts.append("No clear unexplored frontiers detected.")
        if revisits >= 2:
            parts.append(f"You have been at this spot {revisits} times — prefer a NEW direction.")
        return " ".join(parts)

    # ------------------------------------------------------------------
    def thumbnail(self, px: int = 160) -> Optional[np.ndarray]:
        """
        Small top-down RGB of the map (optional VLM input). Returns None until the
        map has content. Colours: unknown=gray, free=white, occupied=black,
        visited-trail=blue, frontier=green, agent=red.
        """
        cells = self._free | self._occ
        if not cells or self._agent_cell is None:
            return None
        ii = [c[0] for c in cells]; jj = [c[1] for c in cells]
        i0, i1, j0, j1 = min(ii), max(ii), min(jj), max(jj)
        H, W = (i1 - i0 + 1), (j1 - j0 + 1)
        img = np.full((H, W, 3), 128, np.uint8)                 # unknown gray
        for c in self._free:
            img[c[0] - i0, c[1] - j0] = (255, 255, 255)
        for c in self._occ:
            img[c[0] - i0, c[1] - j0] = (0, 0, 0)
        for c in self.frontiers():
            img[c[0] - i0, c[1] - j0] = (0, 200, 0)
        for c, n in self._visited.items():
            if n >= 2:
                img[c[0] - i0, c[1] - j0] = (60, 60, 255)
        a = self._agent_cell
        img[a[0] - i0, a[1] - j0] = (255, 0, 0)
        # Upscale to px on the long side, nearest-neighbour (crisp cells).
        scale = max(1, px // max(H, W))
        img = np.kron(img, np.ones((scale, scale, 1), np.uint8))
        return img
