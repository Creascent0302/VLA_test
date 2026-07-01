"""
Hierarchical VLM planner policy — the v2 architecture (Pillars 1+2+3+4+5).

Per step:
  1. Perception: estimate per-direction clearance (Pillar 3).
  2. Spatial memory: fold pose + clearance into the top-down map (Pillar 4).
  3. If a Subgoal is still executing, emit its next micro-action (with a reactive
     obstacle check) — this is the low-level loop running faster than the VLM.
  4. Otherwise REPLAN: draw numbered candidate moves on the frame (Pillar 2),
     give the VLM the frame + map summary, let it pick a number or STOP, gate STOP
     by depth (Pillar 5), expand the chosen Subgoal into micro-actions.

The VLM is therefore called ~once per subgoal (every several steps), not every step.
Runs with only the VLM (perception/depth optional); enabling perception enhances it.
"""

from __future__ import annotations
import math
import logging
import re
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .base_policy import BasePolicy
from .prompts import build_planner_prompt
from ..envs.base_env import Observation, NavAction, Subgoal
from ..models.qwen_vl import QwenVL
from ..perception.depth import MonocularDepth
from ..perception.traversability import Traversability
from ..mapping.spatial_memory import SpatialMemory
from ..control.macro import expand_subgoal

logger = logging.getLogger(__name__)


class VLMPlannerPolicy(BasePolicy):
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        attn_implementation: str = "sdpa",
        max_new_tokens: int = 160,
        # --- geometry / control ---
        fov_deg: float = 79.0,
        turn_angle_deg: float = 30.0,
        step_size_m: float = 0.25,
        reach_m: float = 1.5,          # max forward distance a single subgoal commits to
        look_deg: float = 60.0,        # "turn to look" reorientation candidates
        max_forward_steps: int = 6,
        # --- perception ---
        use_depth: bool = True,
        use_map_thumbnail: bool = False,
        n_bins: int = 5,
        feasible_thresh: float = 0.25,
        stop_min_prox: float = 0.55,   # STOP allowed only if centre proximity >= this
        history_len: int = 8,
        vlm: Optional[QwenVL] = None,  # inject a shared backend (e.g. for data collection)
    ):
        self._fov_deg = fov_deg
        self._turn_deg = turn_angle_deg
        self._step = step_size_m
        self._reach_m = reach_m
        self._look_deg = look_deg
        self._max_fwd = max_forward_steps
        self._use_map_thumbnail = use_map_thumbnail
        self._n_bins = n_bins
        self._feasible_thresh = feasible_thresh
        self._stop_min_prox = stop_min_prox
        self._history_len = history_len
        self._max_new_tokens = max_new_tokens

        self._vlm = vlm or QwenVL(model_path, device=device,
                                  attn_implementation=attn_implementation,
                                  default_max_new_tokens=max_new_tokens)
        depth = MonocularDepth(device=device, enabled=use_depth)
        self._trav = Traversability(depth=depth)
        self._map = SpatialMemory(cell_size=step_size_m, fov_deg=fov_deg)

        self._queue: List[NavAction] = []
        self._history: List[str] = []
        self._last_subgoal: Optional[Subgoal] = None

    # ------------------------------------------------------------------
    def reset(self):
        self._queue = []
        self._history = []
        self._last_subgoal = None
        self._map.reset()

    def act(self, obs: Observation) -> NavAction:
        clearance = self._trav.region_clearance(obs, n_bins=self._n_bins)
        self._map.update(obs, clearance)

        # Low-level loop: keep executing the current subgoal, but bail out and
        # replan if a near obstacle appears straight ahead (cheap sim-depth check).
        if self._queue:
            nxt = self._queue[0]
            if nxt == NavAction.FORWARD and self._reactive_block(obs):
                logger.debug("Reactive stop — obstacle ahead, replanning")
                self._queue = []
            else:
                return self._queue.pop(0)

        subgoal = self._plan(obs, clearance)

        if subgoal.stop and not self._stop_allowed(obs):
            logger.info("STOP vetoed by distance gate (nothing close ahead) — nudging forward")
            subgoal = Subgoal(turn_deg=0.0, forward_m=self._step * 2)

        self._last_subgoal = subgoal
        self._queue = expand_subgoal(subgoal, self._turn_deg, self._step, self._max_fwd)
        action = self._queue.pop(0)
        self._history.append(action.to_text())
        self._history = self._history[-self._history_len:]
        return action

    # ------------------------------------------------------------------
    def _reactive_block(self, obs: Observation) -> bool:
        """Only uses free ground-truth sim depth to avoid running mono-depth per micro-step."""
        if obs.depth is None:
            return False
        cp = self._trav.center_proximity(obs)
        return cp is not None and cp > 0.85

    def _stop_allowed(self, obs: Observation) -> bool:
        cp = self._trav.center_proximity(obs)
        if cp is None:
            return True                      # no depth -> trust the VLM
        return cp >= self._stop_min_prox

    # ------------------------------------------------------------------
    def _make_candidates(self, clearance: np.ndarray) -> List[Tuple[Subgoal, str, float]]:
        """
        Returns (subgoal, kind, rel_deg) tuples. Forward candidates come from the
        feasible clearance bins (leftmost / centre / rightmost feasible, deduped),
        plus two reorientation options. rel_deg > 0 means to the RIGHT.
        """
        n = len(clearance)
        feasible = [i for i in range(n) if clearance[i] >= self._feasible_thresh]
        picks = sorted(set([feasible[0], feasible[len(feasible) // 2], feasible[-1]])) if feasible else []

        cands: List[Tuple[Subgoal, str, float]] = []
        for i in picks:
            rel = -self._fov_deg / 2 + self._fov_deg * (i + 0.5) / n     # +right
            fwd = float(np.clip(clearance[i], 0, 1)) * self._reach_m
            cands.append((Subgoal(turn_deg=-rel, forward_m=fwd), "forward", rel))
        cands.append((Subgoal(turn_deg=+self._look_deg, forward_m=0.0), "look", -self._fov_deg / 2))
        cands.append((Subgoal(turn_deg=-self._look_deg, forward_m=0.0), "look", +self._fov_deg / 2))
        return cands

    def _plan(self, obs: Observation, clearance: np.ndarray) -> Subgoal:
        cands = self._make_candidates(clearance)
        annotated = self._annotate(obs.rgb, cands)

        labels = []
        for k, (sg, kind, rel) in enumerate(cands, 1):
            if kind == "forward":
                side = "ahead" if abs(rel) < 12 else ("right" if rel > 0 else "left")
                labels.append(f"{k}: go {side} (clear ~{sg.forward_m:.1f}m)")
            else:
                labels.append(f"{k}: turn {'left' if sg.turn_deg > 0 else 'right'} to look around")

        prompt = build_planner_prompt(obs.goal_text, labels,
                                      self._map.text_summary(obs), self._history)

        images = [annotated]
        if self._use_map_thumbnail:
            thumb = self._map.thumbnail()
            if thumb is not None:
                images.append(thumb)

        raw = self._vlm.generate(images, prompt, max_new_tokens=self._max_new_tokens)
        idx, is_stop, conf = self._parse_choice(raw, len(cands))
        logger.debug("planner raw=%r -> idx=%s stop=%s conf=%.2f", raw[:120], idx, is_stop, conf)

        if is_stop:
            return Subgoal(stop=True, confidence=conf, rationale=raw[:120])
        if idx is None:
            # Unparseable -> safest progress: the clearest forward candidate.
            fwd = [c for c in cands if c[1] == "forward"]
            chosen = max(fwd, key=lambda c: c[0].forward_m)[0] if fwd else cands[0][0]
            chosen.confidence = 0.0
            return chosen
        sg = cands[idx][0]
        sg.confidence = conf
        return sg

    @staticmethod
    def _parse_choice(raw: str, n: int) -> Tuple[Optional[int], bool, float]:
        """
        Returns (0-based index | None, is_stop, confidence).

        Resolution order: look in the ACTION scope (the 'ACTION:' line, else the last
        line) for a VALID candidate number first; only treat STOP as the action if no
        valid number is present there. This avoids reading 'ACTION: 3 (do not stop)'
        as STOP. Falls back to the whole text if the scope is empty.
        """
        t = raw.upper()
        conf = 0.5
        cm = re.search(r"CONFIDENCE:\s*([01](?:\.\d+)?)", t)
        if cm:
            try:
                conf = float(cm.group(1))
            except ValueError:
                pass

        am = re.search(r"ACTION:\s*([^\n]+)", t)
        lines = [ln for ln in t.splitlines() if ln.strip()]
        scope = am.group(1) if am else (lines[-1] if lines else "")

        def valid_num(s: str):
            for ns in re.findall(r"\d+", s):
                v = int(ns)
                if 1 <= v <= n:
                    return v - 1
            return None

        idx = valid_num(scope)
        if idx is not None:
            return idx, False, conf
        if "STOP" in scope:
            return None, True, conf
        idx = valid_num(t)
        if idx is not None:
            return idx, False, conf
        if "STOP" in t:
            return None, True, conf
        return None, False, conf

    # ------------------------------------------------------------------
    def _annotate(self, rgb: np.ndarray, cands: List[Tuple[Subgoal, str, float]]) -> Image.Image:
        """Draw numbered candidate markers on the frame (set-of-marks)."""
        img = Image.fromarray(rgb).convert("RGB")
        draw = ImageDraw.Draw(img)
        w, h = img.size
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        except (IOError, OSError):
            font = ImageFont.load_default()

        for k, (sg, kind, rel) in enumerate(cands, 1):
            if kind == "forward":
                cx = int(w * (rel + self._fov_deg / 2) / self._fov_deg)
                cx = int(np.clip(cx, 20, w - 20))
                cy = int(h * 0.82)
                draw.line([(cx, cy), (cx, cy - 46)], fill=(255, 220, 0), width=5)
                for da in (-0.5, 0.5):
                    hx = cx - int(math.sin(da) * 16); hy = (cy - 46) + int(math.cos(da) * 16)
                    draw.line([(cx, cy - 46), (hx, hy)], fill=(255, 220, 0), width=5)
            else:
                cx = 28 if sg.turn_deg > 0 else w - 28
                cy = int(h * 0.5)
            r = 16
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 0, 0), outline=(255, 220, 0), width=3)
            draw.text((cx - 7, cy - 12), str(k), fill=(255, 220, 0), font=font)
        return img
