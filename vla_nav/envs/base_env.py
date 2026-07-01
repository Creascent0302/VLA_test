import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional, Dict, Any, Tuple
import numpy as np


class NavAction(IntEnum):
    """Discrete action space shared by all environments and the real robot."""
    STOP = 0
    FORWARD = 1
    TURN_LEFT = 2
    TURN_RIGHT = 3

    @classmethod
    def parse(cls, text: str, allow_digits: bool = False) -> "Optional[NavAction]":
        """
        Parse VLM output to an action, or None if no action keyword is found.

        Robust to chain-of-thought output:
          1. Scans the FINAL non-empty line first (conventional place for the answer),
             then the whole text as a fallback.
          2. Within each scope, picks the RIGHTMOST keyword — CoT ends with its
             decision, e.g. "... I should NOT stop, go FORWARD" must yield FORWARD,
             not STOP (the old left-to-right priority parser got this wrong).

        `allow_digits` enables 0-3 parsing for the visual-overlay prompt style only,
        to avoid false matches on stray numbers in CoT text.
        """
        t = text.strip().upper()
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        scopes = ([lines[-1]] if lines else []) + [t]

        # Multi-word forms first so "TURN LEFT" isn't shadowed by a bare "LEFT".
        keywords = [
            ("TURN_LEFT", cls.TURN_LEFT), ("TURN LEFT", cls.TURN_LEFT),
            ("TURN_RIGHT", cls.TURN_RIGHT), ("TURN RIGHT", cls.TURN_RIGHT),
            ("FORWARD", cls.FORWARD), ("STOP", cls.STOP),
            ("LEFT", cls.TURN_LEFT), ("RIGHT", cls.TURN_RIGHT),
        ]
        for scope in scopes:
            best_pos, best_act = -1, None
            for kw, act in keywords:
                pos = scope.rfind(kw)
                if pos > best_pos:
                    best_pos, best_act = pos, act
            if best_act is not None:
                return best_act

        if allow_digits:
            digit_map = {"0": cls.STOP, "1": cls.FORWARD,
                         "2": cls.TURN_LEFT, "3": cls.TURN_RIGHT}
            for scope in scopes:
                matches = re.findall(r"[0-3]", scope)
                if matches:
                    return digit_map[matches[-1]]
        return None

    @classmethod
    def from_text(cls, text: str, allow_digits: bool = False) -> "NavAction":
        """Like parse() but never None: falls back to FORWARD (a safe explore action)."""
        action = cls.parse(text, allow_digits=allow_digits)
        return action if action is not None else cls.FORWARD

    def to_text(self) -> str:
        return {
            NavAction.STOP: "STOP",
            NavAction.FORWARD: "FORWARD",
            NavAction.TURN_LEFT: "TURN_LEFT",
            NavAction.TURN_RIGHT: "TURN_RIGHT",
        }[self]


@dataclass
class Goal:
    """
    VLN-ready goal abstraction. The architecture extends ObjectNav -> instruction
    VLN by swapping the goal *kind* and the planner prompt, NOT the architecture.
    `text` is always the natural-language form used in prompts.
    """
    kind: str = "object"                       # "object" | "instruction" | "point" | "image"
    text: str = ""                             # e.g. "find the chair" / a full instruction
    object_category: Optional[str] = None      # ObjectNav: "chair"
    instruction: Optional[str] = None          # VLN: "go down the hall and turn left"
    point: Optional[np.ndarray] = None         # PointNav: (x, y, z) target
    image: Optional[np.ndarray] = None         # ImageNav: goal image

    @classmethod
    def object_goal(cls, category: str) -> "Goal":
        return cls(kind="object", text=f"find the {category}", object_category=category)

    @classmethod
    def instruction_goal(cls, instruction: str) -> "Goal":
        return cls(kind="instruction", text=instruction, instruction=instruction)


@dataclass
class Subgoal:
    """
    High-level planner output (Pillar 1). A *relative* motion target the low-level
    controller expands into NavActions — NOT a micro-action. Sign convention matches
    NavAction: turn_deg > 0 means LEFT (NavAction.TURN_LEFT), < 0 means RIGHT.
    """
    turn_deg: float = 0.0       # rotate this many degrees (+left / -right) first
    forward_m: float = 0.0      # then drive this far straight
    stop: bool = False          # declare arrival instead of moving
    confidence: float = 1.0     # planner's calibrated confidence (uncertainty hook)
    rationale: str = ""         # VLM's short reason, for logging/analysis


@dataclass
class Observation:
    """Simulator-agnostic observation passed between env and policy."""
    rgb: np.ndarray             # (H, W, 3) uint8
    goal_text: str              # natural language goal, e.g. "find the chair" (back-compat)
    step: int = 0
    depth: Optional[np.ndarray] = None         # (H, W) float32 metres, sim ground-truth if available
    position: Optional[np.ndarray] = None      # (x, y, z) world coords
    heading: Optional[float] = None            # radians, 0=+x, increases turning RIGHT
    # --- richer fields, filled by the perception module when present (Pillar 3) ---
    est_depth: Optional[np.ndarray] = None     # (H, W) float32 monocular depth estimate
    traversability: Optional[np.ndarray] = None  # (H, W) float in [0,1], 1 = walkable floor
    goal: Optional[Goal] = None                # structured goal (VLN-ready); goal_text mirrors goal.text
    info: Dict[str, Any] = field(default_factory=dict)


class BaseEnv(ABC):
    """
    All environments expose this interface.
    Same interface used by Habitat, AI2-THOR, the simple grid, and the real ROS2 robot.
    """

    @abstractmethod
    def reset(self) -> Observation:
        """Start a new episode and return the first observation."""
        ...

    @abstractmethod
    def step(self, action: NavAction) -> Tuple[Observation, float, bool, dict]:
        """
        Execute action.
        Returns: (observation, reward, done, info)
          done=True when goal reached OR max_steps exceeded.
          info must contain 'success': bool and 'spl': float when done.
        """
        ...

    @abstractmethod
    def close(self):
        ...

    @property
    @abstractmethod
    def max_steps(self) -> int:
        ...
