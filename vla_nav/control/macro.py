"""Subgoal -> [NavAction] expander."""

from __future__ import annotations
from typing import List

from ..envs.base_env import NavAction, Subgoal


def expand_subgoal(
    subgoal: Subgoal,
    turn_angle_deg: float = 30.0,
    step_size_m: float = 0.25,
    max_forward_steps: int = 6,
) -> List[NavAction]:
    """
    Convert a Subgoal into native micro-actions.

    - turn_deg > 0 -> TURN_LEFT, < 0 -> TURN_RIGHT (rounded to whole turn steps)
    - forward_m    -> FORWARD steps (rounded, capped at max_forward_steps so the
                      planner re-checks perception/VLM before driving too far blind)
    - stop         -> [STOP]
    Always returns at least one action (FORWARD) so the agent never stalls.
    """
    if subgoal.stop:
        return [NavAction.STOP]

    actions: List[NavAction] = []

    n_turns = int(round(abs(subgoal.turn_deg) / turn_angle_deg))
    turn = NavAction.TURN_LEFT if subgoal.turn_deg > 0 else NavAction.TURN_RIGHT
    actions.extend([turn] * n_turns)

    n_fwd = int(round(max(0.0, subgoal.forward_m) / step_size_m))
    n_fwd = min(n_fwd, max_forward_steps)
    actions.extend([NavAction.FORWARD] * n_fwd)

    return actions or [NavAction.FORWARD]
