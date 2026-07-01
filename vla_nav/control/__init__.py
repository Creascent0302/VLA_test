"""
Low-level control (Pillar 1, low level).

In this baseline the "low level" is a deterministic macro-action expander: it turns
a high-level Subgoal (turn θ, then drive d) into a sequence of NavActions at the
env's native granularity. This keeps the action space identical in sim and on the
real robot (the high level just calls the VLM less often).

On a real robot you can swap this expander for Nav2 / a PID waypoint tracker that
consumes the same Subgoal — the high-level planner does not change.
"""

from .macro import expand_subgoal

__all__ = ["expand_subgoal"]
