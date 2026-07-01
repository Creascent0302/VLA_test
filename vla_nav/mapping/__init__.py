"""
Spatial memory (Pillar 4).

A coarse top-down exploration map built from agent pose + directional clearance.
Its job is to give the VLM the structured spatial context it otherwise lacks —
what's been explored, where the unexplored frontiers are, whether we're revisiting
a spot. Research shows this kind of context lifts VLM navigation decisions
substantially (≈48%→64%) and is the main remedy for aimless wandering.

Pose contract (both sims and the real robot must satisfy this):
  - ground-plane coords are (position[0], position[2])  i.e. (x, z)
  - heading: radians, forward vector = (cos h, sin h) in (x, z),
             h increases when the robot turns RIGHT (matches NavAction.TURN_RIGHT)
"""

from .spatial_memory import SpatialMemory

__all__ = ["SpatialMemory"]
