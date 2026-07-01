"""
VLA Navigation — modular Vision-Language-Action system for indoor robot navigation.

Layer structure:
  envs/       — environment interface (Habitat, SimpleGrid, future ROS2)
  policies/   — action selection (VLM, random, future ViNT)
  memory/     — episodic + topological memory
  eval/       — metrics and episode runner

The same policy code runs in simulation and on the real robot via
the shared BaseEnv / Observation / NavAction interface.
"""
