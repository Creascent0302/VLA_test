"""Random policy baseline. Useful for sanity-checking the eval pipeline."""
import random
from .base_policy import BasePolicy
from ..envs.base_env import Observation, NavAction


class RandomPolicy(BasePolicy):
    """
    Samples a random action each step.
    Stops with low probability so episodes don't end immediately.
    Useful as a lower-bound baseline.
    """

    def __init__(self, stop_prob: float = 0.02):
        self._stop_prob = stop_prob

    def act(self, obs: Observation) -> NavAction:
        if random.random() < self._stop_prob:
            return NavAction.STOP
        return random.choice([NavAction.FORWARD, NavAction.TURN_LEFT, NavAction.TURN_RIGHT])


class ForwardPolicy(BasePolicy):
    """Always go forward. Lower bound for corridor experiments."""

    def act(self, obs: Observation) -> NavAction:
        return NavAction.FORWARD
