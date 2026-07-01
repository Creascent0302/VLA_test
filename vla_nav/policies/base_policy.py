from abc import ABC, abstractmethod
from ..envs.base_env import Observation, NavAction


class BasePolicy(ABC):

    @abstractmethod
    def act(self, obs: Observation) -> NavAction:
        """Return next action given the current observation."""
        ...

    def reset(self):
        """Called at the start of each episode. Override if policy has episode state."""
        pass
