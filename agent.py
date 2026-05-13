from abc import ABC, abstractmethod

import numpy as np
import pygame

from environment import Action


class Agent(ABC):
    @abstractmethod
    def act(self, observation: np.ndarray) -> Action:
        ...


class KeyboardAgent(Agent):
    def act(self, observation: np.ndarray) -> Action:
        keys = pygame.key.get_pressed()
        return Action(
            up=keys[pygame.K_w] or keys[pygame.K_UP],
            down=keys[pygame.K_s] or keys[pygame.K_DOWN],
            left=keys[pygame.K_a] or keys[pygame.K_LEFT],
            right=keys[pygame.K_d] or keys[pygame.K_RIGHT],
        )
