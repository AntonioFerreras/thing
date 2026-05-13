from dataclasses import dataclass

import numpy as np
import pymunk


@dataclass
class Action:
    up: bool = False
    down: bool = False
    left: bool = False
    right: bool = False

    def as_vector(self) -> tuple[float, float]:
        fx = float(self.right) - float(self.left)
        fy = float(self.down) - float(self.up)
        return fx, fy


# Observation layout (float32 numpy array, length 8):
#   [agent_x, agent_y, agent_vx, agent_vy, ball_x, ball_y, ball_vx, ball_vy]
OBS_DIM = 8


class Environment:
    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        dt: float = 1.0 / 60.0,
        agent_size: float = 36.0,
        ball_radius: float = 18.0,
        agent_mass: float = 1.0,
        ball_mass: float = 0.4,
        agent_force: float = 1400.0,
        agent_max_speed: float = 360.0,
        damping: float = 0.4,
    ):
        self.width = width
        self.height = height
        self.dt = dt
        self.agent_size = agent_size
        self.ball_radius = ball_radius
        self.agent_force = agent_force
        self.agent_max_speed = agent_max_speed

        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = damping  # exponential velocity decay → friction-like

        self._build_walls()
        self.agent_body = self._build_agent(agent_mass)
        self.ball_body = self._build_ball(ball_mass)

    def _build_walls(self) -> None:
        thickness = 4.0
        w, h = self.width, self.height
        corners = [(0, 0), (w, 0), (w, h), (0, h)]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            seg = pymunk.Segment(self.space.static_body, a, b, thickness)
            seg.elasticity = 0.9
            seg.friction = 0.4
            self.space.add(seg)

    def _build_agent(self, mass: float) -> pymunk.Body:
        moment = pymunk.moment_for_box(mass, (self.agent_size, self.agent_size))
        body = pymunk.Body(mass, moment)
        body.position = (self.width * 0.3, self.height * 0.5)
        shape = pymunk.Poly.create_box(body, (self.agent_size, self.agent_size))
        shape.elasticity = 0.2
        shape.friction = 0.6
        self.space.add(body, shape)
        return body

    def _build_ball(self, mass: float) -> pymunk.Body:
        moment = pymunk.moment_for_circle(mass, 0.0, self.ball_radius)
        body = pymunk.Body(mass, moment)
        body.position = (self.width * 0.7, self.height * 0.5)
        shape = pymunk.Circle(body, self.ball_radius)
        shape.elasticity = 0.9
        shape.friction = 0.3
        self.space.add(body, shape)
        return body

    def step(self, action: Action) -> None:
        fx, fy = action.as_vector()
        if fx or fy:
            self.agent_body.apply_force_at_local_point(
                (fx * self.agent_force, fy * self.agent_force), (0.0, 0.0)
            )

        v = self.agent_body.velocity
        speed = v.length
        if speed > self.agent_max_speed:
            self.agent_body.velocity = v * (self.agent_max_speed / speed)

        self.space.step(self.dt)

    def observe(self) -> np.ndarray:
        a, b = self.agent_body, self.ball_body
        return np.array(
            [
                a.position.x, a.position.y, a.velocity.x, a.velocity.y,
                b.position.x, b.position.y, b.velocity.x, b.velocity.y,
            ],
            dtype=np.float32,
        )
