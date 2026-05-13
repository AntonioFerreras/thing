import pygame

from environment import Environment


BG = (24, 26, 34)
WALL = (180, 180, 190)
AGENT = (110, 200, 255)
BALL = (255, 180, 100)
TEXT = (200, 200, 210)


class Renderer:
    def __init__(self, env: Environment, title: str = "gleeb"):
        pygame.init()
        self.env = env
        self.screen = pygame.display.set_mode((env.width, env.height))
        pygame.display.set_caption(title)
        self.font = pygame.font.SysFont("monospace", 14)

    def render(self, fps: float = 0.0) -> None:
        self.screen.fill(BG)

        # walls
        pygame.draw.rect(
            self.screen, WALL, (0, 0, self.env.width, self.env.height), width=3
        )

        # agent (rotated square)
        a = self.env.agent_body
        half = self.env.agent_size / 2.0
        local = [(-half, -half), (half, -half), (half, half), (-half, half)]
        pts = [a.local_to_world(p) for p in local]
        pygame.draw.polygon(self.screen, AGENT, [(p.x, p.y) for p in pts])
        # heading indicator (a small dot at the front of the square)
        front = a.local_to_world((half * 0.6, 0))
        pygame.draw.circle(self.screen, BG, (int(front.x), int(front.y)), 3)

        # ball
        b = self.env.ball_body
        pygame.draw.circle(
            self.screen,
            BALL,
            (int(b.position.x), int(b.position.y)),
            int(self.env.ball_radius),
        )

        if fps:
            self.screen.blit(
                self.font.render(f"{fps:5.1f} fps", True, TEXT), (8, 6)
            )

        pygame.display.flip()

    def close(self) -> None:
        pygame.quit()
