import pygame

from agent import KeyboardAgent
from environment import Environment
from renderer import Renderer


FPS = 60


def main() -> None:
    env = Environment(dt=1.0 / FPS)
    agent = KeyboardAgent()
    renderer = Renderer(env)
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        observation = env.observe()
        action = agent.act(observation)
        env.step(action)
        renderer.render(fps=clock.get_fps())

        clock.tick(FPS)

    renderer.close()


if __name__ == "__main__":
    main()
