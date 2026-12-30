"""Watch the AI get better while it trains. Needs: pip install pygame-ce

Catch the falling ball. The window plays with the newest brain, while training runs in the
background on the other cores. Close it whenever you like: it carries on next time.

Keys: T starts and stops training, SPACE switches between you (arrow keys) and the AI.
"""
import os
import random

from rlhook import RLHook

STEPS = int(os.environ.get("STEPS", 0))  # only for automatic tests: close after this many frames
WIDTH, HEIGHT = 12, 14


class Catch:
    def __init__(self):
        self.caught = self.missed = 0
        self.reset()

    def reset(self):
        self.paddle, self.ball, self.height = WIDTH // 2, random.randrange(WIDTH), HEIGHT

    def see(self):
        return [self.paddle / WIDTH, self.ball / WIDTH, self.height / HEIGHT]

    def move(self, d):
        self.paddle = min(WIDTH - 1, max(0, self.paddle + d))
        self.height -= 1
        if self.over():
            self.caught += self.paddle == self.ball
            self.missed += self.paddle != self.ball

    def over(self):
        return self.height <= 0

    def reward(self):
        return 0.0 if not self.over() else 1.0 if self.paddle == self.ball else -abs(self.paddle - self.ball) / WIDTH


def make_game():
    """Training calls this for every copy of the game it plays, so there's no window in here."""
    game = Catch()
    ai = RLHook(game.see, game.reset, game.reward, game.over, model_path="catch_brain", brain_size=(64, 64), verbose=0)
    ai.action("Left", lambda: game.move(-1)).action("Stay", lambda: game.move(0)).action("Right", lambda: game.move(1))
    ai.game = game
    return ai


def main():
    import pygame

    ai = RLHook.parallel(make_game)
    game, run = ai.game, ai.start_training(save_seconds=2)
    pygame.init()
    window = pygame.display.set_mode((720, 600))
    pygame.display.set_caption("Training while playing")
    font, clock, frame, human, results = pygame.font.Font(None, 30), pygame.time.Clock(), 0, False, []

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit()
                return  # training saves and ends by itself
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                human = not human
            if event.type == pygame.KEYDOWN and event.key == pygame.K_t:
                if run.running:
                    run.stop(wait=False)  # doesn't freeze the window
                else:
                    run = ai.start_training(save_seconds=2)
        frame += 1
        if STEPS and frame > STEPS:
            pygame.quit()
            return

        ai.refresh()
        if frame % 4 == 0:
            if human:
                keys = pygame.key.get_pressed()
                game.move(keys[pygame.K_RIGHT] - keys[pygame.K_LEFT])
            else:
                ai.act()
            if game.over():
                results = [*results, game.paddle == game.ball][-20:]
                game.reset()
                ai.begin_episode()

        window.fill((14, 17, 22))
        size = 40
        pygame.draw.rect(window, (24, 29, 38), (20, 20, WIDTH * size, HEIGHT * size), border_radius=12)
        pygame.draw.circle(window, (255, 176, 32), (20 + game.ball * size + 20, 20 + (HEIGHT - game.height) * size), 14)
        pygame.draw.rect(window, (92, 200, 255), (20 + game.paddle * size, 20 + HEIGHT * size - 12, size, 12), border_radius=6)
        stats = run.stats
        lines = [stats.state, f"{stats.total_steps:,} steps", f"{stats.steps_per_second:,.0f} per second", "",
                 "You play" if human else "The AI plays", f"{sum(results)} of the last {len(results)}", "", "T: training", "SPACE: you / AI"]  # fmt: skip
        for i, line in enumerate(lines):
            window.blit(font.render(line, True, (225, 230, 240)), (520, 40 + i * 32))
        points = [r["reward"] for r in stats.history][-180:]
        if len(points) > 1:
            low, high = min(points), max(max(points), min(points) + 1e-6)
            pygame.draw.lines(window, (90, 210, 130), False, [(520 + i * 180 / (len(points) - 1), 560 - (p - low) / (high - low) * 160) for i, p in enumerate(points)], 2)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":  # required: training imports this file too
    main()
