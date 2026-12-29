"""Steering, throttle and brake at the same time, on a random track each lap."""
import math
import os

import numpy as np

from rlhook import RLHook


class Car:
    """A wavy ring road. ``progress`` is the angle driven around it."""

    WIDTH, GRIP, POWER, DT = 6.0, 1.6, 14.0, 0.1  # change these for other physics

    def __init__(self):
        self.reset()

    def radius(self, angle):
        return 50 + self.waves * math.sin(self.bumps * angle)

    def reset(self):
        self.waves, self.bumps = np.random.uniform(0, 8), np.random.randint(2, 5)
        self.x, self.y, self.heading, self.speed = self.radius(0), 0.0, math.pi / 2, 5.0
        self.progress = self.gained = 0.0

    def drive(self, c):
        self.heading += c["steering"] * self.GRIP * self.DT
        self.speed += (c["throttle"] * self.POWER - c["brake"] * 25 - 0.4 * self.speed) * self.DT
        self.speed = max(self.speed, 0.0)
        before = math.atan2(self.y, self.x)
        self.x += math.cos(self.heading) * self.speed * self.DT
        self.y += math.sin(self.heading) * self.speed * self.DT
        turn = math.atan2(self.y, self.x) - before
        self.gained = (turn + math.pi) % (2 * math.pi) - math.pi
        self.progress += self.gained

    @property
    def offset(self):
        return math.hypot(self.x, self.y) - self.radius(math.atan2(self.y, self.x))

    def see(self):
        angle = math.atan2(self.y, self.x)
        ahead = [(self.radius(angle + a) - self.radius(angle)) / 10 for a in (0.1, 0.2, 0.4)]
        relative = self.heading - angle - math.pi / 2
        return [self.offset / self.WIDTH, math.sin(relative), math.cos(relative), self.speed / 30, *ahead]

    def crashed(self):
        return abs(self.offset) > self.WIDTH

    def lap_done(self):
        return self.progress >= 2 * math.pi


def build():
    car = Car()
    ai = RLHook(
        obs_fn=car.see,
        reset_fn=car.reset,
        reward_fn={
            "progress": lambda: 20 * car.gained,  # negative when driving backwards
            "centered": lambda: -0.02 * abs(car.offset) / car.WIDTH,
            "crash": lambda: -5.0 if car.crashed() else 0.0,
            "lap": lambda: 20.0 if car.lap_done() else 0.0,
        },
        done_fn=lambda: car.crashed() or car.lap_done(),
        time_limit=600,
        brain_size=(64, 64),
        model_path="racing",
    )
    ai.control("steering", -1, 1).control("throttle", 0, 1).control("brake", 0, 1)
    ai.on_step(car.drive)
    ai.car = car
    return ai


if __name__ == "__main__":
    ai = RLHook.parallel(build)
    ai.train(steps=int(os.environ.get("STEPS", 300_000)), cores=int(os.environ.get("CORES", 4)))
    print("Result:", ai.evaluate(episodes=10))
