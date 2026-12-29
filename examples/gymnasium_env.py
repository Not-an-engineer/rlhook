"""Any Gymnasium environment, by name."""
import os

from rlhook import RLHook

ai = RLHook.from_env("CartPole-v1", model_path="cartpole")

if __name__ == "__main__":
    ai.train(steps=int(os.environ.get("STEPS", 40_000)))
    print("Result:", ai.evaluate(episodes=10))
