import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

class RLHook(gym.Env):
    def __init__(
        self,
        obs_fn,
        reset_fn,
        reward_fn,
        done_fn,
        device="auto",          # "auto", "cuda", or "cpu"
        brain_size=(256, 256),  # Neural network layer sizes
        learning_rate=3e-4,     # How fast the AI learns
        model_path="rlhook_brain",
        _make_fn=None,          # Internal factory for multi-core mode
    ):
        super().__init__()
        self.obs_fn = obs_fn
        self.reset_fn = reset_fn
        self.reward_fn = reward_fn
        self.done_fn = done_fn
        self.brain_size = list(brain_size)
        self.learning_rate = learning_rate
        self.model_path = model_path
        self._make_fn = _make_fn
        self.actions = []
        self.model = None
        self._built = False
        self.render_fn = None
        self.render_every = 1
        self._step_count = 0

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

    @classmethod
    def parallel(cls, make_env_fn, **kwargs):
        """Create a multi-core ready trainer from a function that returns a fresh RLHook."""
        template = make_env_fn()
        template._make_fn = make_env_fn
        for k, v in kwargs.items():
            setattr(template, k, v)
        return template

    def action(self, name, fn):
        """Register a button/move. Supports chaining: ai.action('L', left).action('R', right)"""
        self.actions.append((name, fn))
        return self

    def _build_spaces(self):
        if self._built:
            return
        if not self.actions:
            raise ValueError("[rlhook] No actions registered! Call ai.action('name', fn) first.")

        sample_obs = np.array(self.obs_fn(), dtype=np.float32)
        if sample_obs.ndim == 0:
            sample_obs = sample_obs.reshape(1)

        self.action_space = spaces.Discrete(len(self.actions))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=sample_obs.shape, dtype=np.float32
        )
        self.policy_type = "CnnPolicy" if len(sample_obs.shape) == 3 else "MlpPolicy"
        self._built = True

    def check(self):
        """Run a quick sanity test on your game functions before training."""
        self._build_spaces()
        self.reset_fn()
        obs1 = np.array(self.obs_fn(), dtype=np.float32)
        self.actions[0][1]()
        obs2 = np.array(self.obs_fn(), dtype=np.float32)
        rew = self.reward_fn()
        done = self.done_fn()

        assert obs1.shape == obs2.shape, f"[rlhook] obs_fn shape changed from {obs1.shape} to {obs2.shape}!"
        assert isinstance(rew, (int, float, np.number)), f"[rlhook] reward_fn must return a number, got {type(rew)}"
        assert isinstance(done, (bool, np.bool_)), f"[rlhook] done_fn must return True/False, got {type(done)}"
        print(f"[rlhook] Sanity check passed! Obs shape: {obs1.shape} | Actions: {[a[0] for a in self.actions]}")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_fn()
        obs = np.array(self.obs_fn(), dtype=np.float32)
        return (obs.reshape(1) if obs.ndim == 0 else obs), {}

    def step(self, action_idx):
        _, fn = self.actions[action_idx]
        fn()
        self._step_count += 1
        if self.render_fn and (self._step_count % self.render_every == 0):
            self.render_fn()
        obs = np.array(self.obs_fn(), dtype=np.float32)
        if obs.ndim == 0:
            obs = obs.reshape(1)
        return obs, float(self.reward_fn()), bool(self.done_fn()), False, {}

    def _init_worker(self):
        self._build_spaces()
        return self

    def train(self, steps=50_000, cores=1, save_every=25_000, resume=False, render_fn=None, render_every=1):
        self.render_fn = render_fn
        self.render_every = max(1, int(render_every))
        self._step_count = 0
        self.check()

        run_device = self.device
        if self.policy_type == "MlpPolicy" and self.device == "cuda":
            run_device = "cpu"

        # Build either 1-core env or parallel multi-core workers
        if cores > 1:
            if self._make_fn is None:
                raise ValueError(
                    "[rlhook] To use cores > 1, create your trainer with RLHook.parallel(make_game_fn) "
                    "and put training inside `if __name__ == '__main__':`."
                )
            train_env = SubprocVecEnv([lambda: self._make_fn()._init_worker() for _ in range(cores)])
        else:
            train_env = DummyVecEnv([lambda: self])

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
        print(f"[rlhook] Policy: {self.policy_type} | Cores: {cores} | Device: {run_device.upper()} (GPU: {gpu_name})")

        if resume and os.path.exists(f"{self.model_path}.zip"):
            print(f"[rlhook] Resuming from {self.model_path}.zip...")
            self.model = PPO.load(self.model_path, env=train_env, device=run_device)
        else:
            policy_kwargs = {} if self.policy_type == "CnnPolicy" else dict(net_arch=self.brain_size)
            self.model = PPO(
                self.policy_type,
                train_env,
                device=run_device,
                learning_rate=self.learning_rate,
                policy_kwargs=policy_kwargs,
                verbose=1,
            )

        checkpoint_cb = CheckpointCallback(
            save_freq=max(1, save_every // cores),
            save_path="./checkpoints/",
            name_prefix=self.model_path,
        )

        try:
            self.model.learn(total_timesteps=steps, callback=checkpoint_cb, progress_bar=True)
        except KeyboardInterrupt:
            print("\n[rlhook] Stopped early—saving progress...")
        finally:
            self.render_fn = None
            self.model.save(self.model_path)
            if cores > 1:
                train_env.close()
            print(f"[rlhook] Saved brain to {self.model_path}.zip")

    def act(self, execute=True):
        """Ask the AI for 1 move (and optionally run it). Great for custom game loops."""
        self._build_spaces()
        if self.model is None:
            self.model = PPO.load(self.model_path)
        obs = np.array(self.obs_fn(), dtype=np.float32)
        if obs.ndim == 0:
            obs = obs.reshape(1)
        action_idx, _ = self.model.predict(obs, deterministic=True)
        name, fn = self.actions[int(action_idx)]
        if execute:
            fn()
        return name

    def watch(self, render_fn=None, episodes=None):
        """Watch the trained AI play. Press Ctrl+C to stop, or set episodes=5."""
        self._build_spaces()
        if self.model is None:
            self.model = PPO.load(self.model_path)
        obs, _ = self.reset()
        ep_count = 0
        try:
            while True:
                action_idx, _ = self.model.predict(obs, deterministic=True)
                obs, _, done, _, _ = self.step(action_idx)
                if render_fn:
                    render_fn()
                if done:
                    ep_count += 1
                    if episodes and ep_count >= episodes:
                        break
                    obs, _ = self.reset()
        except KeyboardInterrupt:
            print("\n[rlhook] Stopped watching.")

EasyTrainer = RLHook
