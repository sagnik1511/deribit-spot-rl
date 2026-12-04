"""A single PPO policy interacting with the chronological market replay."""

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from .portfolio import Portfolio, action_weights


class PortfolioEnv(gym.Env):
    def __init__(self, steps, instruments, settings):
        self.steps = steps
        self.instruments = instruments
        self.settings = settings
        assets = len(instruments)
        self.action_space = gym.spaces.Box(-1, 1, (assets + 1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-10, 10, (7 * assets + 1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.portfolio = Portfolio(self.instruments, self.settings)
        self.index = 0
        return self.portfolio.observation(self.steps[0]), {}

    def step(self, action):
        interval = self.steps[self.index]
        weights = action_weights(action, self.settings.max_weight)
        reward = self.portfolio.step(interval, weights, log=False)
        self.index += 1
        done = self.index == len(self.steps)
        if done:
            observation = np.concatenate([interval.features, self.portfolio.weights(interval.close)])
        else:
            observation = self.portfolio.observation(self.steps[self.index])
        return observation, reward, done, False, {}


def train(environment: PortfolioEnv, timesteps: int, seed: int) -> PPO:
    model = PPO(
        "MlpPolicy", environment, seed=seed, device="cpu", n_steps=128, batch_size=64,
    )
    model.learn(total_timesteps=timesteps)
    return model
