"""Stable-Baselines3 policies interacting with the chronological market replay."""

import json
from time import perf_counter

import gymnasium as gym
import numpy as np
from stable_baselines3 import A2C, PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise

from .alphas import DEFAULT_ALPHA, get_alpha
from .experiment import OFF_POLICY_ALGORITHMS
from .portfolio import Portfolio


class PortfolioEnv(gym.Env):
    def __init__(self, steps, instruments, settings, alpha=DEFAULT_ALPHA, *, logger=None):
        self.steps = steps
        self.instruments = instruments
        self.settings = settings
        self.logger = logger
        self.alpha = get_alpha(alpha)
        self.observation_space, self.action_space = self.alpha.spaces(len(instruments), settings)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.portfolio = Portfolio(self.instruments, self.settings)
        self.index = 0
        self.episode_started = perf_counter()
        return self.alpha.observation(self.portfolio, self.steps[0]), {}

    def step(self, action):
        interval = self.steps[self.index]
        weights = self.alpha.targets(action, self.settings)
        first_order = len(self.portfolio.orders)
        reward = self.portfolio.step(interval, weights, log=False, keep_orders=self.logger is not None)
        self.index += 1
        if self.logger is not None:
            self.logger.log_orders(self.portfolio, first_order, self.index)
        done = self.index == len(self.steps)
        if done:
            if self.logger is not None:
                self.logger(self.portfolio, interval.close, self.episode_started)
            observation = self.alpha.observation(self.portfolio, interval, terminal=True)
        else:
            observation = self.alpha.observation(self.portfolio, self.steps[self.index])
        return observation, reward, done, False, {}


class ExactEpisodeRollouts:
    """Allow a final short rollout so every learn call ends at its boundary."""

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        size = min(n_rollout_steps, self._total_timesteps - self.num_timesteps)
        if rollout_buffer.buffer_size != size:
            rollout_buffer = self.rollout_buffer_class(
                size, self.observation_space, self.action_space, device=self.device,
                gamma=self.gamma, gae_lambda=self.gae_lambda, n_envs=self.n_envs,
                **self.rollout_buffer_kwargs,
            )
            self.rollout_buffer = rollout_buffer
        return super().collect_rollouts(env, callback, rollout_buffer, size)


class EpisodePPO(ExactEpisodeRollouts, PPO):
    pass


class EpisodeA2C(ExactEpisodeRollouts, A2C):
    pass


ALGORITHMS = {"ppo": PPO, "a2c": A2C, "sac": SAC, "td3": TD3}
EPISODE_ALGORITHMS = {**ALGORITHMS, "ppo": EpisodePPO, "a2c": EpisodeA2C}


def model_options(spec, seed, environment):
    options = {"seed": seed, "device": spec.device}
    if spec.batch_size is not None:
        options["batch_size"] = spec.batch_size
    if spec.algorithm in OFF_POLICY_ALGORITHMS:
        # Single-transition collection can stop at the exact episode boundary.
        options.update(buffer_size=spec.buffer_size, learning_starts=spec.learning_starts,
                       train_freq=(1, "step"), gradient_steps=1)
        if spec.algorithm == "td3":
            shape = environment.action_space.shape
            options["action_noise"] = NormalActionNoise(np.zeros(shape), np.full(shape, 0.1))
    else:
        options["n_steps"] = spec.n_steps
    return options


def load_checkpoint(path, algorithm, *, device="cpu"):
    return ALGORITHMS[algorithm].load(path, device=device)


def save_checkpoint(model, path):
    pending = path.with_suffix(".pending.zip")
    model.save(pending)
    pending.replace(path)


def train_episodes(env, episodes, seed, spec, directory, score, initial_path, progress):
    offline = directory / spec.checkpoint_name
    online = directory / "online.zip"
    selection = directory / "selection.jsonl"
    learner = EPISODE_ALGORITHMS[spec.algorithm]
    options = model_options(spec, seed, env)
    if initial_path is None:
        candidate = learner(spec.policy, env, **options)
    else:
        candidate = learner.load(initial_path, env=env, **options)

    best = score(candidate)
    selected_episode = 0
    save_checkpoint(candidate, offline)
    save_checkpoint(candidate, online)
    state = {
        "requested_episodes": episodes,
        "completed_episodes": 0,
        "selected_episode": selected_episode,
        "offline_validation_pnl": str(best),
        "online_validation_pnl": str(best),
        "online_checkpoint": str(online),
        "selection_log": str(selection),
        "interrupted": False,
    }
    progress(state)
    try:
        with selection.open("w", encoding="utf-8") as log:
            for episode in range(1, episodes + 1):
                candidate.learn(total_timesteps=len(env.steps), reset_num_timesteps=episode == 1)
                pnl = score(candidate)
                previous_best = best
                promoted = pnl > best
                save_checkpoint(candidate, online)
                if promoted:
                    save_checkpoint(candidate, offline)
                    best = pnl
                    selected_episode = episode
                record = {
                    "episode": episode,
                    "candidate_validation_pnl": str(pnl),
                    "previous_offline_validation_pnl": str(previous_best),
                    "offline_validation_pnl": str(best),
                    "promoted": promoted,
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                state.update(completed_episodes=episode, selected_episode=selected_episode,
                             offline_validation_pnl=str(best), online_validation_pnl=str(pnl))
                progress(state)
    except KeyboardInterrupt:
        progress({**state, "interrupted": True})

    return load_checkpoint(offline, spec.algorithm, device=spec.device)
