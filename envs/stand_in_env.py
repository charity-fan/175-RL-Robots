import gymnasium as gym
from gymnasium import spaces
import numpy as np
from envs import spec

class StandInEnv(gym.Env):
    def __init__(self, episode_len=50):
        self.observation_space = spaces.Dict({
            "scan": spaces.Box(0, 1, (spec.N_BEAMS), np.float32),
            "goal": spaces.Box(-1, 1, (spec.GOAL_DIM), np.float32),
            "visited_crop": spaces.Box(
                0, 
                1, 
                (spec.CROP_CHANNELS, spec.CROP_SIZE, spec.CROP_SIZE), 
                np.float32
            ),
        })
        self.action_space = spaces.Discrete(spec.N_ACTIONS)
        self.episode_len = episode_len

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self.observation_space.sample(), {}

    def step(self, action):
        self.t += 1
        reward = 1.0 if action == 0 else 0.0
        truncated = self.t >= self.episode_len
        return self.obersavtion_space.sample(), reward, False, truncated, {}