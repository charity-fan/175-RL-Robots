import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import irsim

from maps.generate_maps import save_map, cell_to_world, TRAINING_SEEDS, WORLD_SIZE_M, CELL_M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Simulation constants:
N_BEAMS = 36
RANGE_MAX = 2.0 # Max range of the LiDAR sensor in meters
CROP = 11 # the size of the visited_crop observation (CROP x CROP)
MAX_STEPS = 500
GOAL_RADIUS = 0.3  # How close the robot must be to the goal to count as reaching it in meters
ACTIONS = {0: (0.5, 0.0),     # forward: v (m/s), w (rad/s)
           1: (0.0, 1.0),     # turn left
           2: (0.0, -1.0)}    # turn right

# PLACEHOLDER REWARD VALUES (I WILL EDIT THIS LATER)
STEP_PENALTY, GOAL_BONUS, COLLISION_PENALTY = -0.01, 10.0, -1.0


# YAML World Template
YAML_TEMPLATE = """
world:
  height: {size}
  width: {size}
  step_time: 0.1
  sample_time: 0.1
  offset: [0, 0]
  collision_mode: 'stop'
  obstacle_map: '{map_path}'
  mdownsample: 1
  fog_map: true
  fog_map_resolution: {cell_m}

robot:
  - kinematics: {{name: 'diff'}}
    shape: {{name: 'circle', radius: 0.2}}
    state: [{sx}, {sy}, 0.0]
    goal: [{gx}, {gy}, 0.0]
    sensors:
      - name: 'lidar2d'
        range_min: 0
        range_max: {range_max}
        angle_range: 6.283185
        number: {n_beams}
        noise: False
"""

# This inherits from gym.Env
# So you can call reset() and step(action)
class IRSimNavEnv(gym.Env):

    # If we want our code to run faster we can set render_mode to None
    # so that it wont show the simulation window
    metadata = {"render_modes": ["human"]}

    def __init__(self, seed_pool=TRAINING_SEEDS, max_steps=MAX_STEPS, render_mode=None):
        super().__init__()
        self.seed_pool = list(seed_pool)
        self.max_steps = max_steps
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Dict({
            "scan": spaces.Box(0.0, 1.0, shape=(N_BEAMS,), dtype=np.float32),
            "visited_crop": spaces.Box(0.0, 1.0, shape=(CROP, CROP), dtype=np.float32),
        })
        self.sim = None
        self.steps = 0
        self.goal_xy = (0.0, 0.0)
        self.map_seed = None

    # Helper functions
    def _close_sim(self):
        if self.sim is not None:
            try:
                self.sim.end(ending_time=0)   # VERIFY: skips the 3 s closing delay
            except TypeError:
                self.sim.end()
            self.sim = None

    def _open_sim(self, map_seed):
        path, gen, start, goal = save_map(map_seed, directory=os.path.join(ROOT, "saved_map"))
        sx, sy = cell_to_world(start)
        gx, gy = cell_to_world(goal)
        self.goal_xy = (gx, gy)

        yaml_text = YAML_TEMPLATE.format(
            size=WORLD_SIZE_M, cell_m=CELL_M, range_max=RANGE_MAX, n_beams=N_BEAMS,
            map_path=os.path.abspath(path).replace("\\", "/"),
            sx=sx, sy=sy, gx=gx, gy=gy)
        cfg_dir = os.path.join(ROOT, "configs")
        os.makedirs(cfg_dir, exist_ok=True)
        yaml_path = os.path.join(cfg_dir, "_episode.yaml")
        with open(yaml_path, "w") as f:
            f.write(yaml_text)

        try:
            self.sim = irsim.make(yaml_path, display=(self.render_mode == "human"))  # VERIFY kwarg
        except TypeError:
            self.sim = irsim.make(yaml_path)

    def _pose(self):
        return np.asarray(self.sim.get_robot_state(), dtype=float).flatten()[:3]

    def _get_obs(self):
        ranges = np.asarray(self.sim.get_lidar_scan()["ranges"], dtype=np.float32)
        scan = np.clip(ranges / RANGE_MAX, 0.0, 1.0).astype(np.float32)
        return {"scan": scan,
                "visited_crop": np.zeros((CROP, CROP), dtype=np.float32)}  # filled in on Day 2

    # Gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "map_seed" in options:
            self.map_seed = int(options["map_seed"])
        else:
            self.map_seed = int(self.np_random.choice(self.seed_pool))
        self._close_sim()
        self._open_sim(self.map_seed)
        self.steps = 0
        return self._get_obs(), {"map_seed": self.map_seed}

    def step(self, action):
        v, w = ACTIONS[int(action)]
        self.sim.step(np.array([[v], [w]]))
        if self.render_mode == "human":
            self.sim.render(0.01)
        self.steps += 1

        x, y, _ = self._pose()
        goal_dist = float(np.hypot(self.goal_xy[0] - x, self.goal_xy[1] - y))
        collided = bool(self.sim.robot.collision)
        reached = goal_dist < GOAL_RADIUS
        terminated = collided or reached
        truncated = (self.steps >= self.max_steps) and not terminated

        reward = STEP_PENALTY
        if reached:
            reward += GOAL_BONUS
        if collided:
            reward += COLLISION_PENALTY

        info = {"map_seed": self.map_seed, "steps": self.steps, "success": reached,
                "collision": collided, "timeout": truncated, "goal_dist": goal_dist}
        return self._get_obs(), reward, terminated, truncated, info

    def close(self):
        self._close_sim()