import os
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from gymnasium import spaces
from scipy.ndimage import label
import irsim

from maps.generate_maps import save_map, cell_to_world, TRAINING_SEEDS, WORLD_SIZE_M, CELL_M
from envs import spec
from maps.generate_maps import MAP_CELLS, cell_to_loaded_index
from envs.reward import compute_reward

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Simulation constants:
N_BEAMS = spec.N_BEAMS
RANGE_MAX = spec.RANGE_MAX # Max range of the LiDAR sensor in meters
CROP = spec.CROP # the size of the visited_crop observation (CROP x CROP)
MAX_STEPS = 500          # counted in agent actions (each action = ACTION_REPEAT sim steps)
ACTION_REPEAT = 4        # forward ~0.2 m (= 1 map cell), turn ~0.4 rad (~23 deg) per action
MAX_COLLISION_STEPS = 1  # IR-SIM 'stop' mode freezes the robot on contact, so a collision ends the episode
GOAL_RADIUS = 0.3  # How close the robot must be to the goal to count as reaching it in meters
ACTIONS = {0: (0.5, 0.0),     # forward: v (m/s), w (rad/s)
           1: (0.0, 1.0),     # turn left
           2: (0.0, -1.0)}    # turn right

# Reward values now live in envs/reward.py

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

    def __init__(self, seed_pool=TRAINING_SEEDS,
             max_steps=MAX_STEPS, render_mode=None,
             memory_type="none"):
        
        super().__init__()
        self.seed_pool = list(seed_pool)
        self.max_steps = max_steps
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Dict({
            "scan": spaces.Box(0.0, 1.0, shape=(N_BEAMS,), dtype=np.float32),
            "visited_crop": spaces.Box(0.0, 1.0, shape=(CROP, CROP), dtype=np.float32),
            "goal": spaces.Box(-1.0, 1.0, shape=(spec.GOAL_DIM,), dtype=np.float32),
        })
        self.sim = None
        self.steps = 0
        self.goal_xy = (0.0, 0.0)
        self.map_seed = None


        # Implementing visited-area tracking
        # The visited grid tracks which areas the robot has visited
        # Implementing visited-area tracking
        self.memory_type = memory_type

        # Physical dimensions of each grid cell
        self.grid_resolution = CELL_M

        # Origin of the world
        self.x_min = 0.0
        self.y_min = 0.0

        # Size of the local observation
        self.crop_size = CROP

        # Calculate global grid dimensions
        grid_width = int(np.ceil(
            WORLD_SIZE_M / self.grid_resolution
        ))

        grid_height = int(np.ceil(
            WORLD_SIZE_M / self.grid_resolution
        ))

        # Initialize all cells as unvisited
        self.visited_grid = np.zeros(
            (grid_height, grid_width),
            dtype=np.float32
        )

    # Helper functions
    def _close_sim(self):
        if self.sim is not None:
            if self.render_mode == "human":
                plt.close("all")
            else:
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
        self._build_free_mask(gen, start)

        yaml_text = YAML_TEMPLATE.format(
            size=WORLD_SIZE_M, cell_m=CELL_M, range_max=RANGE_MAX, n_beams=N_BEAMS,
            map_path=os.path.abspath(path).replace("\\", "/"),
            sx=sx, sy=sy, gx=gx, gy=gy)
        cfg_dir = os.path.join(ROOT, "configs")
        os.makedirs(cfg_dir, exist_ok=True)
        yaml_path = os.path.join(cfg_dir, f"_episode_{os.getpid()}.yaml")  # one file per process (SubprocVecEnv-safe)
        with open(yaml_path, "w") as f:
            f.write(yaml_text)

        try:
            self.sim = irsim.make(yaml_path, display=(self.render_mode == "human"))  # VERIFY kwarg
        except TypeError:
            self.sim = irsim.make(yaml_path)

    # ---------- exploration / coverage tracking ----------
    def _build_free_mask(self, gen, start):
        """Free cells reachable from the start, in the same [row=y, col=x] layout
        as visited_grid (uses cell_to_loaded_index so it matches cell_to_world)."""
        obstacle = gen.grid > 50
        labels, _ = label(~obstacle)
        reachable = labels == labels[start]          # undilated free component containing start

        n = MAP_CELLS
        self.free_mask = np.zeros((n, n), dtype=bool)
        for i, j in np.argwhere(reachable):
            x_idx, y_idx = cell_to_loaded_index((i, j))
            self.free_mask[y_idx, x_idx] = True
        self.n_free = int(self.free_mask.sum())
        self.seen_grid = np.zeros((n, n), dtype=bool)

    def _scan_angles(self, scan, n):
        if "angles" in scan:
            return np.asarray(scan["angles"], dtype=float)
        if "angle_min" in scan and "angle_max" in scan:
            return np.linspace(scan["angle_min"], scan["angle_max"], n)
        return np.linspace(-np.pi, np.pi, n, endpoint=False)

    def _update_seen(self):
        """Mark free cells swept by the LiDAR beams. Returns number of newly seen free cells."""
        scan = self.sim.get_lidar_scan()
        ranges = np.clip(np.asarray(scan["ranges"], dtype=float), 0.0, RANGE_MAX)
        angles = self._scan_angles(scan, len(ranges))
        x, y, theta = self._pose()

        # sample each beam every half cell, stopping just short of the hit point
        d = np.arange(0.0, RANGE_MAX, CELL_M / 2)                    # (S,)
        valid = d[None, :] < (ranges[:, None] - 1e-3)                # (B, S)
        a = theta + angles[:, None]                                   # (B, 1)
        px = x + d[None, :] * np.cos(a)
        py = y + d[None, :] * np.sin(a)
        cols = np.floor((px - self.x_min) / CELL_M).astype(int)[valid]
        rows = np.floor((py - self.y_min) / CELL_M).astype(int)[valid]
        n = self.seen_grid.shape[0]
        inb = (rows >= 0) & (rows < n) & (cols >= 0) & (cols < n)
        rows, cols = rows[inb], cols[inb]

        newly = self.free_mask[rows, cols] & ~self.seen_grid[rows, cols]
        before = int(self.seen_grid.sum())
        self.seen_grid[rows[newly], cols[newly]] = True
        return int(self.seen_grid.sum()) - before

    def _coverage(self):
        return float(self.seen_grid.sum()) / max(self.n_free, 1)

    def _pose(self):
        return np.asarray(self.sim.get_robot_state(), dtype=float).flatten()[:3]

    def _goal_obs(self):
        x, y, theta = self._pose() # gets robot's position and heading (direction robot is facing)
        dx, dy = self.goal_xy[0] - x, self.goal_xy[1] - y # offset from robot to the goal
        max_dist = np.sqrt(2) * WORLD_SIZE_M
        dist = min(np.hypot(dx, dy) / max_dist, 1.0)
        bearing = np.arctan2(dy, dx) - theta  # goal's direction from robot's pov
        return np.array([dist, np.cos(bearing), np.sin(bearing)], dtype=np.float32)

    def _get_obs(self):

        ranges = np.asarray(
            self.sim.get_lidar_scan()["ranges"],
            dtype=np.float32
        )

        scan = np.clip(
            ranges / RANGE_MAX, 0.0, 1.0
        ).astype(np.float32)

        # Generate visited-area observation
        if self.memory_type == "visited":
            x, y, theta = self._pose()
            visited_crop = self._get_visited_crop(
                x, y, theta
            )
        else:
            visited_crop = np.zeros(
                (CROP, CROP),
                dtype=np.float32
            )

        return {
            "scan": scan,
            "visited_crop": visited_crop,
            "goal": self._goal_obs(),
        }

    # converts robot position to visited grid coordinates
    def _update_visited_grid(self, x, y):
        col = int(np.floor(
            (x - self.x_min) / self.grid_resolution
        ))
        row = int(np.floor(
            (y - self.y_min) / self.grid_resolution
        ))

        if (0 <= row < self.visited_grid.shape[0]
            and 0 <= col < self.visited_grid.shape[1]):
            self.visited_grid[row, col] = 1.0

    def _get_visited_crop(self, x, y, theta):

        # Create local coordinates centered on robot
        offsets = (
            np.arange(self.crop_size)
            - self.crop_size // 2
        ) * self.grid_resolution

        lateral, forward = np.meshgrid(
            offsets, -offsets
        )

        # Convert robot-relative coordinates
        # into world coordinates
        world_x = (
            x + forward * np.cos(theta)
            + lateral * np.sin(theta)
        )

        world_y = (
            y + forward * np.sin(theta)
            - lateral * np.cos(theta)
        )

        # Convert world coordinates to grid indices
        cols = np.floor(
            (world_x - self.x_min)
            / self.grid_resolution
        ).astype(int)

        rows = np.floor(
            (world_y - self.y_min)
            / self.grid_resolution
        ).astype(int)

        # Initialize local crop
        crop = np.zeros(
            (self.crop_size, self.crop_size),
            dtype=np.float32
        )

        # Ensure indices are within map boundaries
        valid = (
            (rows >= 0)
            & (rows < self.visited_grid.shape[0])
            & (cols >= 0)
            & (cols < self.visited_grid.shape[1])
        )

        # Copy visited cells into local crop
        crop[valid] = self.visited_grid[
            rows[valid], cols[valid]
        ]

        return crop

    # Gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if options and "map_seed" in options:
            self.map_seed = int(options["map_seed"])
        else:
            self.map_seed = int(
                self.np_random.choice(self.seed_pool)
            )

        self._close_sim()
        self._open_sim(self.map_seed)
        self.steps = 0

        self.collision_streak = 0
        self.total_collisions = 0
        self._update_seen()   # cells visible at the start are not rewarded

        # Save starting distance
        x, y, theta = self._pose()

        self.prev_dist = float(np.hypot(
            self.goal_xy[0] - x,
            self.goal_xy[1] - y
        ))

        # Clear memory from previous episode
        self.visited_grid.fill(0)

        # Mark starting position
        if self.memory_type == "visited":
            self._update_visited_grid(x, y)

        return self._get_obs(), {
            "map_seed": self.map_seed
        }

    def step(self, action):
        action = int(action)
        v, w = ACTIONS[action]

        collided = False
        new_cells = 0
        for _ in range(ACTION_REPEAT):
            self.sim.step(np.array([[v], [w]]))
            if self.render_mode == "human":
                self.sim.render(0.01)
            new_cells += self._update_seen()
            if self.sim.robot.collision:
                collided = True
                break

        self.steps += 1
        x, y, _ = self._pose()

        if self.memory_type == "visited":
            self._update_visited_grid(x, y)

        goal_dist = float(np.hypot(self.goal_xy[0] - x, self.goal_xy[1] - y))
        progress = self.prev_dist - goal_dist
        self.prev_dist = goal_dist

        reached = goal_dist < GOAL_RADIUS
        self.collision_streak = self.collision_streak + 1 if collided else 0
        self.total_collisions += int(collided)
        stuck = self.collision_streak >= MAX_COLLISION_STEPS

        terminated = reached or stuck
        truncated = (self.steps >= self.max_steps) and not terminated

        reward = compute_reward(new_cells, progress, reached, collided)

        info = {
            "map_seed": self.map_seed,
            "steps": self.steps,
            "success": reached,
            "collision": collided,
            "stuck": stuck,
            "collisions": self.total_collisions,
            "timeout": truncated,
            "goal_dist": goal_dist,
            "new_cells": new_cells,
            "coverage": self._coverage(),
        }
        return self._get_obs(), reward, terminated, truncated, info

    def close(self):
        self._close_sim()

