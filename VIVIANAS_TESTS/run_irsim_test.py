import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT) 
os.chdir(ROOT)

import numpy as np
import yaml
import irsim
from maps.generate_maps import save_map, cell_to_world

SEED = 0
YAML_PATH = "configs/test_world.yaml"

# ---------- Make sure the PNG exists and the YAML matches this seed ----------
path, gen, start, goal = save_map(SEED)          # deterministic: rewrites the same PNG
sx, sy = cell_to_world(start)
gx, gy = cell_to_world(goal)
print(f"EXPECTED start (green dot): ({sx:.2f}, {sy:.2f})  goal (red dot): ({gx:.2f}, {gy:.2f})")

with open(YAML_PATH) as f:
    cfg = yaml.safe_load(f)
y_state = cfg["robot"][0]["state"]
y_goal = cfg["robot"][0]["goal"]
if not (np.allclose(y_state[:2], [sx, sy]) and np.allclose(y_goal[:2], [gx, gy])):
    print(f"WARNING: YAML start/goal {y_state[:2]} / {y_goal[:2]} do not match the map above. "
          f"Update {YAML_PATH}.")
if not os.path.exists(cfg["world"]["obstacle_map"]):
    print("WARNING: obstacle_map path in the YAML does not exist:", cfg["world"]["obstacle_map"])


def find_fogmap(obj, path="env", depth=4, seen=None):
    """Search nested attributes for an object of class FogMap."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth < 0:
        return None
    seen.add(id(obj))
    if type(obj).__name__ == "FogMap":
        return path, obj
    if hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            hit = find_fogmap(v, f"{path}.{k}", depth - 1, seen)
            if hit:
                return hit
    return None


def wander_action(env):
    """Drive forward; if something is close in front, turn toward the more open side."""
    scan = env.get_lidar_scan()
    ranges = np.asarray(scan["ranges"], dtype=float)
    if "angles" in scan:
        angles = np.asarray(scan["angles"], dtype=float)
    else:   # assumption: beams evenly spaced over [-pi, pi), 0 = straight ahead
        angles = np.linspace(-np.pi, np.pi, len(ranges), endpoint=False)
    angles = (angles + np.pi) % (2 * np.pi) - np.pi
    front = np.abs(angles) < 0.6
    if ranges[front].min() < 0.7:
        left_open = ranges[angles > 0].mean()
        right_open = ranges[angles < 0].mean()
        return np.array([[0.0], [1.0 if left_open >= right_open else -1.0]])
    return np.array([[0.5], [0.0]])


# ---------- Part A: visual check ----------
env = irsim.make(YAML_PATH)
print("scan keys:", list(env.get_lidar_scan().keys()))
print("robot goal/arrive/collision attrs:",
      [n for n in dir(env.robot) if any(k in n.lower() for k in ("arrive", "goal", "collision"))])

hit = find_fogmap(env)
if hit:
    fog_path, fog = hit
    print("FogMap found at:", fog_path, "| explored shape:", fog.explored.shape)
else:
    fog = None
    print("FogMap NOT found")

s0 = np.asarray(env.get_robot_state()).flatten()
print(f"ACTUAL start in sim: ({s0[0]:.2f}, {s0[1]:.2f})")

for i in range(600):
    env.step(wander_action(env))
    env.render(0.02)
    if i % 30 == 0:
        ranges = np.asarray(env.get_lidar_scan()["ranges"])
        s = np.asarray(env.get_robot_state()).flatten()
        ratio = f"{fog.explored_ratio:.3f}" if fog is not None else "n/a"
        print(f"step {i:3d} | x={s[0]:.2f} y={s[1]:.2f} | min range={ranges.min():.2f} "
              f"| collision={env.robot.collision} | explored={ratio}")
    if env.done():
        print("done at step", i)
        break
env.end()

# ---------- Part B: speed test, no rendering, resetting when done ----------
env = irsim.make(YAML_PATH)
resets = 0
t0 = time.perf_counter()
for i in range(2000):
    env.step(wander_action(env))
    if env.done():
        env.reset()
        resets += 1
dt = time.perf_counter() - t0
print(f"speed (no render): {2000 / dt:.0f} steps/sec including {resets} resets")
env.end()