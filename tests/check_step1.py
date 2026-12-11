"""
Sanity checks for the step-1 env changes. Run from the repo root:
    python tests/check_step1.py
Saves tests/check_step1.png. What to look for is printed at the end.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from envs.irsim_wrapper import IRSimNavEnv, CELL_M

env = IRSimNavEnv(seed_pool=[0], memory_type="visited")
obs, info = env.reset(options={"map_seed": 0})

# 1) Alignment: start and goal must land on free cells of free_mask
x, y, _ = env._pose()
sr, sc = int(y // CELL_M), int(x // CELL_M)
gr, gc = int(env.goal_xy[1] // CELL_M), int(env.goal_xy[0] // CELL_M)
print(f"[1] start on free cell: {env.free_mask[sr, sc]}   goal on free cell: {env.free_mask[gr, gc]}")
print(f"    reachable free cells: {env.n_free}   coverage after reset: {env._coverage():.3f}")

# 2) Collision recovery: drive straight until collision, then turn + drive
t, hit = 0, False
while t < 200:
    obs, r, term, trunc, info = env.step(0)
    t += 1
    if info["collision"]:
        hit = True
        print(f"[2] collided at action {t}, reward={r:.2f}, streak ends episode={term}")
        break
pose_before = env._pose().copy()
for a in [1] * 8 + [0] * 4:      # turn ~180 deg, then forward
    obs, r, term, trunc, info = env.step(a)
    if term or trunc:
        break
moved = np.hypot(*(env._pose()[:2] - pose_before[:2]))
print(f"    hit wall: {hit}   moved {moved:.2f} m after turning away   terminated={term}")

# 3) Random-policy rollout: reward scale + speed
env.reset(options={"map_seed": 0})
rets, covs, t0, n = [], [], time.perf_counter(), 0
for ep in range(3):
    env.reset(options={"map_seed": 0})
    done, ret = False, 0.0
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        ret += r
        n += 1
        done = term or trunc
    rets.append(ret)
    covs.append(info["coverage"])
dt = time.perf_counter() - t0
print(f"[3] random policy returns: {np.round(rets, 2)}   coverage: {np.round(covs, 3)}")
print(f"    speed: {n / dt:.0f} actions/sec")

# Plot free mask vs. seen cells vs. robot trail
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a_, img, title in zip(ax, [env.free_mask, env.seen_grid, env.visited_grid],
                          ["free_mask (reachable)", "seen_grid (LiDAR)", "visited_grid (trail)"]):
    a_.imshow(img, origin="lower", cmap="gray")
    a_.plot(env.goal_xy[0] / CELL_M - 0.5, env.goal_xy[1] / CELL_M - 0.5, "r*", ms=12)
    a_.set_title(title)
plt.tight_layout()
plt.savefig("tests/check_step1.png", dpi=100)
env.close()

print("""
WHAT TO CHECK
 [1] both True. If False, free_mask is flipped/transposed vs. the sim -> tell me.
 [2] 'moved' should be > 0.1 m. If ~0, collision_mode 'stop' freezes the robot for good;
     episodes will still end after MAX_COLLISION_STEPS, but tell me and we'll handle it.
 [3] coverage should be > 0 and seen_grid in the PNG should look like the maze's
     corridors around where the robot went (not a rotated copy).
""")
