import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from scipy.ndimage import binary_dilation
from generate_maps import make_map, TRAINING_SEEDS, TESTING_SEEDS

ROBOT_CELLS = 2  # must match make_map's default

def path_exists(free, start, goal):
    """Independent BFS check: can we get from start to goal through free cells?"""
    H, W = free.shape
    seen = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            return True
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and free[nr, nc] and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return False

def check_seed(seed):
    gen, start, goal = make_map(seed)
    obstacle = gen.grid > 50
    free = ~binary_dilation(obstacle, iterations=ROBOT_CELLS)
    start, goal = tuple(map(int, start)), tuple(map(int, goal))
    assert free[start] and free[goal], "start or goal is not in free space"
    assert path_exists(free, start, goal), "no path from start to goal"
    return gen, start, goal, free

# 1. Look at a few maps (the most important test)
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
for ax, seed in zip(axes.flat, [0, 1, 2, 3, 10_000, 10_001]):
    gen, start, goal, free = check_seed(seed)
    ax.imshow(gen.grid > 50, cmap="gray_r")
    ax.scatter(start[1], start[0], c="green", s=80, label="start")
    ax.scatter(goal[1], goal[0], c="red", s=80, label="goal")
    ax.set_title(f"seed {seed}")
axes[0, 0].legend()
plt.tight_layout()
plt.show()

# 2. Determinism: same seed gives the same map and start/goal
g1, s1, e1 = make_map(7)
g2, s2, e2 = make_map(7)
assert np.array_equal(g1.grid, g2.grid) and tuple(s1) == tuple(s2) and tuple(e1) == tuple(e2)
print("determinism OK")

# 3. Different seeds give different maps
assert not np.array_equal(make_map(1)[0].grid, make_map(2)[0].grid)
print("different seeds differ OK")

# 4. Many seeds: none fail, all solvable
for name, seeds in [("train", list(TRAINING_SEEDS)[:100]), ("test", list(TESTING_SEEDS)[:50])]:
    for seed in seeds:
        check_seed(seed)  # raises on failure
    print(f"{name}: {len(seeds)} seeds all valid")

# 5. Train and test seed ranges don't overlap
assert not set(TRAINING_SEEDS) & set(TESTING_SEEDS)
print("train/test seeds disjoint OK")