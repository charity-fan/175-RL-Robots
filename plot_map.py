import sys
import matplotlib.pyplot as plt
from maps.generate_maps import make_map

seed = int(sys.argv[1])
gen, start, goal = make_map(seed)          # start, goal are (row, col)
obstacle = gen.grid > 50

fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(obstacle, cmap="gray_r", origin="upper")
ax.scatter(start[1], start[0], c="green", s=120, label="start")
ax.scatter(goal[1], goal[0], c="red", s=180, marker="*", label="goal")
ax.legend(loc="upper right")
ax.axis("off")
fig.savefig(f"map_{seed}.png", dpi=200, bbox_inches="tight")