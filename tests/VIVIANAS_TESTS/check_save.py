import numpy as np
import matplotlib.pyplot as plt
from irsim.world.map import ImageGridGenerator
from maps.generate_maps import save_map, cell_to_world, WORLD_SIZE_M

path, gen, start, goal = save_map(0)
print("saved:", path)
print("start cell:", start, "-> meters:", cell_to_world(start))
print("goal cell: ", goal, "-> meters:", cell_to_world(goal))

# Load the PNG back the way IR-SIM will, and compare it to the original grid
loaded = ImageGridGenerator(path=path).generate().grid
orig_obs = gen.grid > 50
back_obs = loaded > 50
print("shapes:", gen.grid.shape, loaded.shape)

transforms = {
    "same": lambda a: a,
    "transpose": lambda a: a.T,
    "flip_ud": np.flipud,
    "flip_lr": np.fliplr,
    "transpose+flip_ud": lambda a: np.flipud(a.T),
    "transpose+flip_lr": lambda a: np.fliplr(a.T),
    "rot180": lambda a: np.flipud(np.fliplr(a)),
}
matched = False
for name, f in transforms.items():
    t = f(back_obs)
    if t.shape != orig_obs.shape:
        continue
    if np.array_equal(t, orig_obs):
        print(f"MATCH: loaded PNG == original grid via '{name}'")
        matched = True
    elif np.array_equal(~t, orig_obs):
        print(f"MATCH but colors inverted, via '{name}'")
        matched = True
if not matched:
    print("NO MATCH: paste this output")

# Plot in world coordinates, the way IR-SIM will place things
from scipy.ndimage import binary_dilation
from maps.generate_maps import cell_to_loaded_index, CELL_M

free_loaded = ~binary_dilation(back_obs, iterations=2)
sa, sb = cell_to_loaded_index(start)
ga, gb = cell_to_loaded_index(goal)
print("start free in loaded map:", free_loaded[sa, sb], "| goal free in loaded map:", free_loaded[ga, gb])

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
panels = [
    (axes[0], orig_obs, "original gen.grid", start, goal),
    (axes[1], back_obs, "loaded from PNG (what IR-SIM sees)", (sa, sb), (ga, gb)),
]
for ax, obs, title, s, g in panels:
    ax.imshow(obs.T, origin="lower", cmap="gray_r",
              extent=[0, WORLD_SIZE_M, 0, WORLD_SIZE_M])
    ax.scatter((s[0] + 0.5) * CELL_M, (s[1] + 0.5) * CELL_M, c="green", s=80, label="start")
    ax.scatter((g[0] + 0.5) * CELL_M, (g[1] + 0.5) * CELL_M, c="red", s=80, label="goal")
    ax.set_title(title); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
axes[0].legend()
plt.show()

from scipy.ndimage import binary_dilation
from maps.generate_maps import save_map, cell_to_loaded_index, TRAINING_SEEDS, TESTING_SEEDS

bad = []
for seed in list(TRAINING_SEEDS)[:20] + list(TESTING_SEEDS)[:10]:
    path, gen, start, goal = save_map(seed)
    loaded = ImageGridGenerator(path=path).generate().grid > 50
    free = ~binary_dilation(loaded, iterations=2)
    if not (free[cell_to_loaded_index(start)] and free[cell_to_loaded_index(goal)]):
        bad.append(seed)
print("seeds with start/goal in a wall:", bad)   # want []