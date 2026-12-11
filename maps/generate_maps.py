import numpy as np
from collections import deque
from scipy.ndimage import binary_dilation, label
from irsim.world.map import PerlinGridGenerator
import os
ORIENTATION = "transpose+flip_ud"

# Range of numbers for seeds, lowkey dont know about vals
TRAINING_SEEDS = range(0, 1000)
TESTING_SEEDS = range(10_000, 10_200)
WORLD_SIZE_M = 8.0
MAP_CELLS = 40
CELL_M = WORLD_SIZE_M / MAP_CELLS
DIRECTORY = "saved_map"   

def bfs_far(free, src):
    # This function I asked calude to write for me it basically does
    # BFS over the map to confirm its valid

    """BFS over free cells; return (farthest cell, its distance)."""
    H, W = free.shape
    dist = {src: 0}
    q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and free[nr, nc] and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                q.append((nr, nc))
    far = max(dist, key=dist.get)
    return far, dist[far]

def make_map(seed, size=MAP_CELLS, robot_cells=2, min_dist=15,
             complexity=0.12, fill=0.32, fractal=1, attenuation=0.5):
    # This attempts (like 50 times) to generate a "valid" map
    # If a valid map is not found it raises an error
    # RETURNS:
    # gen: the map object itself
    # start: the start coordinate
    # goal: the goal coordinate

    for attempt in range(50):
        calculated_seed = seed * 100 + attempt

        # Attempt to generate a map with the given parameters
        generator = PerlinGridGenerator(
            width=size, height=size,
            complexity=complexity, fill=fill,
            fractal=fractal, attenuation=attenuation,
            seed=calculated_seed,
        )
        
        gen = generator.generate()

        # the robot would travel outside the map
        # so this sets up a boarder around it
        gen.grid[0, :] = 100     
        gen.grid[-1, :] = 100
        gen.grid[:, 0] = 100
        gen.grid[:, -1] = 100
        obstacle = gen.grid > 50
        obstacle = gen.grid > 50

        free = ~binary_dilation(obstacle, iterations=robot_cells)  # leave room for the robot

        labels, n = label(free)
        if n == 0:
            continue
        biggest = 1 + np.argmax(np.bincount(labels.ravel())[1:])
        region = labels == biggest

        rng = np.random.default_rng(calculated_seed)
        cells = np.argwhere(region)
        a = tuple(cells[rng.integers(len(cells))])
        start, _ = bfs_far(region, a)
        goal, d = bfs_far(region, start)
        if d >= min_dist:
            return gen, start, goal
        
    raise RuntimeError(f"no valid map for seed {seed}")


def save_map(seed, directory = DIRECTORY):
    # This will generate a map based on a seed and save it as a png
    # Each map is saved as a PNG file with its seed in the name
    # RETURNS:
    # path: path of file
    # gen: the map object itself
    # start: the start coordinate
    # goal: the goal coordinate

    os.makedirs(directory, exist_ok=True)
    gen, start, goal = make_map(seed)
    path = os.path.join(directory, f"seed_{seed}.png")
    # write to a per-process temp file, then swap it in atomically, so parallel
    # envs never read a half-written PNG
    tmp_path = os.path.join(directory, f"seed_{seed}_tmp{os.getpid()}.png")
    gen.save_as_image(tmp_path)
    os.replace(tmp_path, path)

    # Convert the type of the start and goal coord into tuples w ints
    start = tuple(int(value) for value in start)
    goal = tuple(int(value) for value in goal)

    return path, gen, start, goal

def cell_to_loaded_index(cell, n=MAP_CELLS):
    # For some reason went I called cell_to_world, the coordinates were
    # roated and not correct so this function helps to convert the cell 
    # coordinates to the loaded index correctly yippee
    
    i, j = cell
    return {
        "same":              (i, j),
        "transpose":         (j, i),
        "flip_ud":           (n - 1 - i, j),
        "flip_lr":           (i, n - 1 - j),
        "transpose+flip_ud": (j, n - 1 - i),
        "transpose+flip_lr": (n - 1 - j, i),
        "rot180":            (n - 1 - i, n - 1 - j),
    }[ORIENTATION]

def cell_to_world(cell, cell_m=CELL_M):
    # Convert a cell coordinate to world coordinates
    # RETURNS:
    # world: the world coordinate as a tuple of floats
    x_cord, y_cord = cell_to_loaded_index(cell)
    x_world = (x_cord + 0.5) * cell_m
    y_world = (y_cord + 0.5) * cell_m

    return (x_world, y_world)