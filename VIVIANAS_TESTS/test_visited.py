import numpy as np
import matplotlib.pyplot as plt

from gymnasium.utils.env_checker import check_env
from envs.irsim_wrapper import IRSimNavEnv

env = IRSimNavEnv(memory_type="visited")

check_env(env)

obs, info = env.reset(seed=0)

print("Observation keys:", obs.keys())
print("Crop shape:", obs["visited_crop"].shape)
print("Initial visited cells:", env.visited_grid.sum())

# Move forward
for i in range(20):
    obs, reward, terminated, truncated, info = env.step(0)

    if terminated or truncated:
        break

print("Visited cells:", env.visited_grid.sum())

# Display global visited grid
plt.figure()
plt.imshow(env.visited_grid, origin="lower")
plt.title("Global Visited Grid")
plt.colorbar()

# Display local visited crop
plt.figure()
plt.imshow(obs["visited_crop"])
plt.title("Egocentric Visited Crop")
plt.colorbar()

env.close()
plt.show()