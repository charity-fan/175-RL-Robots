import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
from envs.irsim_wrapper import IRSimNavEnv

env = IRSimNavEnv(render_mode=None)

# 1. Shapes and dtypes
obs, info = env.reset(options={"map_seed": 0})
assert obs["scan"].shape == (36,) and obs["scan"].dtype == np.float32
assert obs["visited_crop"].shape == (11, 11)
print("obs shapes OK, map_seed:", info["map_seed"])

# 2. Same map seed gives the same first observation
obs2, _ = env.reset(options={"map_seed": 0})
assert np.allclose(obs["scan"], obs2["scan"])
print("determinism OK")

# 3. Random policy for a few episodes
t0, total_steps = time.perf_counter(), 0
for ep in range(5):
    obs, info = env.reset()
    done, ret = False, 0.0
    while not done:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        ret += r
        total_steps += 1
        done = term or trunc
    print(f"ep {ep} seed={info['map_seed']} steps={info['steps']} return={ret:.2f} "
          f"success={info['success']} collision={info['collision']} timeout={info['timeout']}")
dt = time.perf_counter() - t0
print(f"{total_steps / dt:.0f} steps/sec including resets")
env.close()