# 175-RL-Robots
**Project by Viviana Salazar and Charity Fan**
## Comparing Memory Designs for RL Navigation Under Partial Observability

## Description of each file

- `project.ipnyb`: Demo notebook that loads trained models and runs on unseen test maps
- `project.html`: .html output of notebook
- `demo.py`: Script to train, evaluate, and plot each algorithm and memory condition
- `plot_map.py`: Saves image of maze, start, and goal for a given map seed
- All the `trained_{algorithm}_{mem condition}_s0.zip` files: trained model with specified memory condition
- `envs/`
    - `irsim_wrapper.py`: Gymnasium wrapper around IR-SIM robot simulator
    - `reward.py`: Reward function shared by all memory conditions
    - `spec.py`: Shared constants such as LiDAR beams, crop size and number of actions
- `maps/generate_maps`: Generates mazes with a start and goal from a random seed
- `memory/`
    - `no_memory.py`: Feature extractor using only the current LiDAR scan and goal
    - `visited_map.py`: Feature extractor that adds a CNN over the visited-area map
    - `recurrent.py`: Early GRU memory module; **not used in the final experiments**
- `logs/`: Training log for the different algorithm and memory configurations
- `results/`: Test results for the different algorithm and memory configurations, with stochastic vs deterministic
