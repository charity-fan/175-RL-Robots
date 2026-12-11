"""
Reward function shared by all memory conditions (identical across conditions,
so only the memory differs).

Per action:
    STEP_PENALTY                       every step
  + NEW_CELL_REWARD * new_free_cells   free cells seen by the LiDAR for the first time
  + PROGRESS_WEIGHT * (prev_dist - dist)  optional straight-line progress shaping (0 = off)
  + GOAL_BONUS                         if the goal is reached
  + COLLISION_PENALTY                  for every step spent in collision
"""

STEP_PENALTY = -0.01
NEW_CELL_REWARD = 0.02
PROGRESS_WEIGHT = 0.0      # proposal reward has no distance shaping; set >0 only to ablate
GOAL_BONUS = 10.0
COLLISION_PENALTY = -1.0


def compute_reward(new_cells, progress, reached, collided):
    reward = STEP_PENALTY
    reward += NEW_CELL_REWARD * new_cells
    reward += PROGRESS_WEIGHT * progress
    if reached:
        reward += GOAL_BONUS
    if collided:
        reward += COLLISION_PENALTY
    return float(reward)
