import torch
from envs import spec
from memory.no_memory import NoMemory
from memory.visited_map import VisitedMap

batch_size = 4

obs = {
    "scan": torch.rand(batch_size, spec.N_BEAMS),
    "goal": torch.rand(batch_size, spec.GOAL_DIM),
    "visited_crop": torch.randint(
        0, 2,
        (batch_size, spec.CROP, spec.CROP)
    ).float()
}

no_memory = NoMemory()
visited_memory = VisitedMap()

no_features, _ = no_memory(obs)
visited_features, _ = visited_memory(obs)

print("No memory:", no_features.shape)
print("Visited memory:", visited_features.shape)

assert no_features.shape == (batch_size, 64)
assert visited_features.shape == (batch_size, 64)

print("All tests passed!")