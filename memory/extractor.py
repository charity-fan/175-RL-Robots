from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from memory.no_memory import NoMemory
from memory.visited_map import VisitedMap


class Extractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, memory_type="none"):
        super().__init__(observation_space, features_dim=64)

        if memory_type == "none":
            self.memory = NoMemory(feature_dim=64)

        elif memory_type == "visited":
            self.memory = VisitedMap(feature_dim=64)

        else:
            raise ValueError(f"Unknown memory type: {memory_type}")

    def forward(self, obs):
        return self.memory(obs)[0]