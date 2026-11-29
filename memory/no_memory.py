import torch
import torch.nn as nn
from envs import spec

def mlp(in_dim, out_dim, hidden_dim = 128):
    """
        Two-layer MLP: in_dim -> hidden_dim -> out_dim, with ReLU after each layer.
    """
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
        nn.ReLU(),
    )

class NoMemory(nn.Module):
    def __init__(self, feature_dim = 64):
        super().__init__()
        self.feature_dim = feature_dim
        self.mlp = mlp(spec.N_BEAMS + spec.GOAL_DIM, feature_dim)

    def initial_hidden(self, batch_size, device = "cpu"):
        """
            Returns memory state at start of episode. None for this module.
        """
        return None
    
    def forward(self, obs, hidden = None):
        x = torch.cat([obs["scan"], obs["goal"]], dim = -1)
        return self.mlp(x), None
