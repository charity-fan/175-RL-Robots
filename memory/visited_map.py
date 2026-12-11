import torch
import torch.nn as nn
from envs import spec
from memory.no_memory import mlp

class VisitedMap(nn.Module):
    def __init__(self, feature_dim = 64, crop_feature_dim = 64):
        super().__init__()
        self.feature_dim = feature_dim

        # Vector branch
        self.mlp = mlp(spec.N_BEAMS + spec.GOAL_DIM, feature_dim)

        # Crop branch
        self.cnn = nn.Sequential(
            nn.Conv2d(spec.CROP_CHANNELS, 16, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size = 3, stride = 2, padding = 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, crop_feature_dim),
            nn.ReLU(),
        )

        self.fuse = nn.Sequential(
            nn.Linear(feature_dim + crop_feature_dim, feature_dim),
            nn.ReLU(),
        )

    def initial_hidden(self, batch_size, device="cpu"):
        """
            No recurrent state (memory is the crop supplied by the env)
        """
        return None

    def forward(self, obs, hidden = None):
        a = self.mlp(torch.cat([obs["scan"], obs["goal"]], dim=-1))

        crop = obs["visited_crop"]
        if crop.ndim == 3:            # (B, H, W) -> (B, 1, H, W): add the channel dim
            crop = crop.unsqueeze(1)
        b = self.cnn(crop)

        return self.fuse(torch.cat([a, b], dim=-1)), None
