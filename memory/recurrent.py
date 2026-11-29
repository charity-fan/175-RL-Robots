import torch
import torch.nn as nn
from envs import spec
from memory.no_memory import mlp

class Recurrent(nn.Module):
    def __init__(self, feature_dim = 64, rnn_dim = 64):
        super().__init__()
        self.feature_dim = rnn_dim
        self.rnn_dim = rnn_dim

        # Front end: scan + goal -> feature_dim (same as NoMemory)
        self.mlp = mlp(spec.N_BEAMS + spec.GOAL_DIM, feature_dim)

        # Memory: combines current features with the previous hidden state
        self.gru = nn.GRU(
            input_size = feature_dim, 
            hidden_size = rnn_dim, 
            batch_first = True
        )

    def initial_hidden(self, batch_size, device = "cpu"):
        """
            Zeros at episode start. 
            Shape (num_layers=1, B, rnn_dim).
        """
        return torch.zeros(1, batch_size, self.rnn_dim, device=device)

    def forward(self, obs, hidden = None):
        """obs["scan"]: (B, N_BEAMS), obs["goal"]: (B, GOAL_DIM), float32.
        hidden: (1, B, rnn_dim). One time step per call.
        Returns (features of shape (B, rnn_dim), new hidden of shape (1, B, rnn_dim))."""
        x = self.mlp(torch.cat([obs["scan"], obs["goal"]], dim=-1))   # (B, feature_dim)
        out, new_hidden = self.gru(x.unsqueeze(1), hidden)            # (B, 1, rnn_dim), (1, B, rnn_dim)
        return out.squeeze(1), new_hidden
    