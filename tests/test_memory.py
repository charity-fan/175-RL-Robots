import torch
from envs import spec
from memory.no_memory import NoMemory
from memory.visited_map import VisitedMap
from memory.recurrent import Recurrent

B = 4

def fake_obs():
    return {
        "scan": torch.rand(B, spec.N_BEAMS),
        "goal": torch.rand(B, spec.GOAL_DIM),
        "visited_crop": torch.rand(B, spec.CROP_CHANNELS, spec.CROP_SIZE, spec.CROP_SIZE),
    }

def test_output_shapes_and_nans():
    for cls in (NoMemory, VisitedMap, Recurrent):
        m = cls()
        out, _ = m(fake_obs(), m.initial_hidden(B))
        assert out.shape == (B, m.feature_dim)
        assert not torch.isnan(out).any()

def test_recurrent_hidden_state():
    m = Recurrent()
    h0 = m.initial_hidden(B)
    _, h1 = m(fake_obs(), h0)
    assert h1.shape == h0.shape
    assert torch.count_nonzero(h0) == 0      # starts at zeros
    assert not torch.equal(h0, h1)           # changes after a step

def test_gradients_flow():
    for cls in (NoMemory, VisitedMap, Recurrent):
        m = cls()
        out, _ = m(fake_obs(), m.initial_hidden(B))
        out.sum().backward()
        assert all(p.grad is not None for p in m.parameters())