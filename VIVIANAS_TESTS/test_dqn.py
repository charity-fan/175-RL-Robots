import torch

from agents.dqn import make_dqn_model
from envs.irsim_wrapper import IRSimNavEnv


for memory_type in ("none", "visited"):

    env = IRSimNavEnv(
        memory_type=memory_type
    )

    try:
        model = make_dqn_model(
            env, memory_type
        )

        obs, _ = env.reset(seed=0)

        # Verify action prediction
        action, _ = model.predict(
            obs, deterministic=True
        )

        assert env.action_space.contains(
            int(action)
        )

        # Convert observation into tensors
        obs_tensor, _ = model.policy.obs_to_tensor(obs)

        # Calculate Q-values
        with torch.no_grad():
            q_values = model.q_net(obs_tensor)

        print("Memory:", memory_type)
        print("Q-values:", q_values)
        print("Shape:", q_values.shape)
        print("Selected action:", action)

        assert q_values.shape == (1, 3)
        assert torch.isfinite(q_values).all()

        print("Test passed!\n")

    finally:
        env.close()