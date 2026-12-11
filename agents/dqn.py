from stable_baselines3 import DQN
from memory.extractor import Extractor

# This creates a DQN model
# We are using the Extractor class to handle 
# different types of memory for the DQN model.
# That is why we use MultiInputPolicy so that the 
# model can handle multiple input types (such as memory).

# VIVIANA'S NOTE: TUNE THESE HYPERPARAMETERS IF NEEDED

def make_dqn_model(env, memory_type="none", seed=0):

    return DQN(
        "MultiInputPolicy",
        env,

        policy_kwargs=dict(
            features_extractor_class=Extractor,
            features_extractor_kwargs=dict(
                memory_type=memory_type
            ),
            net_arch=[64]
        ),

        learning_rate=1e-4,
        buffer_size=100_000,
        learning_starts=1_000,
        batch_size=64,

        gamma=0.995,
        train_freq=4,
        gradient_steps=1,

        target_update_interval=1_000,

        exploration_initial_eps=1.0,
        exploration_final_eps=0.1,
        exploration_fraction=0.5,


        seed=seed,
        verbose=1
    )