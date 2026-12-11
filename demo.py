import sys, time
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env

from envs.irsim_wrapper import IRSimNavEnv
from maps.generate_maps import TRAINING_SEEDS, TESTING_SEEDS
from memory.no_memory import NoMemory

TEST_SEEDS = list(TESTING_SEEDS)[:50]

class Extractor(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim = 64)
        self.memory = NoMemory(feature_dim = 64)

    def forward(self, obs):
        return self.memory(obs)[0]

def make_model(env, recurrent=False):
    if recurrent:
        return RecurrentPPO("MultiInputLstmPolicy", env,
                            policy_kwargs=dict(features_extractor_class=Extractor,
                                               lstm_hidden_size=64,
                                               n_lstm_layers=1,
                                               net_arch=dict(pi=[64], vf=[64])),
                            n_steps=2048, batch_size=64, ent_coef=0.005, seed=0, verbose=1)
    
    return PPO("MultiInputPolicy", env,
               policy_kwargs=dict(features_extractor_class=Extractor,
                                  net_arch=dict(pi=[64], vf=[64])),
               n_steps=2048, batch_size=64, ent_coef=0.01, seed=0, verbose=1)

def train(steps, recurrent=False):
    suffix = "_recurrent" if recurrent else ""
    env = Monitor(IRSimNavEnv(), info_keywords=("success", "collision"))
    model = make_model(env, recurrent)
    model.save(f"untrained{suffix}")
    model.learn(steps, callback=CheckpointCallback(10_000, f"checkpoints{suffix}"))
    model.save(f"trained{suffix}")
    env.close()

def evaluate(path, render, recurrent=False):
    env = IRSimNavEnv(render_mode="human" if render else None)
    model = (RecurrentPPO if recurrent else PPO).load(path)
    model.set_random_seed(0)
    wins = collisions = timeouts = 0
    for s in TEST_SEEDS:
        obs, _ = env.reset(options={"map_seed": s})
        state = None                                   # fresh memory for every map
        episode_start = np.ones((1,), dtype=bool)
        if render:
            time.sleep(2)
        done, total = False, 0.0
        while not done:
            if recurrent:
                action, state = model.predict(obs, state=state,
                                              episode_start=episode_start,
                                              deterministic=False)
                episode_start = np.zeros((1,), dtype=bool)
            else:
                action, _ = model.predict(obs, deterministic=False)
            obs, r, term, trunc, info = env.step(int(action))
            total += r
            done = term or trunc
        wins += info["success"]
        collisions += info["collision"]
        timeouts += info["timeout"]
        print(s, {k: info[k] for k in ("success", "collision", "timeout", "steps", "goal_dist")},
              f"return={total:.2f}")
    print(f"{path}: {wins}/{len(TEST_SEEDS)} successes, "
          f"{collisions} collisions, {timeouts} timeouts")
    env.close()

if __name__ == "__main__":
    mode = sys.argv[1]
    recurrent = "--recurrent" in sys.argv
    if mode == "check":
        env = IRSimNavEnv()
        check_env(env)
        env.close()
        print("OK")
    elif mode == "train":
        train(int(sys.argv[2]), recurrent=recurrent)
    else:
        evaluate(sys.argv[2], render="--render" in sys.argv, recurrent=recurrent)
