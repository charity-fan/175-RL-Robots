import sys
import time

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env

from envs.irsim_wrapper import IRSimNavEnv
from maps.generate_maps import TRAINING_SEEDS, TESTING_SEEDS
from memory.extractor import Extractor
from agents.dqn import make_dqn_model

#TEST_SEEDS = list(TESTING_SEEDS)[:50]
TEST_SEEDS = [0]


def make_model(env, memory_type="none",
               algorithm="ppo", seed=0):

    if algorithm == "dqn":
        return make_dqn_model(
            env, memory_type, seed
        )

    elif algorithm == "ppo":
        return PPO(
            "MultiInputPolicy",
            env,

            policy_kwargs=dict(
                features_extractor_class=Extractor,
                features_extractor_kwargs=dict(
                    memory_type=memory_type
                ),
                net_arch=dict(pi=[64], vf=[64])
            ),

            n_steps=2048,
            batch_size=64,
            ent_coef=0.01,
            seed=seed,
            verbose=1
        )

    else:
        raise ValueError(
            f"Unknown algorithm: {algorithm}"
        )


def train(steps, memory_type="none",
          algorithm="ppo", seed=0):

    env = Monitor(
        IRSimNavEnv(
            memory_type=memory_type,
            seed_pool=[0]
        ),
        info_keywords=("success", "collision")
    )

    model = make_model(
        env,
        memory_type=memory_type,
        algorithm=algorithm,
        seed=seed
    )

    name = f"{algorithm}_{memory_type}"

    try:
        model.save(f"untrained_{name}")

        model.learn(
            total_timesteps=steps,
            callback=CheckpointCallback(
                save_freq=10_000,
                save_path=f"checkpoints/{name}"
            )
        )

        model.save(f"trained_{name}")

    finally:
        env.close()

def evaluate(path, render=False, algorithm="ppo"):

    if algorithm == "dqn":
        model = DQN.load(path)

        memory_module = (
            model.q_net.features_extractor.memory
        )

    elif algorithm == "ppo":
        model = PPO.load(path)

        memory_module = (
            model.policy.features_extractor.memory
        )

    else:
        raise ValueError(
            f"Unknown algorithm: {algorithm}"
        )

    memory_type = model.policy_kwargs.get(
        "features_extractor_kwargs", {}
    ).get("memory_type", "none")

    env = IRSimNavEnv(
        memory_type=memory_type,
        render_mode="human" if render else None
    )

    print("Algorithm:", algorithm)
    print("Memory type:", memory_type)
    print("Memory module:", type(memory_module).__name__)

    model.set_random_seed(0)

    wins = 0
    collisions = 0
    timeouts = 0
    total_return = 0
    total_steps = 0

    try:
        for s in TEST_SEEDS:

            obs, _ = env.reset(
                options={"map_seed": s}
            )

            if render:
                time.sleep(2)

            done = False
            episode_return = 0.0

            while not done:

                action, _ = model.predict(
                    obs, deterministic=True
                )

                obs, reward, term, trunc, info = env.step(
                    int(action)
                )

                episode_return += reward
                done = term or trunc

            wins += info["success"]
            collisions += info["collision"]
            timeouts += info["timeout"]

            total_return += episode_return
            total_steps += info["steps"]

            print(
                s,
                {k: info[k] for k in (
                    "success", "collision",
                    "timeout", "steps", "goal_dist"
                )},
                f"return={episode_return:.2f}"
            )

        n = len(TEST_SEEDS)

        print("\nEvaluation Results")
        print("Algorithm:", algorithm)
        print("Memory:", memory_type)
        print(f"Success rate: {wins / n:.2%}")
        print(f"Collision rate: {collisions / n:.2%}")
        print(f"Timeout rate: {timeouts / n:.2%}")
        print(f"Average return: {total_return / n:.2f}")
        print(f"Average steps: {total_steps / n:.2f}")

    finally:
        env.close()


if __name__ == "__main__":

    mode = sys.argv[1]

    if mode == "check":

        memory_type = (
            sys.argv[2] if len(sys.argv) > 2
            else "none"
        )

        env = IRSimNavEnv(memory_type=memory_type)
        check_env(env)
        env.close()

        print("OK")

    elif mode == "train":

        steps = int(sys.argv[2])

        memory_type = (
            sys.argv[3] if len(sys.argv) > 3
            else "none"
        )

        algorithm = (
            sys.argv[4] if len(sys.argv) > 4
            else "ppo"
        )

        train(steps, memory_type, algorithm)

    elif mode == "eval":

        path = sys.argv[2]

        algorithm = (
            sys.argv[3]
            if len(sys.argv) > 3
            and sys.argv[3] != "--render"
            else "ppo"
        )

        evaluate(
            path,
            render="--render" in sys.argv,
            algorithm=algorithm
        )

    else:
        raise ValueError(f"Unknown mode: {mode}")


# import sys, time
# from stable_baselines3 import PPO
# from stable_baselines3.common.monitor import Monitor
# from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
# from stable_baselines3.common.callbacks import CheckpointCallback
# from stable_baselines3.common.env_checker import check_env

# from envs.irsim_wrapper import IRSimNavEnv
# from maps.generate_maps import TRAINING_SEEDS, TESTING_SEEDS
# from memory.no_memory import NoMemory

# TEST_SEEDS = list(TESTING_SEEDS)[:5]

# class Extractor(BaseFeaturesExtractor):
#     def __init__(self, observation_space):
#         super().__init__(observation_space, features_dim = 64)
#         self.memory = NoMemory(feature_dim = 64)

#     def forward(self, obs):
#         return self.memory(obs)[0]

# def make_model(env):
#     return PPO("MultiInputPolicy", env,
#                policy_kwargs=dict(features_extractor_class=Extractor,
#                                   net_arch=dict(pi=[64], vf=[64])),
#                n_steps=2048, batch_size=64, ent_coef=0.01, seed=0, verbose=1)

# def train(steps):
#     env = Monitor(IRSimNavEnv(), info_keywords=("success", "collision"))
#     model = make_model(env)
#     model.save("untrained")
#     model.learn(steps, callback=CheckpointCallback(10_000, "checkpoints"))
#     model.save("trained")
#     env.close()

# def evaluate(path, render):
#     env = IRSimNavEnv(render_mode="human" if render else None)
#     model = PPO.load(path)
#     model.set_random_seed(0)
#     wins = 0
#     for s in TEST_SEEDS:
#         obs, _ = env.reset(options={"map_seed": s})
#         if render:
#             time.sleep(2)
#         done, total = False, 0.0
#         while not done:
#             action, _ = model.predict(obs, deterministic=False)
#             obs, r, term, trunc, info = env.step(int(action))
#             total += r
#             done = term or trunc
#         wins += info["success"]
#         print(s, {k: info[k] for k in ("success", "collision", "timeout", "steps", "goal_dist")},
#               f"return={total:.2f}")
#     print(f"{path}: {wins}/{len(TEST_SEEDS)} successes")
#     env.close()

# if __name__ == "__main__":
#     mode = sys.argv[1]
#     if mode == "check":
#         env = IRSimNavEnv()
#         check_env(env)
#         env.close()
#         print("OK")
#     elif mode == "train":
#         train(int(sys.argv[2]))
#     else:
#         evaluate(sys.argv[2], render="--render" in sys.argv)
