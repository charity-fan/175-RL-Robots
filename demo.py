import os, sys, time
import numpy as np
import pandas as pd
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from envs.irsim_wrapper import IRSimNavEnv
from maps.generate_maps import TRAINING_SEEDS, TESTING_SEEDS
from memory.no_memory import NoMemory
from memory.visited_map import VisitedMap

TEST_SEEDS = list(TESTING_SEEDS)[:50]
TRAIN_EVAL_SEEDS = list(TRAINING_SEEDS)[:50]
MEMORY_TYPES = ("none", "visited", "recurrent")

# Identical for every memory condition so only memory differs
N_ENVS = 8   # keep fixed so runs are comparable; uses up to 8 CPU cores
PPO_KWARGS = dict(n_steps=512, batch_size=256, ent_coef=0.01, gamma=0.99, verbose=1)


class Extractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, memory_type="none"):
        super().__init__(observation_space, features_dim=64)
        # recurrent uses NoMemory here; RecurrentPPO adds the LSTM after the extractor
        self.memory = VisitedMap(feature_dim=64) if memory_type == "visited" else NoMemory(feature_dim=64)

    def forward(self, obs):
        return self.memory(obs)[0]


def env_memory_type(memory):
    # only the visited condition needs the env to fill in visited_crop
    return "visited" if memory == "visited" else "none"


def make_model(env, memory, seed):
    extractor = dict(features_extractor_class=Extractor,
                     features_extractor_kwargs=dict(memory_type=env_memory_type(memory)),
                     net_arch=dict(pi=[64], vf=[64]))
    if memory == "recurrent":
        return RecurrentPPO("MultiInputLstmPolicy", env, seed=seed,
                            policy_kwargs=dict(**extractor, lstm_hidden_size=64, n_lstm_layers=1),
                            **PPO_KWARGS)
    return PPO("MultiInputPolicy", env, seed=seed, policy_kwargs=extractor, **PPO_KWARGS)


def run_name(memory, seed):
    return f"ppo_{memory}_s{seed}"


def train(steps, memory, seed=0):
    name = run_name(memory, seed)
    os.makedirs("logs", exist_ok=True)
    env = VecMonitor(
        SubprocVecEnv([lambda: IRSimNavEnv(memory_type=env_memory_type(memory)) for _ in range(N_ENVS)]),
        filename=f"logs/{name}",
        info_keywords=("success", "collisions", "coverage"),
    )
    model = make_model(env, memory, seed)
    try:
        model.learn(steps, callback=CheckpointCallback(max(50_000 // N_ENVS, 1), f"checkpoints/{name}"))
        model.save(f"trained_{name}")
    finally:
        env.close()


def evaluate(path, memory, deterministic, seeds, render=False):
    env = IRSimNavEnv(memory_type=env_memory_type(memory), render_mode="human" if render else None)
    model = (RecurrentPPO if memory == "recurrent" else PPO).load(path)
    model.set_random_seed(0)
    rows = []
    try:
        for s in seeds:
            obs, _ = env.reset(options={"map_seed": s})
            state, episode_start = None, np.ones((1,), dtype=bool)
            if render:
                time.sleep(2)
            done, total = False, 0.0
            while not done:
                if memory == "recurrent":
                    action, state = model.predict(obs, state=state, episode_start=episode_start,
                                                  deterministic=deterministic)
                    episode_start = np.zeros((1,), dtype=bool)
                else:
                    action, _ = model.predict(obs, deterministic=deterministic)
                obs, r, term, trunc, info = env.step(int(action))
                total += r
                done = term or trunc
            rows.append(dict(map_seed=s, success=info["success"], collided=info["stuck"],
                             timeout=info["timeout"], collisions=info["collisions"],
                             steps=info["steps"], coverage=info["coverage"], ret=total))
            print(rows[-1])
    finally:
        env.close()

    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    tag = "det" if deterministic else "stoch"
    which = "train" if seeds is TRAIN_EVAL_SEEDS else "test"
    out = f"results/{os.path.basename(path)}_{which}_{tag}.csv"
    df.to_csv(out, index=False)

    succ = df[df.success]
    print(f"\n{path} [{which} maps, {tag}]")
    print(f"  success      {df.success.mean():.0%}  ({df.success.sum()}/{len(df)})")
    print(f"  collided     {df.collided.mean():.0%}   timeout {df.timeout.mean():.0%}")
    print(f"  steps (succ) {succ.steps.mean() if len(succ) else float('nan'):.0f}")
    print(f"  coverage     {df.coverage.mean():.2f}")
    print(f"  collisions   {df.collisions.mean():.1f}/episode   return {df.ret.mean():.2f}")
    print(f"  saved {out}")


def plot(names):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name in names:
        df = pd.read_csv(f"logs/{name}.monitor.csv", skiprows=1)
        steps = df.l.cumsum()
        ax[0].plot(steps, df.success.astype(float).rolling(200, min_periods=20).mean(), label=name)
        ax[1].plot(steps, df.coverage.rolling(200, min_periods=20).mean(), label=name)
    ax[0].set(title="Training success rate (rolling 200 eps)", xlabel="actions")
    ax[1].set(title="Training coverage (rolling 200 eps)", xlabel="actions")
    ax[0].legend()
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/training_curves.png", dpi=100)
    print("saved results/training_curves.png")


def arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


if __name__ == "__main__":
    mode = sys.argv[1]
    memory = arg("--memory", "none")
    assert memory in MEMORY_TYPES, f"--memory must be one of {MEMORY_TYPES}"
    seed = int(arg("--seed", 0))

    if mode == "check":
        env = IRSimNavEnv(memory_type=env_memory_type(memory))
        check_env(env)
        env.close()
        print("OK")
    elif mode == "train":
        train(int(sys.argv[2]), memory, seed)
    elif mode == "eval":
        evaluate(sys.argv[2], memory,
                 deterministic="--stochastic" not in sys.argv,
                 seeds=TRAIN_EVAL_SEEDS if "--train-maps" in sys.argv else TEST_SEEDS,
                 render="--render" in sys.argv)
    elif mode == "plot":
        plot(sys.argv[2:])
    else:
        raise ValueError(f"Unknown mode: {mode}")
