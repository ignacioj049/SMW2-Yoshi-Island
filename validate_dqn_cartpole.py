import csv
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from algos import load_agent
from algos.common import HYPERPARAMS
import train_own

torch.set_num_threads(2)


def evaluate(act):
    env = gym.make("CartPole-v1")
    rewards = []
    for seed in range(10000, 10020):
        obs, _ = env.reset(seed=seed)
        total = 0.0
        done = False
        while not done:
            obs, reward, term, trunc, _ = env.step(int(act(obs[None])[0]))
            total += reward
            done = term or trunc
        rewards.append(total)
    env.close()
    return rewards


rows = []
start = time.perf_counter()
train_own.main(["--algo", "dqn-own", "--env", "CartPole-v1", "--steps", "50000", "--seed", "0"])
own = load_agent("dqn-own", "models/dqn-own_cartpole_s0_50000")
rewards = evaluate(lambda obs: own.act(obs, deterministic=True))
rows.append(dict(algo="dqn-own", seed=0, steps=50000, eval_episodes=20,
                 mean=float(np.mean(rewards)), std=float(np.std(rewards)),
                 min=min(rewards), max=max(rewards), seconds=round(time.perf_counter() - start, 2)))
print(json.dumps(rows[-1]), flush=True)

hp = HYPERPARAMS["dqn"]
start = time.perf_counter()
env = Monitor(gym.make("CartPole-v1"))
sb3 = DQN("MlpPolicy", env, seed=0, device="cpu", learning_rate=hp["lr"],
          buffer_size=hp["buffer_size"], learning_starts=hp["learning_starts"],
          batch_size=hp["batch_size"], gamma=hp["gamma"], train_freq=hp["train_freq"],
          gradient_steps=hp["gradient_steps"], target_update_interval=hp["target_update_interval"],
          tau=hp["tau"], exploration_fraction=hp["exploration_fraction"],
          exploration_initial_eps=hp["eps_initial"], exploration_final_eps=hp["eps_final"],
          max_grad_norm=hp["max_grad_norm"],
          policy_kwargs=dict(optimizer_kwargs=dict(eps=hp["adam_eps"])),
          tensorboard_log="runs")
sb3.learn(50000, tb_log_name="dqn_cartpole_s0")
sb3.save("models/dqn_cartpole_s0_50000")
env.close()
rewards = evaluate(lambda obs: sb3.predict(obs, deterministic=True)[0])
rows.append(dict(algo="dqn-sb3", seed=0, steps=50000, eval_episodes=20,
                 mean=float(np.mean(rewards)), std=float(np.std(rewards)),
                 min=min(rewards), max=max(rewards), seconds=round(time.perf_counter() - start, 2)))
print(json.dumps(rows[-1]), flush=True)
with open("results/dqn_cartpole_validation.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
