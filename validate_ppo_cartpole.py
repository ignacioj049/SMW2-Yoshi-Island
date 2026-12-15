"""Valida el PPO propio en CartPole-v1 y lo compara con SB3 PPO (mismos hiperparámetros de HYPERPARAMS["ppo"]).

    python validate_ppo_cartpole.py                          # 3 semillas, 100000 pasos
    python validate_ppo_cartpole.py --steps 50000 --seeds 0  # prueba rápida
Escribe results/ppo_cartpole_validation.csv (un renglón por algoritmo y semilla).
Evaluación: política determinista (argmax), 20 episodios con semillas fijas. CartPole-v1 llega como máximo a 500.
Se comparan TRES variantes:
  ppo-own         el PPO propio (encoder MLP compartido, ReLU, cabezas lineales)
  ppo-sb3-shared  SB3 con EXACTAMENTE la misma red  -> la comparación justa: deben dar resultados parecidos
  ppo-sb3-mlp     SB3 MlpPolicy estándar (redes separadas para política y valor, tanh) -> solo de referencia
En CartPole los retornos son grandes (hasta ~100) y con un encoder compartido la pérdida de valor domina, así que las dos
variantes compartidas aprenden lento (~60-110 en 100k pasos) y la MlpPolicy estándar llega a ~490. Eso es arquitectura, no un
error del PPO propio. En Mario las recompensas son pequeñas y SB3 también usa una NatureCNN compartida (CnnPolicy).
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor  # noqa: E402

import train_own  # noqa: E402
from algos import load_agent  # noqa: E402
from algos.common import HYPERPARAMS, linear_schedule  # noqa: E402


class SharedMLP(BaseFeaturesExtractor):
    """Misma red que algos.common.make_encoder((4,)): MLP 64-64 con ReLU (las cabezas son lineales)."""

    def __init__(self, space):
        super().__init__(space, 64)
        self.net = torch.nn.Sequential(torch.nn.Linear(4, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU())

    def forward(self, x):
        return self.net(x)


def evaluate(act, episodes=20):
    env = gym.make("CartPole-v1")
    rewards = []
    for seed in range(10000, 10000 + episodes):
        obs, _ = env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            obs, reward, term, trunc, _ = env.step(int(act(obs[None])[0]))
            total += reward
            done = term or trunc
        rewards.append(total)
    env.close()
    return rewards


def row(algo, seed, steps, rewards, t0):
    return dict(algo=algo, seed=seed, steps=steps, eval_episodes=len(rewards), mean=float(np.mean(rewards)),
                std=float(np.std(rewards)), min=min(rewards), max=max(rewards), seconds=round(time.perf_counter() - t0, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--only", choices=["own", "sb3"], default=None, help="own = solo el propio; sb3 = solo las dos de SB3")
    args = p.parse_args()
    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    hp, rows = HYPERPARAMS["ppo"], []
    for seed in args.seeds:
        if args.only != "sb3":
            t0 = time.perf_counter()
            train_own.main(["--algo", "ppo-own", "--env", "CartPole-v1", "--steps", str(args.steps),
                            "--seed", str(seed), "--n_envs", str(hp["n_envs"])])
            own = load_agent("ppo-own", f"models/ppo-own_cartpole_s{seed}_{args.steps}")
            rows.append(row("ppo-own", seed, args.steps, evaluate(lambda o: own.act(o, deterministic=True)), t0))
            print(json.dumps(rows[-1]), flush=True)
        if args.only != "own":
            for label, kwargs in (("ppo-sb3-shared", dict(features_extractor_class=SharedMLP, net_arch=dict(pi=[], vf=[]))),
                                  ("ppo-sb3-mlp", dict())):
                t0 = time.perf_counter()
                env = make_vec_env("CartPole-v1", n_envs=hp["n_envs"], seed=seed)
                sb3 = PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=hp["n_steps"], batch_size=hp["batch_size"],
                          n_epochs=hp["n_epochs"], learning_rate=linear_schedule(hp["lr"]), gamma=hp["gamma"],
                          gae_lambda=hp["gae_lambda"], clip_range=linear_schedule(hp["clip_range"]),
                          ent_coef=hp["ent_coef"], vf_coef=hp["vf_coef"], max_grad_norm=hp["max_grad_norm"],
                          normalize_advantage=hp["normalize_advantage"],
                          policy_kwargs=dict(optimizer_kwargs=dict(eps=hp["adam_eps"]), **kwargs),
                          tensorboard_log="runs")
                sb3.learn(args.steps, tb_log_name=f"{label}_cartpole_s{seed}")
                env.close()
                rows.append(row(label, seed, args.steps, evaluate(lambda o: sb3.predict(o, deterministic=True)[0]), t0))
                print(json.dumps(rows[-1]), flush=True)
    with open("results/ppo_cartpole_validation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for algo in sorted({r["algo"] for r in rows}):
        m = [r["mean"] for r in rows if r["algo"] == algo]
        print(f"{algo}: media entre semillas {np.mean(m):.1f} (min {min(m):.1f}, max {max(m):.1f})")


if __name__ == "__main__":
    main()
