"""Entrena PPO / DQN / QR-DQN con las mismas reglas de entorno.

Ejemplo:  python train.py --algo ppo --steps 100000 --seed 0
Guarda:   models/{algo}_{perfil}_s{seed}_{steps}.zip   y logs en runs/
"""
import argparse
import os

import torch
from sb3_contrib import QRDQN
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from make_env import ENV_VERSION, RESCUE_MODE, baby_detector_in_use, make_env

p = argparse.ArgumentParser()
p.add_argument("--algo", choices=["ppo", "dqn", "qrdqn"], default="ppo")
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--profile", default="balanced")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--stall", type=int, default=400)
p.add_argument("--max_steps", type=int, default=2000)
p.add_argument("--buffer", type=int, default=30000, help="tamaño del replay (DQN/QR-DQN), ~28 MB por cada 1000 transiciones")
p.add_argument("--threads", type=int, default=2, help="hilos de torch (útil al correr varios procesos)")
p.add_argument("--eps_final", type=float, default=0.05,
               help="DQN/QR-DQN: epsilon final. Sin fijarlo, SB3 usa 0.05 en DQN y 0.01 en QR-DQN")
p.add_argument("--lr", type=float, default=None, help="tasa de aprendizaje común (por defecto: la de cada algoritmo en SB3)")
args = p.parse_args()

torch.set_num_threads(args.threads)
print(f"Entorno v{ENV_VERSION} | rescate de Baby Mario: {RESCUE_MODE} | detector: {baby_detector_in_use()} | "
      f"perfil: {args.profile} | semilla: {args.seed}")


class EpisodeStats(BaseCallback):
    """Registra en TensorBoard los componentes de recompensa por episodio."""
    KEYS = ("max_x", "ep_r_progress", "ep_r_items", "ep_r_damage", "ep_hits", "death",
            "ep_rescues", "ep_lost_events")

    def _on_step(self):
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                for k in self.KEYS:
                    self.logger.record_mean(f"episode/{k}", float(ep[k]))
        return True


env = DummyVecEnv([lambda: make_env(args.profile, seed=args.seed,
                                    stall_steps=args.stall, max_steps=args.max_steps)])
env = VecFrameStack(env, 4)

common = dict(tensorboard_log="./runs", seed=args.seed, verbose=1)
if args.lr is not None:
    common["learning_rate"] = args.lr
if args.algo == "ppo":
    model = PPO("CnnPolicy", env, n_steps=512, batch_size=64, n_epochs=4, **common)
else:
    Algo = DQN if args.algo == "dqn" else QRDQN
    model = Algo("CnnPolicy", env, buffer_size=args.buffer, learning_starts=2_000,
                 train_freq=4, target_update_interval=1_000, exploration_fraction=0.3,
                 exploration_final_eps=args.eps_final,
                 optimize_memory_usage=True,
                 replay_buffer_kwargs=dict(handle_timeout_termination=False), **common)

name = f"{args.algo}_{args.profile}_s{args.seed}"
os.makedirs("models", exist_ok=True)
ckpt = CheckpointCallback(save_freq=max(args.steps // 4, 1000), save_path="models/ckpt",
                          name_prefix=name)
model.learn(total_timesteps=args.steps, callback=[EpisodeStats(), ckpt], tb_log_name=name)
model.save(f"models/{name}_{args.steps}")
env.close()
print("Listo.")
