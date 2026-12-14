"""Entrena PPO / DQN / QR-DQN (v2).

Ejemplos:  python train_v2.py --algo ppo   --steps 300000 --seed 0 --n_envs 8
           python train_v2.py --algo dqn   --steps 300000 --seed 0
           python train_v2.py --algo qrdqn --steps 300000 --seed 0
Guarda:    models/{algo}_{perfil}_s{seed}_{steps}.zip, checkpoints en models/ckpt/ y logs en runs/
           (con MARIO_MACROS=1 el nombre lleva -macro: {algo}_{perfil}-macro_s{seed}_...)

Cambios respecto a train.py:
  1. DQN / QR-DQN: optimize_memory_usage=False y handle_timeout_termination=True. Así un final por
     stall o timeout (truncamiento) ya no cuenta como muerte, igual que en PPO. Cuesta el doble de RAM.
  2. PPO: --n_envs emuladores en procesos separados (SubprocVecEnv), n_steps=128, batch 256,
     ent_coef 0.01, clip_range y learning_rate con decaimiento lineal (valores de Atari del RL Zoo).
  3. DQN y QR-DQN usan el mismo epsilon final (--eps_final, 0.05) y se imprime al empezar.
Si cambias reglas del entorno (stall, acciones, recompensa), sube ENV_VERSION en make_env.py.
"""
import argparse
import os

import torch
from sb3_contrib import QRDQN
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack

from make_env import ENV_VERSION, RESCUE_MODE, USE_MACROS, baby_detector_in_use, make_env, start_state_in_use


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


def env_actions_label():
    return "9 + 2 macro-acciones (MARIO_MACROS=1)" if USE_MACROS else "9"


def linear_schedule(initial_value):
    """Decae linealmente de initial_value a 0 (progress va de 1 a 0 durante el entrenamiento)."""
    def schedule(progress_remaining):
        return progress_remaining * initial_value
    return schedule


def make_thunk(args, rank):
    """Cada entorno recibe una semilla distinta (args.seed + 10000 * rank; rank 0 = igual que train.py)."""
    def _init():
        return make_env(args.profile, seed=args.seed + 10_000 * rank,
                        stall_steps=args.stall, max_steps=args.max_steps)
    return _init


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=["ppo", "dqn", "qrdqn"], default="ppo")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--profile", default="balanced")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stall", type=int, default=400)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--n_envs", type=int, default=8, help="solo PPO: emuladores en paralelo (DQN/QR-DQN siempre 1)")
    p.add_argument("--buffer", type=int, default=30000,
                   help="replay (DQN/QR-DQN): ~56 MB por cada 1000 transiciones (el doble que con optimize_memory_usage)")
    p.add_argument("--threads", type=int, default=2, help="hilos de torch (útil al correr varios procesos)")
    p.add_argument("--eps_final", type=float, default=0.05, help="DQN/QR-DQN: epsilon final (el mismo para ambos)")
    p.add_argument("--lr", type=float, default=None, help="tasa de aprendizaje fija (por defecto: la de cada algoritmo)")
    args = p.parse_args()

    n_envs = args.n_envs if args.algo == "ppo" else 1
    torch.set_num_threads(args.threads)
    print(f"Entorno v{ENV_VERSION} | rescate de Baby Mario: {RESCUE_MODE} | detector: {baby_detector_in_use()} | "
          f"perfil: {args.profile} | semilla: {args.seed} | algoritmo: {args.algo} | entornos: {n_envs}")
    print(f"Inicio de cada episodio: {start_state_in_use()} | acciones: {env_actions_label()}")
    if args.algo != "ppo":
        gb = args.buffer * 2 * 84 * 84 * 4 / 1e9
        print(f"epsilon final: {args.eps_final} | replay: {args.buffer} transiciones (~{gb:.1f} GB de RAM)")

    thunks = [make_thunk(args, i) for i in range(n_envs)]
    env = SubprocVecEnv(thunks) if n_envs > 1 else DummyVecEnv(thunks)
    env = VecFrameStack(env, 4)

    common = dict(tensorboard_log="./runs", seed=args.seed, verbose=1)
    if args.algo == "ppo":
        common["learning_rate"] = args.lr if args.lr is not None else linear_schedule(2.5e-4)
        model = PPO("CnnPolicy", env, n_steps=128, batch_size=256, n_epochs=4, ent_coef=0.01,
                    vf_coef=0.5, clip_range=linear_schedule(0.1), **common)
    else:
        if args.lr is not None:
            common["learning_rate"] = args.lr
        Algo = DQN if args.algo == "dqn" else QRDQN
        model = Algo("CnnPolicy", env, buffer_size=args.buffer, learning_starts=2_000,
                     train_freq=4, target_update_interval=1_000, exploration_fraction=0.3,
                     exploration_final_eps=args.eps_final,
                     optimize_memory_usage=False,
                     replay_buffer_kwargs=dict(handle_timeout_termination=True), **common)

    # con macro-acciones el nombre lleva "-macro" (p. ej. dqn_balanced-macro_s0) para no pisar corridas de 9 acciones
    name = f"{args.algo}_{args.profile}{'-macro' if USE_MACROS else ''}_s{args.seed}"
    os.makedirs("models", exist_ok=True)
    # save_freq cuenta llamadas al callback, y cada llamada avanza n_envs pasos: se divide entre n_envs
    ckpt = CheckpointCallback(save_freq=max(args.steps // 4 // n_envs, 1), save_path="models/ckpt",
                              name_prefix=name)
    model.learn(total_timesteps=args.steps, callback=[EpisodeStats(), ckpt], tb_log_name=name)
    model.save(f"models/{name}_{args.steps}")
    env.close()
    print("Listo.")


if __name__ == "__main__":
    main()
