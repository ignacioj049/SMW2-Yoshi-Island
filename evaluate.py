"""Evalúa un modelo entrenado con las MISMAS reglas que el entrenamiento.

Ejemplo:  python evaluate.py --algo ppo --seed 0 --steps 100000 --episodes 20
Guarda:   results/eval_{algo}_{perfil}_s{seed}.csv

Por defecto usa la política estocástica: PPO muestrea su distribución de acciones y DQN / QR-DQN usan
epsilon-greedy con el MISMO epsilon (--eval_eps, 0.05). En un emulador determinista la política
determinista tiende a repetir exactamente el mismo episodio. --deterministic da la política voraz. Lo que elijas debe ser igual para todos los algoritmos y
declararse en el informe.
"""
import argparse
import csv
import os
import time

import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from algos import ALGOS, load_agent
from make_env import ENV_VERSION, RESCUE_MODE, make_env

FIELDS = ["algo", "profile", "train_seed", "episode", "steps", "total_reward", "max_x",
          "r_progress", "r_items", "r_damage", "hits", "rescues", "lost_events", "detector", "end_reason", "level_clear"]

p = argparse.ArgumentParser()
p.add_argument("--algo", choices=ALGOS, required=True)
p.add_argument("--profile", default="balanced")
p.add_argument("--seed", type=int, default=0, help="semilla del ENTRENAMIENTO")
p.add_argument("--steps", type=int, default=None, help="pasos de entrenamiento (para armar el nombre)")
p.add_argument("--model", default=None, help="ruta del modelo (sustituye al nombre automático)")
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--eval_seed", type=int, default=1000, help="semilla base de la evaluación")
p.add_argument("--stall", type=int, default=400)
p.add_argument("--max_steps", type=int, default=2000)
p.add_argument("--deterministic", action="store_true", help="política voraz (análisis de sensibilidad)")
p.add_argument("--eval_eps", type=float, default=0.05,
               help="DQN/QR-DQN, evaluación estocástica: probabilidad de acción aleatoria (igual para ambos)")
p.add_argument("--threads", type=int, default=2)
p.add_argument("--out", default=None)
args = p.parse_args()

torch.set_num_threads(args.threads)
print(f"Entorno v{ENV_VERSION} | rescate de Baby Mario: {RESCUE_MODE} (debe coincidir con el del entrenamiento)")
if args.model is None:
    if args.steps is None:
        raise SystemExit("Indica --steps o --model")
    args.model = f"models/{args.algo}_{args.profile}_s{args.seed}_{args.steps}"
out = args.out or f"results/eval_{args.algo}_{args.profile}_s{args.seed}.csv"
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

venv = DummyVecEnv([lambda: make_env(args.profile, seed=args.eval_seed + args.seed,
                                     stall_steps=args.stall, max_steps=args.max_steps)])
venv = VecFrameStack(venv, 4)
agent = load_agent(args.algo, args.model, env=venv)
if not args.deterministic:
    # Sin esto, cada algoritmo usaría su epsilon final de entrenamiento (en SB3: DQN 0.05, QR-DQN 0.01).
    # PPO no tiene epsilon: set_eval_epsilon devuelve None y no hace nada.
    prev = agent.set_eval_epsilon(args.eval_eps)
    if prev is not None:
        print(f"epsilon de evaluación: {prev:.3f} (del entrenamiento) -> {args.eval_eps:.3f}")

rows, t0 = [], time.time()
obs = venv.reset()
while len(rows) < args.episodes:
    action = agent.act(obs, deterministic=args.deterministic)
    obs, _, done, infos = venv.step(action)
    if done[0]:
        info = infos[0]
        row = dict(
            algo=args.algo, profile=args.profile, train_seed=args.seed, episode=len(rows),
            steps=info["episode"]["l"], total_reward=round(info["episode"]["r"], 2),
            max_x=int(info["max_x"]), r_progress=round(info["ep_r_progress"], 2),
            r_items=round(info["ep_r_items"], 2), r_damage=round(info["ep_r_damage"], 2),
            hits=int(info["ep_hits"]), rescues=int(info["ep_rescues"]),
            lost_events=int(info["ep_lost_events"]), detector=info["baby_detector"], end_reason=info["end_reason"],
            level_clear=bool(info["level_clear"]))
        rows.append(row)
        print(f"ep {row['episode']:3d} | pasos={row['steps']:5d} | max_x={row['max_x']:5d} | "
              f"recompensa={row['total_reward']:8.2f} | golpes={row['hits']} | rescates={row['rescues']} | fin={row['end_reason']}")
venv.close()

with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    w.writerows(rows)
mx = [r["max_x"] for r in rows]
print(f"\n{args.algo}/{args.profile}/s{args.seed}: max_x medio={sum(mx)/len(mx):.1f} "
      f"({'determinista' if args.deterministic else 'estocástica'}, {time.time()-t0:.0f}s) -> {out}")
