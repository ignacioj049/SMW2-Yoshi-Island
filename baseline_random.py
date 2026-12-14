"""Baseline aleatorio: mismas acciones, mismas reglas y misma recompensa que los agentes."""
import argparse
import csv
import os
import time
from collections import Counter

import numpy as np

from make_env import make_env

FIELDS = ["episode", "steps", "total_reward", "max_x", "r_progress", "r_items",
          "r_damage", "hits", "rescues", "lost_events", "end_reason"]

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--profile", default="balanced")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--stall", type=int, default=400)
p.add_argument("--max_steps", type=int, default=2000)
p.add_argument("--out", default="results/baseline_random.csv")
args = p.parse_args()

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
env = make_env(profile=args.profile, seed=args.seed, preprocess=False,
               stall_steps=args.stall, max_steps=args.max_steps)
env.action_space.seed(args.seed)
print("Acciones:", env.action_space, "| Observación:", env.observation_space)

rows, t0 = [], time.time()
with open(args.out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()
    for ep in range(args.episodes):
        env.reset()
        done = False
        while not done:
            _, _, term, trunc, info = env.step(env.action_space.sample())
            done = term or trunc
        row = dict(
            episode=ep, steps=info["episode"]["l"], total_reward=round(info["episode"]["r"], 2),
            max_x=info["max_x"], r_progress=round(info["ep_r_progress"], 2),
            r_items=round(info["ep_r_items"], 2), r_damage=round(info["ep_r_damage"], 2),
            hits=info["ep_hits"], rescues=info["ep_rescues"], lost_events=info["ep_lost_events"],
            end_reason=info["end_reason"])
        rows.append(row)
        writer.writerow(row)
        f.flush()                      # si cortas con Ctrl+C no pierdes lo ya corrido
        print(f"ep {ep:3d} | pasos={row['steps']:5d} | max_x={row['max_x']:5d} | "
              f"recompensa={row['total_reward']:8.2f} | fin={row['end_reason']}")
env.close()


def ms(k):
    v = np.array([r[k] for r in rows], dtype=float)
    return f"{v.mean():.1f} ± {v.std():.1f}"


print(f"\n=== Baseline aleatorio ({len(rows)} episodios, perfil {args.profile}, {time.time()-t0:.0f}s) ===")
for k in ("max_x", "total_reward", "r_progress", "r_items", "r_damage", "hits", "rescues", "steps"):
    print(f"{k:13s}: {ms(k)}")
print("Causas de fin:", dict(Counter(r["end_reason"] for r in rows)))
print("Guardado en", args.out)
