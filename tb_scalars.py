"""Imprime cómo evolucionaron métricas de TensorBoard en una corrida (sin abrir el navegador).

    python tb_scalars.py ppo_balanced_s0            # la última corrida con ese nombre en runs/
    python tb_scalars.py dqn_balanced_s0 --tags episode/max_x rollout/exploration_rate --points 10

Valores de referencia para PPO con 9 acciones: train/entropy_loss = -entropía. Política uniforme = -ln(9) = -2.20;
cerca de 0 = la política se volvió casi determinista (colapso de entropía).
"""
import argparse
import glob
import os
import re

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DEFAULT_TAGS = ["train/entropy_loss", "episode/max_x", "rollout/ep_rew_mean", "rollout/exploration_rate",
                "episode/ep_hits", "episode/death", "episode/ep_rescues", "episode/ep_warps"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("name", help="nombre de la corrida, p. ej. ppo_balanced_s0 (busca runs/<name>_<n> y toma la última)")
ap.add_argument("--runs", default="runs")
ap.add_argument("--tags", nargs="+", default=DEFAULT_TAGS)
ap.add_argument("--points", type=int, default=8, help="cuántos puntos repartidos a lo largo del entrenamiento")
args = ap.parse_args()

pat = re.compile(rf"^{re.escape(args.name)}_(\d+)$")
found = sorted((int(m.group(1)), d) for d in os.listdir(args.runs) if (m := pat.match(d)))
if not found:
    raise SystemExit(f"No hay runs/{args.name}_<n>. Disponibles: {sorted(os.listdir(args.runs))}")
path = os.path.join(args.runs, found[-1][1])
ea = EventAccumulator(path, size_guidance={"scalars": 0})
ea.Reload()
have = set(ea.Tags().get("scalars", []))
print(f"Corrida: {path}")
for tag in args.tags:
    if tag not in have:
        print(f"  {tag}: (sin datos)")
        continue
    ev = ea.Scalars(tag)
    idx = sorted({round(i * (len(ev) - 1) / max(args.points - 1, 1)) for i in range(args.points)})
    series = " ".join(f"{ev[i].step // 1000}k:{ev[i].value:.2f}" for i in idx)
    print(f"  {tag}: {series}")
