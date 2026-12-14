"""Políticas con guion (sin aprendizaje) para ver si los "muros" del nivel se pasan manteniendo el salto.

Cada política repite un ciclo:  DERECHA+SALTO durante H pasos y luego solo DERECHA durante L pasos.
1 paso = 4 fotogramas, así que 15 pasos ≈ 1 segundo de juego. Los inicios aleatorios de make_env
(1 a 15 pasos sin acción) desfasan el ciclo entre episodios.

Casos especiales que se agregan solos:  H=0 (solo DERECHA)  y  L=0 (mantener DERECHA+SALTO siempre).

Uso:    python probe_hold.py                          # H x L por defecto, 10 episodios por celda
        python probe_hold.py --episodes 5 --holds 2 8 --gaps 6
Guarda: results/probe_hold.csv (un renglón por episodio) y muestra una tabla ordenada por progreso.

Cómo leerlo: si alguna combinación supera a las demás y cruza los muros (columnas >504, >665, >920),
el muro es de "salto sostenido" y el valor de H te dice cuántos pasos seguidos hay que mantener B.
Si ninguna cruza, el obstáculo necesita algo más (otra acción o una secuencia más fina).
"""
import argparse
import csv
import itertools
import os
import time

import pandas as pd

from make_env import make_env
from wrappers import ACTION_SET

RIGHT = ACTION_SET.index(["RIGHT"])
RIGHT_B = ACTION_SET.index(["RIGHT", "B"])
FIELDS = ["hold", "gap", "episode", "steps", "max_x", "hits", "end_reason"]


def run_episode(env, hold, gap):
    env.reset()
    t, done, info = 0, False, {}
    period = hold + gap
    while not done:
        action = RIGHT_B if (t % period) < hold else RIGHT
        _, _, term, trunc, info = env.step(action)
        done, t = term or trunc, t + 1
    return dict(steps=t, max_x=int(info["max_x"]), hits=int(info["ep_hits"]), end_reason=info["end_reason"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--holds", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16], help="H: pasos con DERECHA+SALTO")
    p.add_argument("--gaps", type=int, nargs="+", default=[2, 6, 12], help="L: pasos con solo DERECHA")
    p.add_argument("--episodes", type=int, default=10, help="episodios por combinación")
    p.add_argument("--walls", type=int, nargs="+", default=[504, 665, 920], help="posiciones de los muros (camera_x)")
    p.add_argument("--margin", type=int, default=15, help="píxeles por encima del muro para contarlo como cruzado")
    p.add_argument("--profile", default="balanced")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stall", type=int, default=400)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--out", default="results/probe_hold.csv")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    combos = [(0, 1)] + list(itertools.product(args.holds, args.gaps)) + [(1, 0)]
    env = make_env(args.profile, seed=args.seed, preprocess=False,
                   stall_steps=args.stall, max_steps=args.max_steps)
    rows, t0 = [], time.time()
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for k, (hold, gap) in enumerate(combos, 1):
            best = 0
            for ep in range(args.episodes):
                res = run_episode(env, hold, gap)
                row = dict(hold=hold, gap=gap, episode=ep, **res)
                rows.append(row)
                writer.writerow(row)
                best = max(best, res["max_x"])
            f.flush()                                   # si cortas con Ctrl+C no pierdes lo ya corrido
            print(f"[{k:2d}/{len(combos)}] H={hold:2d} L={gap:2d} | mejor max_x={best:5d} | {time.time() - t0:.0f}s")
    env.close()

    df = pd.DataFrame(rows)
    g = df.groupby(["hold", "gap"])
    table = g["max_x"].agg(media="mean", maximo="max").round(0).astype(int)
    for w in args.walls:
        table[f">{w}"] = (g["max_x"].apply(lambda s, w=w: 100 * (s >= w + args.margin).mean())).round(0).astype(int)
    table["muerte%"] = g["end_reason"].apply(lambda s: 100 * (s == "death").mean()).round(0).astype(int)
    table["golpes"] = g["hits"].mean().round(2)
    table = table.sort_values("media", ascending=False)
    pd.set_option("display.width", 160)
    print("\nColumnas >N: % de episodios que pasaron esa posición. H=0: solo DERECHA. L=0: DERECHA+SALTO siempre.")
    print(table.to_string())
    print(f"\nGuardado en {args.out}")


if __name__ == "__main__":
    main()
