"""Resume los CSV que genera evaluate.py: una fila por algoritmo y checkpoint, comparada con el azar.

Espera archivos  results/eval_{algo}_{perfil}_s{semilla}_{pasos}.csv  (los crea eval_all.sh).
El algoritmo puede ser de librería (ppo) o propio (ppo-own), y el perfil puede llevar sufijo (balanced-macro):
cada variante sale en su propia fila.
Ejemplo:  python summarize_eval.py
          python summarize_eval.py --baseline results/baseline_random.csv

La unidad estadística es la SEMILLA DE ENTRENAMIENTO (no el episodio): primero se promedian los
episodios de cada semilla y luego se promedian las semillas (media, desviación, mínimo y máximo entre
semillas). Con 3 semillas no hay intervalos de confianza serios: mira el rango min-max.

Columnas clave:
  max_x        progreso medio (más alto = avanza más en el nivel)
  death/stall/timeout/clear   % de episodios que terminan así (stall = se quedó sin avanzar,
               timeout = sobrevivió hasta el tope de pasos, clear = pasó el nivel)
  hits         golpes por episodio
  rescue_rate  rescates / pérdidas de Baby Mario (suma sobre todos los episodios)
"""
import argparse
import glob
import os
import re

import pandas as pd

PAT = re.compile(r"eval_(?P<algo>(?:ppo|dqn|qrdqn)(?:-own)?)_(?P<profile>.+)_s(?P<seed>\d+)_(?P<steps>\d+)\.csv$")


def per_run_stats(df):
    n = len(df)
    ends = df["end_reason"].value_counts()
    lost = df["lost_events"].sum()
    return pd.Series(dict(
        max_x=df["max_x"].mean(),
        reward=df["total_reward"].mean(),
        hits=df["hits"].mean(),
        items=df["r_items"].mean(),
        rescue_rate=(df["rescues"].sum() / lost) if lost > 0 else float("nan"),
        death=100 * ends.get("death", 0) / n,
        stall=100 * ends.get("stall", 0) / n,
        timeout=100 * ends.get("timeout", 0) / n,
        clear=100 * ends.get("clear", 0) / n,
        episodes=n,
    ))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results")
    ap.add_argument("--baseline", default="results/baseline_random.csv")
    ap.add_argument("--out", default="results/summary.csv")
    args = ap.parse_args()

    runs = []
    for path in sorted(glob.glob(os.path.join(args.dir, "eval_*.csv"))):
        m = PAT.search(os.path.basename(path))
        if not m:
            continue
        stats = per_run_stats(pd.read_csv(path)).to_dict()
        stats.update(algo=m["algo"], profile=m["profile"], steps=int(m["steps"]), seed=int(m["seed"]))
        runs.append(stats)
    if not runs:
        raise SystemExit(f"No encontré results/eval_<algo>_<perfil>_s<semilla>_<pasos>.csv. Corre antes: bash eval_all.sh")
    runs = pd.DataFrame(runs)
    runs.to_csv(args.out.replace(".csv", "_por_semilla.csv"), index=False)

    cols = ["max_x", "reward", "hits", "items", "rescue_rate", "death", "stall", "timeout", "clear"]
    g = runs.groupby(["profile", "steps", "algo"])
    table = g[cols].mean().round(2)
    table["max_x_std"] = g["max_x"].std().round(1)
    table["max_x_min"] = g["max_x"].min().round(1)
    table["max_x_max"] = g["max_x"].max().round(1)
    table["semillas"] = g["seed"].nunique()
    table = table.reset_index()

    if os.path.exists(args.baseline):
        bdf = pd.read_csv(args.baseline)
        b = per_run_stats(bdf)
        row = {c: round(b[c], 2) for c in cols}
        row.update(profile="-", steps=0, algo="azar", max_x_std=round(bdf["max_x"].std(), 1),
                   max_x_min=round(bdf["max_x"].min(), 1), max_x_max=round(bdf["max_x"].max(), 1), semillas=1)
        table = pd.concat([pd.DataFrame([row]), table], ignore_index=True)
    else:
        print(f"(sin baseline aleatorio en {args.baseline}: corre  python baseline_random.py  para tener la referencia)")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(table.to_string(index=False))
    table.to_csv(args.out, index=False)
    print(f"\nGuardado: {args.out} (resumen) y {args.out.replace('.csv', '_por_semilla.csv')} (detalle)")


if __name__ == "__main__":
    main()
