"""Curvas de aprendizaje de PPO / DQN / QR-DQN a partir de los logs de TensorBoard (carpeta runs/).

No necesita ROM ni emulador: solo lee lo que train.py ya guardó.

Ejemplo:  python plot_curves.py
          python plot_curves.py --algos ppo ppo-own          # librería vs. propio
          python plot_curves.py --seeds 0 1 2 --bin 5000 --out results/curves

Para cada algoritmo promedia las semillas (línea) y muestra ±1 desviación estándar (banda).
Guarda results/curves.png y results/curves.csv.
"""
import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402

# (etiqueta de TensorBoard, título del gráfico)
TAGS = [
    ("episode/max_x", "max_x (progreso máximo, píxeles de cámara)"),
    ("rollout/ep_rew_mean", "recompensa total por episodio (SB3)"),
    ("episode/ep_r_progress", "recompensa de progreso"),
    ("episode/ep_r_items", "recompensa de ítems"),
    ("episode/ep_hits", "golpes por episodio"),
    ("episode/death", "fracción de episodios que terminan en muerte"),
    ("episode/ep_rescues", "rescates de Baby Mario por episodio"),
    ("episode/ep_lost_events", "veces que pierde a Baby Mario por episodio"),
]
COLORS = {"ppo": "tab:blue", "dqn": "tab:orange", "qrdqn": "tab:green",
          "ppo-own": "tab:purple", "dqn-own": "tab:red", "qrdqn-own": "tab:brown"}


def latest_run_dir(runs, algo, profile, seed):
    """SB3 crea runs/{nombre}_1, _2, ... si repites el entrenamiento: toma el último."""
    pat = re.compile(rf"^{re.escape(algo)}_{re.escape(profile)}_s{seed}_(\d+)$")
    found = [(int(m.group(1)), d) for d in os.listdir(runs) if (m := pat.match(d))]
    return os.path.join(runs, max(found)[1]) if found else None


def load_scalar(run_dir, tag):
    ea = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return None
    ev = ea.Scalars(tag)
    return np.array([e.step for e in ev], dtype=float), np.array([e.value for e in ev], dtype=float)


def binned(steps, values, edges):
    """Promedia los valores dentro de cada intervalo de pasos (NaN si el intervalo no tiene datos)."""
    idx = np.digitize(steps, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for b in range(len(edges) - 1):
        sel = values[idx == b]
        if sel.size:
            out[b] = sel.mean()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--profile", default="balanced")
    ap.add_argument("--algos", nargs="+", default=["ppo", "dqn", "qrdqn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--bin", type=int, default=5000, help="ancho (en pasos) de cada punto de la curva")
    ap.add_argument("--out", default="results/curves", help="prefijo de salida (.png y .csv)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    dirs = {(a, s): latest_run_dir(args.runs, a, args.profile, s) for a in args.algos for s in args.seeds}
    for (a, s), d in dirs.items():
        print(f"{a} s{s}: {d or 'NO ENCONTRADO en ' + args.runs}")

    max_step = 0
    for d in filter(None, dirs.values()):
        for tag, _ in TAGS:
            r = load_scalar(d, tag)
            if r is not None and r[0].size:
                max_step = max(max_step, r[0].max())
    if max_step == 0:
        raise SystemExit("No encontré ninguna curva. ¿Existe la carpeta runs/ con los entrenamientos?")
    edges = np.arange(0, max_step + args.bin, args.bin, dtype=float)
    centers = (edges[:-1] + edges[1:]) / 2

    rows = []
    ncols = 2
    nrows = int(np.ceil(len(TAGS) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.3 * nrows), squeeze=False)
    for ax, (tag, title) in zip(axes.flat, TAGS):
        for algo in args.algos:
            per_seed = []
            for s in args.seeds:
                d = dirs[(algo, s)]
                r = load_scalar(d, tag) if d else None
                if r is not None and r[0].size:
                    per_seed.append(binned(r[0], r[1], edges))
            if not per_seed:
                continue
            arr = np.vstack(per_seed)
            with np.errstate(all="ignore"):
                mean, std = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
            n = np.sum(~np.isnan(arr), axis=0)
            ok = ~np.isnan(mean)
            ax.plot(centers[ok], mean[ok], label=f"{algo} (n={len(per_seed)})", color=COLORS.get(algo))
            ax.fill_between(centers[ok], (mean - std)[ok], (mean + std)[ok], alpha=0.2, color=COLORS.get(algo))
            for c, m, sd, k in zip(centers[ok], mean[ok], std[ok], n[ok]):
                rows.append(dict(tag=tag, algo=algo, step=int(c), mean=m, std=sd, n_seeds=int(k)))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("pasos de entrenamiento")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "sin datos en TensorBoard", ha="center", va="center", transform=ax.transAxes, color="gray")
    for ax in list(axes.flat)[len(TAGS):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=130)
    pd.DataFrame(rows).to_csv(args.out + ".csv", index=False)
    print(f"Guardado: {args.out}.png y {args.out}.csv")


if __name__ == "__main__":
    main()
