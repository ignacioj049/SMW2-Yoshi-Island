"""Gráficas y tabla comparativa.

Lee:  runs/ (logs de TensorBoard de train.py), results/eval_*.csv (evaluate.py)
      y results/baseline_random.csv (baseline_random.py).
Crea: figures/*.png y results/summary.csv
Requiere: pip install matplotlib pandas
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

p = argparse.ArgumentParser()
p.add_argument("--runs", default="runs")
p.add_argument("--results", default="results")
p.add_argument("--out", default="figures")
p.add_argument("--profile", default="balanced", help="perfil usado en la comparación entre algoritmos")
p.add_argument("--smooth", type=int, default=5, help="ventana de suavizado (en puntos de log)")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

RUN_RE = re.compile(r"^(ppo|dqn|qrdqn)_([a-z]+)_s(\d+)_\d+$")
COLORS = {"ppo": "tab:blue", "dqn": "tab:orange", "qrdqn": "tab:green", "random": "tab:gray"}


def smooth(y, w):
    if w <= 1 or len(y) < w:
        return np.asarray(y, dtype=float)
    k = np.ones(w) / w
    pad = np.pad(y, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def load_curves(tag):
    """-> {(algo, profile): {seed: (steps, values)}}"""
    out = {}
    for d in sorted(glob.glob(os.path.join(args.runs, "*"))):
        m = RUN_RE.match(os.path.basename(d))
        if not m:
            continue
        algo, prof, seed = m.group(1), m.group(2), int(m.group(3))
        ea = EventAccumulator(d, size_guidance={"scalars": 0})
        ea.Reload()
        if tag not in ea.Tags().get("scalars", []):
            continue
        ev = ea.Scalars(tag)
        out.setdefault((algo, prof), {})[seed] = (np.array([e.step for e in ev]),
                                                  np.array([e.value for e in ev]))
    return out


def plot_curves(tag, ylabel, fname):
    curves = load_curves(tag)
    keys = [k for k in curves if k[1] == args.profile]
    if not keys:
        print(f"[curvas] sin datos para {tag} con perfil {args.profile}")
        return
    plt.figure(figsize=(7, 4.5))
    for algo, prof in sorted(keys):
        seeds = curves[(algo, prof)]
        top = min(s[0][-1] for s in seeds.values())
        grid = np.linspace(0, top, 200)
        ys = [np.interp(grid, s, smooth(v, args.smooth)) for s, v in seeds.values()]
        mean, std = np.mean(ys, axis=0), np.std(ys, axis=0)
        plt.plot(grid, mean, color=COLORS[algo], label=f"{algo.upper()} (n={len(ys)} semillas)")
        plt.fill_between(grid, mean - std, mean + std, color=COLORS[algo], alpha=0.2)
    plt.xlabel("pasos de entrenamiento")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} (perfil {args.profile})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, fname), dpi=150)
    plt.close()
    print("Guardada", os.path.join(args.out, fname))


plot_curves("episode/max_x", "posición máxima (max_x)", "curva_max_x.png")
plot_curves("rollout/ep_rew_mean", "recompensa media por episodio", "curva_recompensa.png")

# --- Evaluación final ---
frames = [pd.read_csv(f) for f in glob.glob(os.path.join(args.results, "eval_*.csv"))]
base_csv = os.path.join(args.results, "baseline_random.csv")
if os.path.exists(base_csv):
    b = pd.read_csv(base_csv)
    b["algo"], b["profile"], b["train_seed"] = "random", args.profile, 0
    b["level_clear"] = b["end_reason"] == "clear"
    frames.append(b)
if not frames:
    raise SystemExit("No hay CSV de evaluación todavía.")
df = pd.concat(frames, ignore_index=True)
df["death"] = df["end_reason"] == "death"
df["cleared"] = (df["end_reason"] == "clear") | df["level_clear"].astype(bool)

aggs = dict(n_ep=("episode", "count"), n_seeds=("train_seed", "nunique"),
            max_x_mean=("max_x", "mean"), max_x_std=("max_x", "std"),
            reward_mean=("total_reward", "mean"), reward_std=("total_reward", "std"),
            hits_mean=("hits", "mean"), items_mean=("r_items", "mean"),
            death_rate=("death", "mean"), clear_rate=("cleared", "mean"))
if "rescues" in df.columns:                       # CSV nuevos (entorno v1.1 en adelante)
    aggs.update(rescues_mean=("rescues", "mean"), lost_mean=("lost_events", "mean"))
summary = df.groupby(["algo", "profile"]).agg(**aggs).round(2).reset_index()
summary.to_csv(os.path.join(args.results, "summary.csv"), index=False)
print("\n", summary.to_string(index=False), "\n")

# Caja de max_x por algoritmo (perfil elegido), con las semillas como puntos
sub = df[df["profile"] == args.profile]
algos = [a for a in ["random", "ppo", "dqn", "qrdqn"] if a in set(sub["algo"])]
if algos:
    plt.figure(figsize=(7, 4.5))
    plt.boxplot([sub[sub["algo"] == a]["max_x"] for a in algos], showfliers=False)
    plt.xticks(range(1, len(algos) + 1), [a.upper() for a in algos])
    for i, a in enumerate(algos, start=1):
        for seed, g in sub[sub["algo"] == a].groupby("train_seed"):
            plt.scatter([i], [g["max_x"].mean()], color=COLORS[a], zorder=3, s=30)
    plt.ylabel("max_x en evaluación (puntos = media por semilla)")
    plt.title(f"Desempeño final (perfil {args.profile})")
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "caja_max_x.png"), dpi=150)
    plt.close()
    print("Guardada", os.path.join(args.out, "caja_max_x.png"))

# Estrategia: golpes e ítems por perfil (solo si hay más de un perfil)
agentes = df[df["algo"] != "random"]
if agentes["profile"].nunique() > 1:
    g = agentes.groupby(["profile"]).agg(hits=("hits", "mean"), items=("r_items", "mean"),
                                         max_x=("max_x", "mean")).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, col, title in zip(axes, ["hits", "items", "max_x"],
                              ["golpes por episodio", "recompensa de ítems", "max_x"]):
        ax.bar(g["profile"], g[col])
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "estrategia_perfiles.png"), dpi=150)
    plt.close()
    print("Guardada", os.path.join(args.out, "estrategia_perfiles.png"))
