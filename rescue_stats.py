"""¿Qué hace el agente cuando pierde a Baby Mario? ¿Vuelve por él?

    python rescue_stats.py --algo ppo --model models/ppo_balanced_s0_50000 --episodes 20
    python rescue_stats.py --algo dqn --model models/ckpt/dqn_balanced_s0_25000_steps --episodes 20

Usa la misma política que evaluate.py (estocástica; DQN/QR-DQN con epsilon 0.05). Para cada pérdida de Baby Mario
(baby_lost_event) sigue lo que pasa hasta que se rescata, se acaba la cuenta regresiva (muerte) o el seguro anti-fallo
libera el estado. Muestra:
  1. Cuántas pérdidas terminan en rescate, en muerte o liberadas por tiempo.
  2. Cuántos pasos tarda (hasta el rescate o hasta la muerte).
  3. % de pasos con IZQUIERDA y con DERECHA durante la pérdida frente al resto del tiempo, y cuánto cambia camera_x.
Si durante la pérdida no usa más IZQUIERDA que normalmente, el agente no está volviendo a propósito por Baby Mario.
Guarda results/rescue_stats_<modelo>.csv (un renglón por pérdida).
"""
import argparse
import os

import numpy as np
import pandas as pd

from algos import ALGOS, load_agent
from wrappers import ACTION_NAMES


def has(a, word):
    return a < len(ACTION_NAMES) and word in ACTION_NAMES[a]


def summarize(events, normal_steps, normal_left, normal_right):
    """events: lista de dict(outcome, steps, left, right, dx). Devuelve (resumen, por_resultado) como DataFrames."""
    df = pd.DataFrame(events)
    rows = []
    for outcome, g in df.groupby("outcome"):
        rows.append(dict(resultado=outcome, pérdidas=len(g), pasos_mediana=float(np.median(g["steps"])),
                         pct_izquierda=100 * g["left"].sum() / max(g["steps"].sum(), 1),
                         pct_derecha=100 * g["right"].sum() / max(g["steps"].sum(), 1), dx_medio=g["dx"].mean()))
    total = dict(resultado="TODAS (durante la pérdida)", pérdidas=len(df), pasos_mediana=float(np.median(df["steps"])),
                 pct_izquierda=100 * df["left"].sum() / max(df["steps"].sum(), 1),
                 pct_derecha=100 * df["right"].sum() / max(df["steps"].sum(), 1), dx_medio=df["dx"].mean())
    rest = dict(resultado="resto del tiempo (Baby Mario con Yoshi)", pérdidas=0, pasos_mediana=float("nan"),
                pct_izquierda=100 * normal_left / max(normal_steps, 1), pct_derecha=100 * normal_right / max(normal_steps, 1),
                dx_medio=float("nan"))
    return pd.DataFrame(rows + [total, rest]).round(1), df


def rollout(args):
    """Corre episodios y devuelve (eventos de pérdida, pasos normales, pasos normales con IZQUIERDA / DERECHA)."""
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

    from make_env import make_env

    venv = VecFrameStack(DummyVecEnv([lambda: make_env(args.profile, seed=args.eval_seed + args.seed,
                                                       stall_steps=args.stall, max_steps=args.max_steps)]), 4)
    agent = load_agent(args.algo, args.model, env=venv)
    if not args.deterministic:
        agent.set_eval_epsilon(args.eval_eps)

    events, cur, episodes = [], None, 0
    n_steps = n_left = n_right = 0
    obs = venv.reset()
    while episodes < args.episodes:
        action = agent.act(obs, deterministic=args.deterministic)
        obs, _, dones, infos = venv.step(action)
        info, a, done = infos[0], int(action[0]), bool(dones[0])
        if cur is not None:                              # la acción se eligió con Baby Mario perdido
            cur["steps"] += 1
            cur["left"] += has(a, "LEFT")
            cur["right"] += has(a, "RIGHT")
        else:
            n_steps += 1
            n_left += has(a, "LEFT")
            n_right += has(a, "RIGHT")
        if info.get("baby_lost_event") and cur is None:
            cur = dict(steps=0, left=0, right=0, x0=int(info["camera_x"]))
        elif cur is not None and info.get("rescued"):
            events.append(dict(cur, outcome="rescatado", dx=int(info["camera_x"]) - cur["x0"]))
            cur = None
        elif cur is not None and not info.get("baby_lost") and not done:
            events.append(dict(cur, outcome="liberado por tiempo", dx=int(info["camera_x"]) - cur["x0"]))
            cur = None
        if done:
            if cur is not None:
                events.append(dict(cur, outcome="murió o terminó", dx=int(info["camera_x"]) - cur["x0"]))
                cur = None
            episodes += 1
    venv.close()
    return events, n_steps, n_left, n_right


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=ALGOS, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--profile", default="balanced")
    p.add_argument("--seed", type=int, default=0, help="semilla del ENTRENAMIENTO")
    p.add_argument("--eval_seed", type=int, default=1000)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--eval_eps", type=float, default=0.05)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--stall", type=int, default=400)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    events, n_steps, n_left, n_right = rollout(args)
    if not events:
        raise SystemExit("No hubo ninguna pérdida de Baby Mario en estos episodios.")
    table, df = summarize(events, n_steps, n_left, n_right)
    pd.set_option("display.width", 170)
    resc = int((df["outcome"] == "rescatado").sum())
    print(f"\nPérdidas de Baby Mario: {len(df)} en {args.episodes} episodios | rescatadas: {resc} ({100 * resc / len(df):.0f}%)")
    print("\n(pct_izquierda / pct_derecha = % de pasos con esa dirección; dx_medio = cambio de camera_x desde la pérdida)")
    print(table.to_string(index=False))
    out = args.out or f"results/rescue_stats_{os.path.basename(args.model)}.csv"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nGuardado en {out}")


if __name__ == "__main__":
    main()
