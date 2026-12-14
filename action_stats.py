"""¿Qué acciones usa el agente y qué hace justo antes de morir? (p. ej. ¿usa la lengua Y cerca de las plantas?)

    python action_stats.py --algo dqn --model models/dqn_balanced_s0_50000 --episodes 20
    python action_stats.py --algo dqn --model models/ckpt/dqn_balanced_s0_12500_steps --episodes 20   # comparar checkpoints

Usa la misma política de evaluación que evaluate.py (estocástica; DQN/QR-DQN con epsilon 0.05).
Muestra:
  1. % de pasos por acción, en todo el episodio y en los últimos N pasos antes del final.
  2. Cuántos episodios usan la lengua (Y) en esos últimos N pasos.
  3. En qué zonas de camera_x (intervalos de 100 px) se usa la lengua.
Guarda results/action_stats_<modelo>.csv (un renglón por episodio).

Ojo: la lengua (Y) sirve para tragar enemigos y escupirlos; NO se puede usar contra las plantas piraña directamente.
Que use Y no prueba que "ataque": solo muestra si intenta algo con la lengua y dónde.
"""
import argparse
import os
from collections import Counter

import pandas as pd

from algos import ALGOS, load_agent
from wrappers import ACTION_NAMES


def name_of(a):
    return "+".join(ACTION_NAMES[a]) if a < len(ACTION_NAMES) and ACTION_NAMES[a] else "ninguna"


def uses_tongue(a):
    return a < len(ACTION_NAMES) and "Y" in ACTION_NAMES[a]


def summarize(episodes, last_n=30, bin_px=100):
    """episodes: lista de dict(actions=[...], xs=[...], end_reason, max_x, hits). Devuelve (tabla_acciones, por_episodio, por_zona)."""
    all_c, last_c = Counter(), Counter()
    rows, zone_steps, zone_y = [], Counter(), Counter()
    for k, ep in enumerate(episodes):
        acts, xs = ep["actions"], ep["xs"]
        tail = acts[-last_n:]
        all_c.update(acts)
        last_c.update(tail)
        for a, x in zip(acts, xs):
            zone_steps[x // bin_px] += 1
            zone_y[x // bin_px] += int(uses_tongue(a))
        rows.append(dict(episode=k, steps=len(acts), max_x=ep["max_x"], hits=ep["hits"], end_reason=ep["end_reason"],
                         tongue_steps=sum(uses_tongue(a) for a in acts),
                         tongue_steps_last=sum(uses_tongue(a) for a in tail)))
    n_all, n_last = sum(all_c.values()), sum(last_c.values())
    table = pd.DataFrame(
        [dict(accion=name_of(a), pct_todo=100 * all_c[a] / n_all, pct_ultimos=100 * last_c[a] / max(n_last, 1))
         for a in sorted(set(all_c) | set(last_c))]).sort_values("pct_todo", ascending=False).round(1)
    zones = pd.DataFrame([dict(camera_x=f"{b * bin_px}-{(b + 1) * bin_px - 1}", pasos=zone_steps[b],
                               pct_lengua=100 * zone_y[b] / zone_steps[b]) for b in sorted(zone_steps)]).round(1)
    return table, pd.DataFrame(rows), zones


def rollout(args):
    """Corre episodios con el modelo (misma configuración que evaluate.py) y guarda las acciones y camera_x de cada paso."""
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

    from make_env import make_env

    venv = VecFrameStack(DummyVecEnv([lambda: make_env(args.profile, seed=args.eval_seed + args.seed,
                                                       stall_steps=args.stall, max_steps=args.max_steps)]), 4)
    agent = load_agent(args.algo, args.model, env=venv)
    if not args.deterministic:
        agent.set_eval_epsilon(args.eval_eps)
    episodes, cur = [], dict(actions=[], xs=[])
    obs = venv.reset()
    while len(episodes) < args.episodes:
        action = agent.act(obs, deterministic=args.deterministic)
        obs, _, done, infos = venv.step(action)
        info = infos[0]
        cur["actions"].append(int(action[0]))
        cur["xs"].append(int(info.get("camera_x", 0)))
        if done[0]:
            episodes.append(dict(cur, end_reason=info["end_reason"], max_x=int(info["max_x"]), hits=int(info["ep_hits"])))
            cur = dict(actions=[], xs=[])
    venv.close()
    return episodes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=ALGOS, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--profile", default="balanced")
    p.add_argument("--seed", type=int, default=0, help="semilla del ENTRENAMIENTO")
    p.add_argument("--eval_seed", type=int, default=1000)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--last_n", type=int, default=30, help="cuántos pasos antes del final mirar")
    p.add_argument("--eval_eps", type=float, default=0.05)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--stall", type=int, default=400)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    episodes = rollout(args)
    table, per_ep, zones = summarize(episodes, last_n=args.last_n)
    pd.set_option("display.width", 160)
    print(f"\n== % de pasos por acción (todo el episodio vs. últimos {args.last_n} pasos) ==")
    print(table.to_string(index=False))
    n_tail = int((per_ep["tongue_steps_last"] > 0).sum())
    tongue_all = 100 * per_ep["tongue_steps"].sum() / per_ep["steps"].sum()
    print(f"\nEpisodios que usan la lengua (Y) en los últimos {args.last_n} pasos: {n_tail}/{len(per_ep)} "
          f"| % de pasos con Y en todo el episodio: {tongue_all:.1f}%")
    print("\n== Uso de la lengua por zona de camera_x ==")
    print(zones.to_string(index=False))
    out = args.out or f"results/action_stats_{os.path.basename(args.model)}.csv"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    per_ep.to_csv(out, index=False)
    print(f"\nGuardado en {out}")


if __name__ == "__main__":
    main()
