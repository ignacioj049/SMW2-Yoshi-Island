"""Entrena un algoritmo PROPIO (algos/*_own.py) con las mismas reglas de entorno que train_v2.py.

Ejemplos:  python train_own.py --algo ppo-own --steps 300000 --seed 0 --n_envs 8
           python train_own.py --algo dqn-own --steps 300000 --seed 0
           python train_own.py --algo dqn-own --env CartPole-v1 --steps 50000     # validar el algoritmo antes de Mario
Guarda:    models/{algo}_{perfil}_s{seed}_{steps}.pt, checkpoints en models/ckpt/{...}_{n}_steps.pt y logs en runs/
           (con MARIO_MACROS=1 el nombre lleva -macro). Con --env el "perfil" del nombre es el id del entorno (cartpole).
Las etiquetas de TensorBoard son las de train_v2.py, así que plot_curves.py los grafica igual (--algos ppo ppo-own).
"""
import argparse
import os

from algos import build_agent, own_algos
from algos.common import TBLogger, make_vec_env, next_run_dir, set_seeds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=own_algos(), required=True)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--profile", default="balanced")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stall", type=int, default=400)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--n_envs", type=int, default=8, help="solo PPO: emuladores en paralelo (los demás siempre 1)")
    p.add_argument("--env", default=None, help="id de gymnasium (p. ej. CartPole-v1) en lugar de Mario, para validar")
    p.add_argument("--buffer", type=int, default=None, help="replay (DQN/QR-DQN); por defecto el de HYPERPARAMS")
    p.add_argument("--eps_final", type=float, default=None, help="DQN/QR-DQN: epsilon final; por defecto el de HYPERPARAMS")
    p.add_argument("--lr", type=float, default=None, help="tasa de aprendizaje fija (por defecto la de HYPERPARAMS)")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--runs", default="runs")
    p.add_argument("--models", default="models")
    args = p.parse_args(argv)

    import torch
    torch.set_num_threads(args.threads)
    algo_base = args.algo.replace("-own", "")
    n_envs = args.n_envs if algo_base == "ppo" else 1
    hp = {}
    if args.lr is not None:
        hp["lr"] = args.lr
    if algo_base in ("dqn", "qrdqn"):
        if args.buffer is not None:
            hp["buffer_size"] = args.buffer
        if args.eps_final is not None:
            hp["eps_final"] = args.eps_final
    if algo_base == "ppo":
        hp["n_envs"] = n_envs

    if args.env:
        label = args.env.split("-")[0].lower()
        print(f"Entorno: {args.env} (validación, no es Mario) | algoritmo: {args.algo} | semilla: {args.seed} | entornos: {n_envs}")
    else:
        from make_env import ENV_VERSION, RESCUE_MODE, USE_MACROS, baby_detector_in_use, start_state_in_use
        label = args.profile + ("-macro" if USE_MACROS else "")
        print(f"Entorno v{ENV_VERSION} | rescate de Baby Mario: {RESCUE_MODE} | detector: {baby_detector_in_use()} | "
              f"perfil: {args.profile} | semilla: {args.seed} | algoritmo: {args.algo} | entornos: {n_envs}")
        print(f"Inicio de cada episodio: {start_state_in_use()}")

    set_seeds(args.seed)
    venv = make_vec_env(args.profile, args.seed, n_envs, args.stall, args.max_steps, env_id=args.env)
    agent = build_agent(args.algo, venv, seed=args.seed, device=args.device, **hp)
    print("Hiperparámetros:", agent.hp)

    name = f"{args.algo}_{label}_s{args.seed}"
    logger = TBLogger(next_run_dir(args.runs, name))
    every = max(args.steps // 4, 1)                    # igual que train_v2.py: 4 checkpoints
    state = {"next": every}

    def checkpoint(steps):
        while state["next"] <= steps and state["next"] < args.steps:
            agent.save(os.path.join(args.models, "ckpt", f"{name}_{state['next']}_steps.pt"))
            state["next"] += every

    agent.learn(venv, args.steps, logger=logger, callback=checkpoint)
    out = os.path.join(args.models, f"{name}_{args.steps}.pt")
    agent.save(out)
    logger.close()
    venv.close()
    print("Listo.", out)


if __name__ == "__main__":
    main()
