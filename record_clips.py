"""Graba clips de un agente entrenado y se queda SOLO con los episodios que cumplen una condición.

Cada episodio se guarda como un video aparte, con el resultado en el nombre del archivo. Sirve para conseguir
justo lo que quieres mostrar (p. ej. "Yoshi vuelve por Baby Mario") sin grabar muchos episodios y cortar a mano.

Ejemplos (se detiene al conseguir --want clips o al llegar a --max_episodes):
    # Yoshi pierde a Baby Mario y lo recupera (al menos 1 rescate)
    python record_clips.py --algo ppo --model models/ppo_balanced_s0_50000 --prefix ppo_rescate --min_rescues 1 --want 2
    # DQN quedándose quieto (stall)
    python record_clips.py --algo dqn --model models/dqn_balanced_s0_50000 --prefix dqn_quieto --end_reason stall --want 1
    # episodios que llegan lejos (pasan la zona de las plantas)
    python record_clips.py --algo ppo --model models/ppo_balanced_s0_50000 --prefix ppo_lejos --min_max_x 1200 --want 2

Salida: videos/<prefix>_ep<N>_x<max_x>_g<golpes>_r<rescates>_<fin>.mp4
En el video se ve la acción, camera_x, health, golpes, rescates y un aviso cuando Baby Mario está perdido.
Usa la misma política que evaluate.py (estocástica; DQN/QR-DQN con epsilon 0.05). Para PowerPoint, convierte con:
    ffmpeg -i clip.mp4 -c:v libx264 -pix_fmt yuv420p clip_h264.mp4
"""
import argparse
import os

import cv2

from algos import ALGOS, load_agent
from wrappers import ACTION_NAMES


def keep_episode(res, args):
    """res: dict(max_x, hits, rescues, end_reason). Devuelve True si el episodio cumple todas las condiciones pedidas."""
    if res["rescues"] < args.min_rescues or res["hits"] < args.min_hits or res["max_x"] < args.min_max_x:
        return False
    if args.end_reason != "any" and res["end_reason"] != args.end_reason:
        return False
    return True


def clip_name(prefix, ep, res):
    return f"{prefix}_ep{ep:02d}_x{res['max_x']}_g{res['hits']}_r{res['rescues']}_{res['end_reason']}.mp4"


def draw(frame, lines, baby_lost, scale):
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for k, text in enumerate(lines):
        y = 22 + 22 * k
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if baby_lost:
        text = "BABY MARIO PERDIDO: hay que recuperarlo"
        y = img.shape[0] - 14
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 60, 255), 2, cv2.LINE_AA)
    return img


def record(args):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

    from make_env import make_env

    base = DummyVecEnv([lambda: make_env(args.profile, seed=args.eval_seed + args.seed,
                                         stall_steps=args.stall, max_steps=args.max_steps)])
    venv = VecFrameStack(base, 4)
    agent = load_agent(args.algo, args.model, env=venv)
    if not args.deterministic:
        agent.set_eval_epsilon(args.eval_eps)
    raw = base.envs[0].unwrapped                      # emulador original: pantalla a color
    os.makedirs(args.out_dir, exist_ok=True)

    kept, obs = [], venv.reset()
    for ep in range(args.max_episodes):
        tmp = os.path.join(args.out_dir, f"_tmp_{args.prefix}.mp4")
        writer, t, info, done = None, 0, {}, False
        while not done:
            action = agent.act(obs, deterministic=args.deterministic)
            obs, _, dones, infos = venv.step(action)
            done, info, t = bool(dones[0]), infos[0], t + 1
            if done:
                break                                   # tras el final el entorno ya se reinició: no grabar ese cuadro
            a = int(action[0])
            name = "+".join(ACTION_NAMES[a]) if a < len(ACTION_NAMES) else str(a)
            img = draw(raw.get_screen(),
                       [f"ep {ep}  paso {t}", f"accion: {name or 'ninguna'}",
                        f"camera_x: {info['camera_x']}  health: {info['health']}",
                        f"golpes: {info['ep_hits']}  rescates: {info['ep_rescues']}"],
                       bool(info.get("baby_lost")), args.scale)
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
            writer.write(img)
        if writer is not None:
            writer.release()
        res = dict(max_x=int(info["max_x"]), hits=int(info["ep_hits"]), rescues=int(info["ep_rescues"]),
                   end_reason=info["end_reason"])
        ok = keep_episode(res, args)
        print(f"ep {ep:2d} | max_x={res['max_x']:5d} | golpes={res['hits']} | rescates={res['rescues']} "
              f"| fin={res['end_reason']:7s} | {'GUARDADO' if ok else 'descartado'}")
        if ok and writer is not None:
            final = os.path.join(args.out_dir, clip_name(args.prefix, ep, res))
            os.replace(tmp, final)
            kept.append(final)
            if len(kept) >= args.want:
                break
        elif os.path.exists(tmp):
            os.remove(tmp)
    venv.close()
    return kept


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", choices=ALGOS, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--prefix", default="clip", help="comienzo del nombre de los archivos")
    p.add_argument("--out_dir", default="videos")
    p.add_argument("--want", type=int, default=1, help="cuántos clips guardar")
    p.add_argument("--max_episodes", type=int, default=40, help="tope de episodios a probar")
    p.add_argument("--min_rescues", type=int, default=0, help="rescates de Baby Mario mínimos")
    p.add_argument("--min_hits", type=int, default=0, help="golpes (pérdidas de Baby Mario) mínimos")
    p.add_argument("--min_max_x", type=int, default=0, help="progreso mínimo (camera_x)")
    p.add_argument("--end_reason", choices=["any", "death", "stall", "timeout"], default="any")
    p.add_argument("--profile", default="balanced")
    p.add_argument("--seed", type=int, default=0, help="semilla del ENTRENAMIENTO")
    p.add_argument("--eval_seed", type=int, default=1000)
    p.add_argument("--eval_eps", type=float, default=0.05)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--stall", type=int, default=400)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--scale", type=int, default=3)
    p.add_argument("--fps", type=int, default=15)
    args = p.parse_args()

    kept = record(args)
    if kept:
        print("\nClips guardados:", *kept, sep="\n  ")
    else:
        print("\nNingún episodio cumplió la condición. Sube --max_episodes o relaja las condiciones.")


if __name__ == "__main__":
    main()
