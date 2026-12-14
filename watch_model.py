"""Ver (ventana) o grabar (video) a un agente entrenado.

  python watch_model.py --algo ppo --model models/ppo_balanced_s0_100000
  python watch_model.py --algo ppo --model models/... --video videos/ppo.mp4
Por defecto usa la política ESTOCÁSTICA, igual que evaluate.py (así ves lo que se evaluó). --deterministic
usa la acción más probable: en un emulador determinista repite siempre el mismo episodio y puede
comportarse muy distinto (p. ej. no rescatar a Baby Mario).
No lo corras mientras haya un entrenamiento activo en la misma terminal/proceso.
"""
import argparse
import os

import cv2
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from algos import ALGOS, load_agent
from make_env import make_env
from wrappers import ACTION_NAMES

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--algo", choices=ALGOS, required=True)
p.add_argument("--profile", default="balanced")
p.add_argument("--episodes", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--stall", type=int, default=400)
p.add_argument("--max_steps", type=int, default=2000)
p.add_argument("--scale", type=int, default=3)
p.add_argument("--fps", type=int, default=15)
p.add_argument("--deterministic", action="store_true", help="acción más probable (por defecto: estocástica)")
p.add_argument("--stochastic", action="store_true", help=argparse.SUPPRESS)   # compatibilidad: ya es el valor por defecto
p.add_argument("--video", default=None, help="si se indica, graba en vez de abrir ventana")
args = p.parse_args()

base = DummyVecEnv([lambda: make_env(args.profile, seed=args.seed,
                                     stall_steps=args.stall, max_steps=args.max_steps)])
venv = VecFrameStack(base, 4)
agent = load_agent(args.algo, args.model, env=venv)
raw = base.envs[0].unwrapped          # emulador original, para ver la pantalla a color

delay = max(1, int(1000 / args.fps))
writer = None


def draw(frame, lines):
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_NEAREST)
    for k, text in enumerate(lines):
        y = 22 + 22 * k
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


obs = venv.reset()
ep, t, quit_now = 0, 0, False
while ep < args.episodes and not quit_now:
    action = agent.act(obs, deterministic=args.deterministic)
    obs, reward, done, infos = venv.step(action)
    info, t = infos[0], t + 1
    a = int(action[0])
    img = draw(raw.get_screen(), [
        f"ep {ep}  paso {t}",
        f"accion: {'+'.join(ACTION_NAMES[a]) or 'ninguna'}",
        f"camera_x: {info['camera_x']}  health: {info['health']}",
        f"golpes: {info['ep_hits']}",
    ])
    if args.video:
        if writer is None:
            os.makedirs(os.path.dirname(args.video) or ".", exist_ok=True)
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(args.video, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
        writer.write(img)
    else:
        cv2.imshow("Agente (q para salir)", img)
        if cv2.waitKey(delay) & 0xFF == ord("q"):
            quit_now = True
    if done[0]:
        print(f"ep {ep}: {info['end_reason']} | max_x={info['max_x']} | pasos={t} | golpes={info['ep_hits']}")
        ep, t = ep + 1, 0

if writer:
    writer.release()
cv2.destroyAllWindows()
venv.close()
