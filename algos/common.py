"""Piezas compartidas por las implementaciones propias (así nadie reescribe lo mismo ni se desvía del resto).

Contiene: hiperparámetros de referencia, redes (NatureCNN / MLP), conversión de observaciones, semillas,
logger de TensorBoard (mismas etiquetas que SB3), seguimiento de episodios, manejo correcto de truncamientos
y creación del entorno vectorizado.

IMPORTANTE (infraestructura permitida): se usan DummyVecEnv / SubprocVecEnv / VecFrameStack / Monitor de SB3
para vectorizar y apilar fotogramas. Lo que se escribe a mano son los ALGORITMOS (pérdidas, actualizaciones,
buffers, GAE, epsilon-greedy, red objetivo).
"""
import collections
import os
import random
import re

import numpy as np

# --------------------------------------------------------------------------------------------------
# Hiperparámetros: los que fija train_v2.py + los valores por defecto de SB3 2.x / sb3-contrib (verificados
# leyendo las firmas y las redes de la versión instalada). Las implementaciones propias deben usar ESTOS valores:
# si no, la diferencia con la librería no se podrá atribuir a la implementación.
# --------------------------------------------------------------------------------------------------
HYPERPARAMS = {
    "ppo": dict(
        n_envs=8, n_steps=128, batch_size=256, n_epochs=4,
        lr=2.5e-4, lr_schedule="linear",          # decae linealmente hasta 0
        clip_range=0.1, clip_schedule="linear",   # decae linealmente hasta 0
        ent_coef=0.01, vf_coef=0.5, gamma=0.99, gae_lambda=0.95,
        max_grad_norm=0.5, normalize_advantage=True, adam_eps=1e-5),
    "dqn": dict(
        lr=1e-4, buffer_size=30_000, learning_starts=2_000, batch_size=32, gamma=0.99,
        train_freq=4, gradient_steps=1, target_update_interval=1_000, tau=1.0,   # tau=1.0: copia dura
        exploration_fraction=0.3, eps_initial=1.0, eps_final=0.05,
        max_grad_norm=10.0, adam_eps=1e-8),                                      # pérdida: Huber (smooth L1)
    "qrdqn": dict(
        lr=5e-5, buffer_size=30_000, learning_starts=2_000, batch_size=32, gamma=0.99,
        train_freq=4, gradient_steps=1, target_update_interval=1_000, tau=1.0,
        exploration_fraction=0.3, eps_initial=1.0, eps_final=0.05,
        max_grad_norm=None, adam_eps=0.01 / 32, n_quantiles=200, kappa=1.0),     # SB3: sin recorte de gradiente
}
EPISODE_KEYS = ("max_x", "ep_r_progress", "ep_r_items", "ep_r_damage", "ep_hits", "death",
                "ep_rescues", "ep_lost_events")                    # mismas que train_v2.EpisodeStats


def base_name(algo):
    """'ppo-own' -> 'ppo'."""
    return algo.replace("-own", "")


# --------------------------------------------------------------------------------------------------
# Semillas, calendarios, carpetas
# --------------------------------------------------------------------------------------------------
def set_seeds(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def linear_schedule(initial, final=0.0):
    """Devuelve f(progress_remaining) con progress_remaining de 1 a 0 (igual que SB3)."""
    return lambda progress_remaining: final + progress_remaining * (initial - final)


def epsilon_at(step, total_steps, initial, final, fraction):
    """Epsilon lineal de `initial` a `final` durante la primera `fraction` del entrenamiento (como SB3)."""
    progress = step / max(total_steps, 1)
    if progress >= fraction:
        return final
    return initial + (final - initial) * progress / fraction


def next_run_dir(runs, name):
    """runs/<name>_1, _2, ... (misma convención que SB3: plot_curves.py toma la última)."""
    os.makedirs(runs, exist_ok=True)
    pat = re.compile(rf"^{re.escape(name)}_(\d+)$")
    nums = [int(m.group(1)) for d in os.listdir(runs) if (m := pat.match(d))]
    return os.path.join(runs, f"{name}_{max(nums, default=0) + 1}")


# --------------------------------------------------------------------------------------------------
# Redes y observaciones
# --------------------------------------------------------------------------------------------------
def obs_to_tensor(obs, device="cpu"):
    """Observaciones de un VecEnv -> tensor float32.
    Imagen (B,H,W,C) uint8 -> (B,C,H,W) en [0,1]. Vector (B,D) -> float32 tal cual."""
    import torch
    x = torch.as_tensor(np.asarray(obs), device=device)
    if x.ndim == 4:
        return x.permute(0, 3, 1, 2).float() / 255.0
    return x.float()


def make_encoder(obs_shape, features_dim=512):
    """Extractor de características: NatureCNN (Atari/Mario, imágenes 84x84xC) o MLP (vectores, p. ej. CartPole).
    El módulo recibe lo que devuelve obs_to_tensor y expone `.features_dim`."""
    import torch.nn as nn

    class NatureCNN(nn.Module):                    # misma arquitectura que SB3 (verificada)
        def __init__(self, shape):
            super().__init__()
            h, w, c = shape
            import torch
            self.cnn = nn.Sequential(nn.Conv2d(c, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                                     nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
            with torch.no_grad():
                n = self.cnn(torch.zeros(1, c, h, w)).shape[1]
            self.linear = nn.Sequential(nn.Linear(n, features_dim), nn.ReLU())
            self.features_dim = features_dim

        def forward(self, x):
            return self.linear(self.cnn(x))

    class MLP(nn.Module):
        def __init__(self, dim, hidden=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            self.features_dim = hidden

        def forward(self, x):
            return self.net(x)

    shape = tuple(int(s) for s in obs_shape)
    if len(shape) == 3:
        return NatureCNN(shape)
    if len(shape) == 1:
        return MLP(shape[0])
    raise ValueError(f"Forma de observación no soportada: {shape}")


# --------------------------------------------------------------------------------------------------
# Truncamiento vs. muerte (el error más fácil de cometer: ver train_v2.py, cambio 1)
# --------------------------------------------------------------------------------------------------
def terminated_flags(dones, infos):
    """done=True por muerte (terminated) -> True; por stall/timeout (truncated) -> False.
    Para el objetivo de bootstrap SOLO cuenta terminated. SB3 marca los truncamientos en info['TimeLimit.truncated']."""
    trunc = np.array([bool(i.get("TimeLimit.truncated", False)) for i in infos], dtype=bool)
    return np.asarray(dones, dtype=bool) & ~trunc


def real_next_obs(next_obs, dones, infos):
    """Tras un fin de episodio el VecEnv ya devuelve la observación del episodio NUEVO. La verdadera
    siguiente observación viene en info['terminal_observation']: úsala para guardar la transición."""
    out = np.array(next_obs, copy=True)
    for i, (d, info) in enumerate(zip(dones, infos)):
        if d and "terminal_observation" in info:
            out[i] = info["terminal_observation"]
    return out


# --------------------------------------------------------------------------------------------------
# Registro en TensorBoard con las MISMAS etiquetas que SB3 (plot_curves.py y tb_scalars.py las leen)
# --------------------------------------------------------------------------------------------------
class TBLogger:
    """record(tag, v): último valor | record_mean(tag, v): promedio desde el último dump | dump(step): escribe."""

    def __init__(self, run_dir):
        from torch.utils.tensorboard import SummaryWriter
        self.run_dir = run_dir
        self.writer = SummaryWriter(run_dir)
        self._last, self._acc = {}, {}

    def record(self, tag, value):
        self._last[tag] = float(value)

    def record_mean(self, tag, value):
        s, n = self._acc.get(tag, (0.0, 0))
        self._acc[tag] = (s + float(value), n + 1)

    def dump(self, step):
        for tag, v in self._last.items():
            self.writer.add_scalar(tag, v, step)
        for tag, (s, n) in self._acc.items():
            self.writer.add_scalar(tag, s / n, step)
        self._last, self._acc = {}, {}
        self.writer.flush()

    def close(self):
        self.writer.close()


class EpisodeTracker:
    """Equivale a EpisodeStats de train_v2.py + rollout/ep_rew_mean de SB3 (media de los últimos `window` episodios).
    Uso:  tracker.update(infos)  en cada paso;  tracker.log()  antes de logger.dump(step)."""

    def __init__(self, logger, window=100):
        self.logger = logger
        self.rewards = collections.deque(maxlen=window)
        self.lengths = collections.deque(maxlen=window)
        self.episodes = 0

    def update(self, infos):
        n = 0
        for info in infos:
            ep = info.get("episode")
            if ep is None:
                continue
            n += 1
            self.rewards.append(ep["r"])
            self.lengths.append(ep["l"])
            for k in EPISODE_KEYS:
                if k in ep:
                    self.logger.record_mean(f"episode/{k}", float(ep[k]))
        self.episodes += n
        return n

    def log(self):
        if self.rewards:
            self.logger.record("rollout/ep_rew_mean", float(np.mean(self.rewards)))
            self.logger.record("rollout/ep_len_mean", float(np.mean(self.lengths)))


# --------------------------------------------------------------------------------------------------
# Entorno vectorizado
# --------------------------------------------------------------------------------------------------
def make_vec_env(profile="balanced", seed=0, n_envs=1, stall=400, max_steps=2000, env_id=None):
    """Mario (por defecto): igual que train_v2.py (semilla seed + 10000*rank, 4 fotogramas apilados).
    env_id (p. ej. 'CartPole-v1'): entorno de gymnasium para VALIDAR el algoritmo antes de pasar a Mario."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack

    if env_id:
        import gymnasium as gym
        from stable_baselines3.common.monitor import Monitor
        venv = DummyVecEnv([lambda: Monitor(gym.make(env_id)) for _ in range(n_envs)])
        venv.seed(seed)
        return venv

    from make_env import make_env

    def thunk(rank):
        def _init():
            return make_env(profile, seed=seed + 10_000 * rank, stall_steps=stall, max_steps=max_steps)
        return _init

    thunks = [thunk(i) for i in range(n_envs)]
    venv = SubprocVecEnv(thunks) if n_envs > 1 else DummyVecEnv(thunks)
    return VecFrameStack(venv, 4)
