"""Clase base de los agentes propios. Define lo que TODOS deben ofrecer para que evaluate.py & cía. funcionen."""
from abc import ABC, abstractmethod

import numpy as np

from algos.common import HYPERPARAMS, base_name


class Agent(ABC):
    algo = "base-own"

    def __init__(self, obs_shape, n_actions, seed=0, device="cpu", **hp):
        self.obs_shape = tuple(int(s) for s in obs_shape)
        self.n_actions = int(n_actions)
        self.seed, self.device = int(seed), device
        self.hp = {**HYPERPARAMS.get(base_name(self.algo), {}), **hp}      # hiperparámetros de referencia + cambios
        self.eval_epsilon = None                                          # lo fija set_eval_epsilon (DQN / QR-DQN)

    @classmethod
    def from_env(cls, venv, seed=0, device="cpu", **hp):
        return cls(venv.observation_space.shape, venv.action_space.n, seed=seed, device=device, **hp)

    # ---- lo que cada algoritmo debe implementar --------------------------------------------------
    @abstractmethod
    def learn(self, venv, total_timesteps, logger=None, callback=None):
        """Entrena durante total_timesteps pasos de entorno (cuenta TODOS los entornos del venv).
        Debe llamar a callback(num_timesteps) con regularidad (guarda los checkpoints) y escribir en `logger`
        (TBLogger) con EpisodeTracker + las métricas propias (train/entropy_loss, rollout/exploration_rate...)."""

    @abstractmethod
    def act(self, obs, deterministic=False):
        """obs: lote de observaciones de un VecEnv (B,...). Devuelve un np.ndarray de B acciones enteras.
        deterministic=False: PPO muestrea de su distribución; DQN/QR-DQN usan epsilon-greedy con self.eval_epsilon
        (si no es None) o con el epsilon de entrenamiento."""

    @abstractmethod
    def get_state(self):
        """Dict serializable con tensores (state_dict de las redes, etc.) y números. Sin objetos arbitrarios."""

    @abstractmethod
    def set_state(self, state):
        """Inverso de get_state."""

    # ---- común ------------------------------------------------------------------------------------
    def set_eval_epsilon(self, eps):
        """Fija el epsilon de evaluación (DQN / QR-DQN) y devuelve el anterior. PPO: no hace nada (None)."""
        prev, self.eval_epsilon = self.eval_epsilon, float(eps)
        return prev

    def save(self, path):
        import os

        import torch
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(dict(algo=self.algo, obs_shape=self.obs_shape, n_actions=self.n_actions, seed=self.seed,
                        hp=self.hp, state=self.get_state()), path)

    @classmethod
    def load(cls, path, device="cpu"):
        import torch
        d = torch.load(path, map_location=device)
        agent = cls(d["obs_shape"], d["n_actions"], seed=d["seed"], device=device, **d["hp"])
        agent.set_state(d["state"])
        return agent

    @staticmethod
    def random_actions(rng, n, n_actions):
        return rng.integers(0, n_actions, size=n).astype(np.int64)
