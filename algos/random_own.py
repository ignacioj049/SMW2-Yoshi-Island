"""Agente aleatorio escrito con la interfaz común: PLANTILLA de referencia para los algoritmos propios.

Muestra el patrón que todos deben seguir en learn(): reset, paso, EpisodeTracker, logger.dump, callback.
También sirve para probar toda la cadena (train_own -> .pt -> evaluate) sin esperar a que un algoritmo esté listo.
"""
import numpy as np

from algos.base import Agent
from algos.common import EpisodeTracker


class RandomAgent(Agent):
    algo = "random-own"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rng = np.random.default_rng(self.seed)

    def act(self, obs, deterministic=False):
        return self.random_actions(self.rng, len(obs), self.n_actions)

    def learn(self, venv, total_timesteps, logger=None, callback=None, log_every=1000):
        tracker = EpisodeTracker(logger) if logger else None
        obs, steps, last_dump = venv.reset(), 0, 0
        while steps < total_timesteps:
            obs, _, dones, infos = venv.step(self.act(obs))
            steps += venv.num_envs
            if tracker:
                tracker.update(infos)
                if steps - last_dump >= log_every:
                    tracker.log()
                    logger.dump(steps)
                    last_dump = steps
            if callback:
                callback(steps)

    def get_state(self):
        return {}

    def set_state(self, state):
        pass
