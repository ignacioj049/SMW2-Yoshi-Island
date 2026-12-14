"""QR-DQN propio  —  RESPONSABLE: ______   RAMA: feat/qrdqn-propio

Rellena los TODO. Hiperparámetros en self.hp (algos.common.HYPERPARAMS["qrdqn"]). Un solo entorno (n_envs = 1).
Mismo esqueleto que DQN (buffer, epsilon-greedy, red objetivo, truncamiento): conviene que lo comparta con quien haga DQN.

Especificación para que sea comparable con sb3-contrib QR-DQN:
- Red: encoder (NatureCNN, 512) -> Linear(512, n_actions * n_quantiles), reorganizada a (B, n_actions, n_quantiles).
- Q(s, a) = media de los cuantiles. La acción voraz es argmax_a de esa media.
- Objetivo: cuantiles de la red objetivo en la acción voraz de s' (elegida con la red objetivo, como SB3):
  T = r + gamma * (1 - terminated) * theta_objetivo(s', a*).  Mismos cuidados de truncamiento que DQN.
- Pérdida: cuantil-Huber con kappa=1 y tau_i = (2i + 1) / (2N); suma sobre los cuantiles propios y media sobre los objetivo
  (ver el paper de QR-DQN y la implementación de sb3_contrib.qrdqn.qrdqn). SB3 NO recorta el gradiente aquí (max_grad_norm=None).
- Adam(lr, eps=adam_eps) con adam_eps = 0.01 / batch_size, como sb3-contrib.
- Prueba unitaria obligatoria de la pérdida cuantil-Huber contra un caso calculado a mano (tests/).
"""
from algos.base import Agent


class QRDQNAgent(Agent):
    algo = "qrdqn-own"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # TODO: red cuantílica, objetivo, optimizador, self.num_timesteps = 0

    def learn(self, venv, total_timesteps, logger=None, callback=None):
        raise NotImplementedError("TODO: QR-DQN propio")

    def act(self, obs, deterministic=False):
        raise NotImplementedError("TODO: QR-DQN propio")

    def get_state(self):
        raise NotImplementedError("TODO")

    def set_state(self, state):
        raise NotImplementedError("TODO")
