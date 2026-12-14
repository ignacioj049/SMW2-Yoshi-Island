"""DQN propio  —  RESPONSABLE: ______   RAMA: feat/dqn-propio

Rellena los TODO. Hiperparámetros en self.hp (algos.common.HYPERPARAMS["dqn"]). Un solo entorno (n_envs = 1).
Usa algos.buffers.ReplayBuffer y algos.common (encoder, epsilon_at, logger, EpisodeTracker, helpers de truncamiento).

Especificación para que sea comparable con SB3 DQN:
- Red: encoder (NatureCNN, 512) -> Linear(512, n_actions). Red objetivo = copia dura cada target_update_interval pasos (tau=1).
- Epsilon-greedy: algos.common.epsilon_at(paso, total, eps_initial, eps_final, exploration_fraction). Registra rollout/exploration_rate.
- Antes de learning_starts pasos no se entrena. Después, cada train_freq pasos: gradient_steps actualizaciones con minibatch de batch_size.
- Objetivo: y = r + gamma * (1 - terminated) * max_a' Q_objetivo(s', a'). USA SOLO `terminated` (common.terminated_flags), nunca el
  truncamiento, y guarda como s' la observación terminal real (common.real_next_obs).
- Pérdida Huber (smooth L1) entre Q(s, a) y y; Adam(lr, eps=adam_eps); recorte de gradiente max_grad_norm.
- act(): deterministic=True -> argmax Q. deterministic=False -> epsilon-greedy con self.eval_epsilon (lo fija set_eval_epsilon en evaluación).
"""
from algos.base import Agent


class DQNAgent(Agent):
    algo = "dqn-own"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # TODO: q_net, q_target, optimizador, self.num_timesteps = 0

    def learn(self, venv, total_timesteps, logger=None, callback=None):
        raise NotImplementedError("TODO: DQN propio")

    def act(self, obs, deterministic=False):
        raise NotImplementedError("TODO: DQN propio")

    def get_state(self):
        raise NotImplementedError("TODO: devolver el state_dict de q_net (y num_timesteps)")

    def set_state(self, state):
        raise NotImplementedError("TODO")
