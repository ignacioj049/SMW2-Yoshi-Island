"""PPO propio  —  RESPONSABLE: ______   RAMA: feat/ppo-propio

Rellena los TODO. Usa algos.common (encoder, logger, EpisodeTracker, helpers de truncamiento) y algos.buffers (RolloutBuffer + GAE).
Hiperparámetros: self.hp (vienen de algos.common.HYPERPARAMS["ppo"], idénticos a train_v2.py + defaults de SB3).

Especificación para que sea comparable con SB3 PPO:
- Red: encoder compartido (NatureCNN, 512) -> cabeza política Linear(512, n_actions) y cabeza valor Linear(512, 1).
  SB3 inicializa de forma ortogonal: encoder gain sqrt(2), política 0.01, valor 1.0 (y sesgos a 0).
- Bucle: n_envs entornos x n_steps pasos -> compute_gae -> n_epochs pasadas en minibatches de batch_size.
- Pérdida: -min(r*A, clip(r, 1-eps, 1+eps)*A) + vf_coef * MSE(V, returns) - ent_coef * entropía.
  Ventajas normalizadas POR MINIBATCH (media 0, desv. 1) si normalize_advantage.
- Optimizador Adam(lr, eps=adam_eps), recorte de gradiente max_grad_norm. lr y clip_range decaen linealmente a 0
  (algos.common.linear_schedule con progress_remaining = 1 - pasos/total).
- Truncamiento: si un episodio termina por stall/timeout (common.terminated_flags dice False), suma gamma*V(terminal_observation)
  a la recompensa de ese paso antes de rb.add(); con muerte no se suma nada.
- act(): deterministic=False muestrea de Categorical(logits); True usa argmax. obs -> common.obs_to_tensor.
- Registro: train/entropy_loss (= -entropía media), train/policy_gradient_loss, train/value_loss, EpisodeTracker.
"""
from algos.base import Agent


class PPOAgent(Agent):
    algo = "ppo-own"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        # TODO: encoder = make_encoder(self.obs_shape); cabezas; optimizador; self.num_timesteps = 0

    def learn(self, venv, total_timesteps, logger=None, callback=None):
        raise NotImplementedError("TODO: PPO propio")

    def act(self, obs, deterministic=False):
        raise NotImplementedError("TODO: PPO propio")

    def get_state(self):
        raise NotImplementedError("TODO: devolver los state_dict de las redes")

    def set_state(self, state):
        raise NotImplementedError("TODO")
