"""PPO propio — rama feat/ppo-propio.

Hiperparámetros en self.hp (algos.common.HYPERPARAMS["ppo"], iguales a train_v2.py + defaults de SB3).
Usa algos.buffers.RolloutBuffer (GAE) y algos.common (encoder, schedules, logger, EpisodeTracker, helpers de truncamiento).

Qué hace (y por qué es comparable con SB3 PPO):
- Red: encoder compartido (NatureCNN 512 en Mario, MLP en CartPole) -> cabeza política Linear(F, n_actions) y cabeza valor Linear(F, 1).
  Inicialización ortogonal como SB3: encoder gain sqrt(2), política 0.01, valor 1.0, sesgos a 0.
- Bucle: n_envs entornos x n_steps pasos -> GAE -> n_epochs pasadas en minibatches de batch_size.
- Pérdida: -min(r*A, clip(r, 1-eps, 1+eps)*A) + vf_coef * MSE(V, returns) - ent_coef * entropía.
  Ventajas normalizadas POR MINIBATCH. Adam(lr, eps=adam_eps) y recorte de gradiente max_grad_norm.
  lr y clip_range decaen linealmente a 0 (progress_remaining medido tras recolectar cada rollout, como SB3).
- Truncamiento: si un episodio termina por stall/timeout (no por muerte), se suma gamma * V(obs terminal) a la recompensa de
  ese paso antes de guardarlo; así el GAE hace bootstrap. Con muerte no se suma nada.
- act(): deterministic=False muestrea de Categorical(logits); True usa argmax. PPO no usa epsilon (set_eval_epsilon no afecta).
- TensorBoard: train/entropy_loss (= -entropía media), train/policy_gradient_loss, train/value_loss, train/loss,
  train/approx_kl, train/clip_fraction, train/explained_variance, train/learning_rate, train/clip_range + EpisodeTracker.

Diferencia conocida con SB3 en CartPole: MlpPolicy de SB3 usa redes separadas (tanh) para política y valor; aquí el encoder es
compartido. En Mario las dos versiones usan una NatureCNN compartida, así que ahí la arquitectura coincide.
"""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from algos.base import Agent
from algos.buffers import RolloutBuffer
from algos.common import (EpisodeTracker, linear_schedule, make_encoder, obs_to_tensor,
                          real_next_obs, terminated_flags)


class ActorCritic(nn.Module):
    """Encoder compartido + cabeza de política (logits) + cabeza de valor."""

    def __init__(self, obs_shape, n_actions):
        super().__init__()
        self.encoder = make_encoder(obs_shape)
        self.pi = nn.Linear(self.encoder.features_dim, n_actions)
        self.vf = nn.Linear(self.encoder.features_dim, 1)
        # Inicialización ortogonal, igual que SB3 (ortho_init)
        for m in self.encoder.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.pi.weight, gain=0.01)
        nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.vf.weight, gain=1.0)
        nn.init.zeros_(self.vf.bias)

    def forward(self, x):
        h = self.encoder(x)
        return self.pi(h), self.vf(h).squeeze(-1)


def ppo_losses(log_probs, old_log_probs, advantages, values, returns, entropy, clip_range,
               normalize_advantage=True):
    """Pérdidas de PPO (función pura, probada en tests/test_ppo_own.py).
    Devuelve (pérdida de política, pérdida de valor, pérdida de entropía = -entropía media, estadísticas)."""
    if normalize_advantage and len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    ratio = torch.exp(log_probs - old_log_probs)
    pg_loss = -torch.min(advantages * ratio, advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)).mean()
    value_loss = F.mse_loss(returns, values)
    entropy_loss = -entropy.mean()
    with torch.no_grad():
        log_ratio = log_probs - old_log_probs
        stats = dict(approx_kl=((ratio - 1) - log_ratio).mean().item(),
                     clip_fraction=((ratio - 1).abs() > clip_range).float().mean().item())
    return pg_loss, value_loss, entropy_loss, stats


class PPOAgent(Agent):
    algo = "ppo-own"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        with torch.random.fork_rng(devices=[]):          # inicialización reproducible sin tocar el RNG global
            torch.manual_seed(self.seed)
            self.net = ActorCritic(self.obs_shape, self.n_actions)
        self.net.to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.hp["lr"], eps=self.hp["adam_eps"])
        self.rng = np.random.default_rng(self.seed)      # mezcla de minibatches
        self.num_timesteps = 0
        self.n_updates = 0

    # ---- utilidades ---------------------------------------------------------------------------
    @torch.no_grad()
    def _values(self, obs):
        return self.net(obs_to_tensor(obs, self.device))[1].cpu().numpy()

    def _schedule(self, name, initial, progress_remaining):
        if self.hp.get(f"{name}_schedule", "constant") == "linear":
            return linear_schedule(initial)(progress_remaining)
        return initial

    def _bootstrap_truncated(self, rewards, new_obs, dones, infos):
        """Suma gamma * V(obs terminal) a la recompensa de los episodios TRUNCADOS (stall/timeout). No toca las muertes."""
        truncated = np.asarray(dones, dtype=bool) & ~terminated_flags(dones, infos)
        if truncated.any():
            terminal = real_next_obs(new_obs, dones, infos)
            rewards = rewards.copy()
            rewards[truncated] += self.hp["gamma"] * self._values(terminal[truncated])
        return rewards

    # ---- entrenamiento ------------------------------------------------------------------------
    def _train(self, rb, progress_remaining, logger):
        lr = self._schedule("lr", self.hp["lr"], progress_remaining)
        clip = self._schedule("clip", self.hp["clip_range"], progress_remaining)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        pg_l, v_l, e_l, tot_l, kls, clips = [], [], [], [], [], []
        for _ in range(self.hp["n_epochs"]):
            for b in rb.batches(self.hp["batch_size"], self.rng):
                actions = torch.as_tensor(b["actions"], dtype=torch.long, device=self.device)
                old_lp = torch.as_tensor(b["old_log_probs"], device=self.device)
                adv = torch.as_tensor(b["advantages"], device=self.device)
                ret = torch.as_tensor(b["returns"], device=self.device)
                logits, values = self.net(obs_to_tensor(b["obs"], self.device))
                dist = Categorical(logits=logits)
                pg, vl, el, st = ppo_losses(dist.log_prob(actions), old_lp, adv, values, ret, dist.entropy(), clip,
                                            self.hp["normalize_advantage"])
                loss = pg + self.hp["ent_coef"] * el + self.hp["vf_coef"] * vl
                self.optimizer.zero_grad()
                loss.backward()
                if self.hp["max_grad_norm"] is not None:
                    nn.utils.clip_grad_norm_(self.net.parameters(), self.hp["max_grad_norm"])
                self.optimizer.step()
                self.n_updates += 1
                pg_l.append(pg.item()); v_l.append(vl.item()); e_l.append(el.item()); tot_l.append(loss.item())
                kls.append(st["approx_kl"]); clips.append(st["clip_fraction"])
        if logger:
            var_y = np.var(rb.returns.ravel())
            expl = float("nan") if var_y == 0 else 1 - np.var(rb.returns.ravel() - rb.values.ravel()) / var_y
            for tag, val in (("train/policy_gradient_loss", np.mean(pg_l)), ("train/value_loss", np.mean(v_l)),
                             ("train/entropy_loss", np.mean(e_l)), ("train/loss", np.mean(tot_l)),
                             ("train/approx_kl", np.mean(kls)), ("train/clip_fraction", np.mean(clips)),
                             ("train/explained_variance", expl), ("train/learning_rate", lr),
                             ("train/clip_range", clip), ("train/n_updates", self.n_updates)):
                logger.record(tag, val)

    def learn(self, venv, total_timesteps, logger=None, callback=None):
        n_envs, n_steps = venv.num_envs, self.hp["n_steps"]
        if n_envs * n_steps < 2:
            raise ValueError("PPO necesita al menos 2 transiciones por rollout")
        rb = RolloutBuffer(n_steps, n_envs, self.obs_shape, venv.observation_space.dtype,
                           gamma=self.hp["gamma"], gae_lambda=self.hp["gae_lambda"])
        tracker = EpisodeTracker(logger) if logger else None
        start, end = self.num_timesteps, self.num_timesteps + int(total_timesteps)
        obs = venv.reset()
        self.net.train()
        while self.num_timesteps < end:
            rb.reset()
            for _ in range(n_steps):
                with torch.no_grad():
                    logits, values = self.net(obs_to_tensor(obs, self.device))
                    dist = Categorical(logits=logits)
                    actions = dist.sample()
                    log_probs = dist.log_prob(actions)
                new_obs, rewards, dones, infos = venv.step(actions.cpu().numpy())
                self.num_timesteps += n_envs
                rewards = self._bootstrap_truncated(np.asarray(rewards, dtype=np.float32), new_obs, dones, infos)
                rb.add(obs, actions.cpu().numpy(), rewards, dones, values.cpu().numpy(), log_probs.cpu().numpy())
                obs = new_obs
                if tracker:
                    tracker.update(infos)
            rb.compute_gae(self._values(obs))
            progress_remaining = max(1.0 - (self.num_timesteps - start) / max(end - start, 1), 0.0)
            self._train(rb, progress_remaining, logger)
            if tracker:
                tracker.log()
                logger.dump(self.num_timesteps)
            if callback:
                callback(self.num_timesteps)
        return self

    def set_eval_epsilon(self, eps):
        """PPO no usa epsilon: no hace nada (igual que el adaptador de SB3)."""
        return None

    # ---- inferencia y guardado ----------------------------------------------------------------
    @torch.no_grad()
    def act(self, obs, deterministic=False):
        logits, _ = self.net(obs_to_tensor(np.asarray(obs), self.device))
        if deterministic:
            return logits.argmax(dim=1).cpu().numpy()
        return Categorical(logits=logits).sample().cpu().numpy()

    def get_state(self):
        return dict(net=self.net.state_dict(), optimizer=self.optimizer.state_dict(),
                    num_timesteps=self.num_timesteps, n_updates=self.n_updates)

    def set_state(self, state):
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.num_timesteps = state["num_timesteps"]
        self.n_updates = state["n_updates"]
