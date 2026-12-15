"""QR-DQN propio con regresión cuantílica, red objetivo y exploración epsilon-greedy.

La red produce (lote, acciones, cuantiles). Para decidir se promedian los cuantiles
de cada acción. Para aprender se conserva la distribución de la acción elegida.
"""
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from algos.base import Agent
from algos.buffers import ReplayBuffer
from algos.common import (EpisodeTracker, epsilon_at, make_encoder, obs_to_tensor,
                          real_next_obs, terminated_flags)


def quantile_huber_loss(predictions, targets, kappa=1.0):
    """Pérdida QR-DQN para predicciones (B, N) y objetivos (B, M) de la acción elegida."""
    if kappa <= 0:
        raise ValueError("kappa debe ser positivo")
    n = predictions.shape[1]
    taus = (torch.arange(n, device=predictions.device, dtype=predictions.dtype) + 0.5) / n

    # Cada predicción i se compara con todos los objetivos j: (B, N, M).
    delta = targets.detach()[:, None, :] - predictions[:, :, None]
    distance = delta.abs()
    huber = torch.where(distance <= kappa, 0.5 * delta.square(),
                        kappa * (distance - 0.5 * kappa))
    weights = torch.where(delta < 0, 1.0 - taus[None, :, None], taus[None, :, None])
    # Sumar sobre i y promediar sobre el lote y j, como en sb3-contrib.
    return (weights * huber / kappa).sum(dim=1).mean()


class QRDQNAgent(Agent):
    algo = "qrdqn-own"

    def __init__(self, *a, **kw):
        if "batch_size" in kw and "adam_eps" not in kw:
            kw["adam_eps"] = 0.01 / kw["batch_size"]
        super().__init__(*a, **kw)

        self.rng = np.random.default_rng(self.seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.q_net = self._make_q_net()
        self.q_net.to(self.device)
        self.q_target = deepcopy(self.q_net).eval()
        self.q_target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.hp["lr"], eps=self.hp["adam_eps"])
        self.num_timesteps = 0
        self.n_updates = 0
        self.exploration_rate = self.hp["eps_initial"]
        self.replay_buffer = None

    def _make_q_net(self):
        encoder = make_encoder(self.obs_shape)
        n = self.hp["n_quantiles"]
        return nn.Sequential(encoder, nn.Linear(encoder.features_dim, self.n_actions * n),
                             nn.Unflatten(1, (self.n_actions, n)))

    def _greedy_actions(self, output):
        return output.mean(dim=2).argmax(dim=1)

    def _epsilon_greedy(self, obs, epsilon):
        n = len(obs)
        explore = self.rng.random(n) < epsilon if epsilon > 0 else np.zeros(n, dtype=bool)
        actions = np.empty(n, dtype=np.int64)
        if explore.any():
            actions[explore] = self.random_actions(self.rng, int(explore.sum()), self.n_actions)
        if (~explore).any():
            with torch.no_grad():
                quantiles = self.q_net(obs_to_tensor(np.asarray(obs)[~explore], self.device))
                actions[~explore] = self._greedy_actions(quantiles).cpu().numpy()
        return actions

    @torch.no_grad()
    def _compute_targets(self, batch):
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        terminated = torch.as_tensor(batch["terminated"], dtype=torch.float32, device=self.device)
        # La red objetivo elige la acción por su media y aporta todos sus cuantiles.
        quantiles = self.q_target(obs_to_tensor(batch["next_obs"], self.device))
        actions = self._greedy_actions(quantiles)
        selected = quantiles[torch.arange(len(actions), device=self.device), actions]
        return rewards[:, None] + self.hp["gamma"] * (1.0 - terminated[:, None]) * selected

    def _train_step(self):
        batch = self.replay_buffer.sample(self.hp["batch_size"])
        targets = self._compute_targets(batch)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        output = self.q_net(obs_to_tensor(batch["obs"], self.device))
        predictions = output[torch.arange(len(actions), device=self.device), actions]
        loss = quantile_huber_loss(predictions, targets, self.hp["kappa"])
        self.optimizer.zero_grad()
        loss.backward()
        if self.hp["max_grad_norm"] is not None:
            nn.utils.clip_grad_norm_(self.q_net.parameters(), self.hp["max_grad_norm"])
        self.optimizer.step()
        self.n_updates += 1
        return loss.item()

    def learn(self, venv, total_timesteps, logger=None, callback=None, log_every=1000):
        if venv.num_envs != 1:
            raise ValueError("QR-DQN propio requiere un solo entorno (n_envs=1)")
        if self.hp["tau"] != 1.0:
            raise ValueError("QR-DQN propio usa copia dura de la red objetivo (tau=1)")
        self.q_net.train()
        obs = venv.reset()
        self.replay_buffer = ReplayBuffer(self.hp["buffer_size"], self.obs_shape,
                                          venv.observation_space.dtype, seed=self.seed)
        tracker = EpisodeTracker(logger) if logger else None
        end = self.num_timesteps + int(total_timesteps)
        last_dump = self.num_timesteps
        collected = 0
        while self.num_timesteps < end:
            epsilon = 1.0 if collected < self.hp["learning_starts"] else self.exploration_rate
            actions = self._epsilon_greedy(obs, epsilon)
            next_obs, rewards, dones, infos = venv.step(actions)
            self.replay_buffer.add(obs, real_next_obs(next_obs, dones, infos), actions, rewards,
                                   terminated_flags(dones, infos))
            obs = next_obs
            self.num_timesteps += 1
            collected += 1
            self.exploration_rate = epsilon_at(self.num_timesteps, end, self.hp["eps_initial"],
                                               self.hp["eps_final"], self.hp["exploration_fraction"])
            if self.num_timesteps % self.hp["target_update_interval"] == 0:
                self.q_target.load_state_dict(self.q_net.state_dict())
            if collected > self.hp["learning_starts"] and self.num_timesteps % self.hp["train_freq"] == 0:
                for _ in range(self.hp["gradient_steps"]):
                    loss = self._train_step()
                    if logger:
                        logger.record_mean("train/loss", loss)
            if tracker:
                tracker.update(infos)
                if self.num_timesteps - last_dump >= log_every or self.num_timesteps == end:
                    tracker.log()
                    logger.record("rollout/exploration_rate", self.exploration_rate)
                    logger.record("train/n_updates", self.n_updates)
                    logger.record("train/learning_rate", self.hp["lr"])
                    logger.dump(self.num_timesteps)
                    last_dump = self.num_timesteps
            if callback:
                callback(self.num_timesteps)
        return self

    def act(self, obs, deterministic=False):
        epsilon = self.exploration_rate if self.eval_epsilon is None else self.eval_epsilon
        return self._epsilon_greedy(obs, 0.0 if deterministic else epsilon)

    def get_state(self):
        return dict(q_net=self.q_net.state_dict(), q_target=self.q_target.state_dict(),
                    optimizer=self.optimizer.state_dict(), num_timesteps=self.num_timesteps,
                    n_updates=self.n_updates, exploration_rate=self.exploration_rate,
                    rng_state=self.rng.bit_generator.state, eval_epsilon=self.eval_epsilon)

    def set_state(self, state):
        self.q_net.load_state_dict(state["q_net"])
        self.q_target.load_state_dict(state["q_target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.num_timesteps = state["num_timesteps"]
        self.n_updates = state["n_updates"]
        self.exploration_rate = state["exploration_rate"]
        self.rng.bit_generator.state = state["rng_state"]
        self.eval_epsilon = state["eval_epsilon"]
