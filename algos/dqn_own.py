"""DQN propio — rama feat/dqn-propio.

Hiperparámetros en self.hp (algos.common.HYPERPARAMS["dqn"]). Un solo entorno (n_envs = 1).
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
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from algos.base import Agent
from algos.buffers import ReplayBuffer
from algos.common import (EpisodeTracker, epsilon_at, make_encoder, obs_to_tensor,
                          real_next_obs, terminated_flags)


class DQNAgent(Agent):
    algo = "dqn-own"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rng = np.random.default_rng(self.seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            encoder = make_encoder(self.obs_shape)
            self.q_net = nn.Sequential(encoder, nn.Linear(encoder.features_dim, self.n_actions))
        self.q_net.to(self.device)
        self.q_target = deepcopy(self.q_net).eval()
        self.q_target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.hp["lr"], eps=self.hp["adam_eps"])
        self.num_timesteps = 0
        self.n_updates = 0
        self.exploration_rate = self.hp["eps_initial"]
        self.replay_buffer = None

    def _epsilon_greedy(self, obs, epsilon):
        n = len(obs)
        explore = self.rng.random(n) < epsilon if epsilon > 0 else np.zeros(n, dtype=bool)
        actions = np.empty(n, dtype=np.int64)
        if explore.any():
            actions[explore] = self.random_actions(self.rng, int(explore.sum()), self.n_actions)
        if (~explore).any():
            with torch.no_grad():
                q = self.q_net(obs_to_tensor(np.asarray(obs)[~explore], self.device))
                actions[~explore] = q.argmax(dim=1).cpu().numpy()
        return actions

    @torch.no_grad()
    def _compute_targets(self, batch):
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        terminated = torch.as_tensor(batch["terminated"], dtype=torch.float32, device=self.device)
        next_q = self.q_target(obs_to_tensor(batch["next_obs"], self.device)).max(dim=1).values
        return rewards + self.hp["gamma"] * (1.0 - terminated) * next_q

    def _train_step(self):
        batch = self.replay_buffer.sample(self.hp["batch_size"])
        targets = self._compute_targets(batch)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        q = self.q_net(obs_to_tensor(batch["obs"], self.device)).gather(1, actions[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.hp["max_grad_norm"])
        self.optimizer.step()
        self.n_updates += 1
        return loss.item()

    def learn(self, venv, total_timesteps, logger=None, callback=None, log_every=1000):
        if venv.num_envs != 1:
            raise ValueError("DQN propio requiere un solo entorno (n_envs=1)")
        if self.hp["tau"] != 1.0:
            raise ValueError("DQN propio usa copia dura de la red objetivo (tau=1)")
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
