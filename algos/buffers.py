"""Buffers escritos a mano (solo numpy): ReplayBuffer para DQN / QR-DQN y RolloutBuffer con GAE para PPO.

Convenciones (importantes para que PPO/DQN propios traten igual los finales de episodio que train_v2.py):
- ReplayBuffer guarda `terminated` (muerte), NO `done`. Un truncamiento (stall/timeout) sigue haciendo bootstrap.
  Guarda como next_obs la observación TERMINAL real (ver common.real_next_obs).
- RolloutBuffer.dones[t] = el episodio terminó en el paso t (muerte O truncamiento). Si fue truncamiento, quien
  llama debe sumar gamma * V(obs_terminal) a la recompensa de ese paso antes de add(); así el GAE hace bootstrap.
"""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, obs_shape, obs_dtype=np.uint8, seed=0):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)
        self.next_obs = np.zeros((self.capacity, *obs_shape), dtype=obs_dtype)   # el doble de RAM, pero sin trucos
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)
        self.pos, self.size = 0, 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def add(self, obs, next_obs, actions, rewards, terminated):
        """Agrega un lote de n transiciones (una por entorno; con DQN, n = 1)."""
        for i in range(len(actions)):
            p = self.pos
            self.obs[p], self.next_obs[p] = obs[i], next_obs[i]
            self.actions[p], self.rewards[p], self.terminated[p] = actions[i], rewards[i], float(terminated[i])
            self.pos = (p + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return dict(obs=self.obs[idx], next_obs=self.next_obs[idx], actions=self.actions[idx],
                    rewards=self.rewards[idx], terminated=self.terminated[idx])


class RolloutBuffer:
    def __init__(self, n_steps, n_envs, obs_shape, obs_dtype=np.uint8, gamma=0.99, gae_lambda=0.95):
        self.n_steps, self.n_envs = n_steps, n_envs
        self.gamma, self.gae_lambda = gamma, gae_lambda
        self.obs = np.zeros((n_steps, n_envs, *obs_shape), dtype=obs_dtype)
        self.actions = np.zeros((n_steps, n_envs), dtype=np.int64)
        self.rewards = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.dones = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.values = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.log_probs = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.advantages = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.returns = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.pos = 0

    def reset(self):
        self.pos = 0

    def add(self, obs, action, reward, done, value, log_prob):
        t = self.pos
        self.obs[t], self.actions[t], self.rewards[t] = obs, action, reward
        self.dones[t], self.values[t], self.log_probs[t] = done, value, log_prob
        self.pos += 1

    @property
    def full(self):
        return self.pos >= self.n_steps

    def compute_gae(self, last_value):
        """GAE(lambda). last_value = V(obs siguiente al último paso) para cada entorno (arreglo de n_envs)."""
        last_gae = np.zeros(self.n_envs, dtype=np.float32)
        for t in reversed(range(self.n_steps)):
            next_values = last_value if t == self.n_steps - 1 else self.values[t + 1]
            nonterminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + self.gamma * next_values * nonterminal - self.values[t]
            last_gae = delta + self.gamma * self.gae_lambda * nonterminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

    def batches(self, batch_size, rng):
        """Recorre todo el buffer aplanado en minibatches mezclados (un epoch). rng: np.random.Generator."""
        n = self.n_steps * self.n_envs
        flat = lambda a: a.reshape(n, *a.shape[2:])
        data = dict(obs=flat(self.obs), actions=flat(self.actions), old_log_probs=flat(self.log_probs),
                    old_values=flat(self.values), advantages=flat(self.advantages), returns=flat(self.returns))
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            yield {k: v[idx] for k, v in data.items()}
