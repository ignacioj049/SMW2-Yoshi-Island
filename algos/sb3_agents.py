"""Adaptador: hace que un modelo de Stable-Baselines3 tenga la misma interfaz que los agentes propios."""


class SB3Agent:
    def __init__(self, algo, model):
        self.algo, self.model = algo, model

    @classmethod
    def load(cls, algo, path, env=None, device="cpu"):
        from sb3_contrib import QRDQN
        from stable_baselines3 import DQN, PPO
        Algo = {"ppo": PPO, "dqn": DQN, "qrdqn": QRDQN}[algo]
        return cls(algo, Algo.load(path, env=env, device=device))

    def act(self, obs, deterministic=False):
        action, _ = self.model.predict(obs, deterministic=deterministic)
        return action

    def set_eval_epsilon(self, eps):
        """DQN / QR-DQN: fija el epsilon de evaluación y devuelve el anterior. PPO: no hace nada y devuelve None."""
        if self.algo not in ("dqn", "qrdqn"):
            return None
        prev = float(self.model.exploration_rate)
        self.model.exploration_rate = eps
        return prev
